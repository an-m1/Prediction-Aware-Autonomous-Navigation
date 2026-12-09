"""
LIDAR_TRACKER ::: 2D LIDAR PEDESTRIAN DETECTION AND TRACKING

=================================

# WHY :
# Extracts moving pedestrian detections from 2D LiDAR scans and maintains smoothed tracks across frames.

# HOW :
# 1. Projects 2D range scans into world coordinates
# 2. Filters out points on static obstacles or outside the occupancy map
# 3. Clusters dynamic points and associates them with tracks via nearest-neighbor matching
# 4. Generates noisy ground-truth observations when simulating detections directly

# OUTPUT :
# World-frame points, clustered centroids, and tracked pedestrian state dictionaries
"""

# 01. LIBRARY IMPORTS - - - -

# WHY : Tools for trigonometric transforms and vectorized array operations

import math  # Scalar trig and distance helpers
import numpy as np  # Vectorized scan projection, masking, and distance math

# 02. LIDAR PEDESTRIAN TRACKER - - - -

# 02.1 INITIALIZE TRACKER AND STATIC MASK - - -
class LidarPedestrianTracker:
    """
    WHY : Detects non-static foreground clusters from 2D LiDAR and tracks pedestrians with constant-velocity smoothing

    HOW : Masks out known static map cells, groups dynamic points by distance radius, and updates nearest-neighbor tracks

    RETURNS : List of tracked pedestrian dictionaries with position, velocity, and track ID
    """

    def __init__(self, grid, resolution, origin_x, origin_y, cluster_radius=0.35, min_points=2, max_cluster_diameter=1.2, max_assoc_dist=1.0, vel_alpha=0.6, max_missed_steps=5, static_inflated=None):
        """
        WHY : Configures map geometry, clustering/association thresholds, velocity smoothing, and static obstacle mask

        HOW : Infers occupancy encoding (0-100 grid vs. 0-255 image) when an explicit static_inflated mask is not supplied

        RETURNS : None
        """
        # Step 1. Store occupancy grid metadata and world origin
        self.grid = np.asarray(grid)
        self.map_h, self.map_w = self.grid.shape
        self.res = float(resolution)
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)

        # Step 2. Store clustering, nearest-neighbor association, and track-retention parameters
        self.cluster_radius = float(cluster_radius)
        self.min_points = int(min_points)
        self.max_cluster_diameter = float(max_cluster_diameter)
        self.max_assoc_dist = float(max_assoc_dist)
        self.vel_alpha = float(vel_alpha)
        self.max_missed_steps = int(max_missed_steps)

        # Step 3. Build boolean static obstacle mask from provided mask or occupancy grid conventions
        if static_inflated is not None:
            self.static_mask = np.asarray(static_inflated, dtype=bool)
        elif np.max(self.grid) <= 100 and np.any(self.grid == 100):
            self.static_mask = (self.grid >= 50) | (self.grid == -1)
        else:
            self.static_mask = self.grid < 128

        # Step 4. Initialize active track dictionary and monotonic track ID counter
        self.tracks = {}
        self._next_id = 1

    # 02.2 RESET TRACKER STATE - - -
    def reset(self):
        """
        WHY : Clears active tracks and resets track IDs between independent benchmark trials

        HOW : Empties self.tracks and resets self._next_id to 1

        RETURNS : None
        """
        self.tracks.clear()
        self._next_id = 1

    # 02.3 PROJECT LASER SCAN TO WORLD FRAME - - -
    def scan_to_world_points(self, ranges, angle_min, angle_increment, robot_pose, range_min=0.05, range_max=10.0):
        """
        WHY : Converts raw 2D range measurements into world-frame (x, y) coordinates

        HOW : Filters valid finite ranges within [range_min, range_max], computes robot-frame points, and transforms by robot_pose

        RETURNS : Float array of shape (N, 2) containing world (x, y) points
        """
        # Step 1. Convert range array and return empty array if no beams exist
        ranges_arr = np.asarray(ranges, dtype=float)
        n = len(ranges_arr)

        # WATCH : Return empty (0, 2) array when scan has zero range readings
        if n == 0:
            return np.zeros((0, 2), dtype=float)

        # Step 2. Filter out invalid or out-of-range beams
        angles = angle_min + np.arange(n, dtype=float) * angle_increment
        valid = np.isfinite(ranges_arr) & (ranges_arr >= range_min) & (ranges_arr <= range_max)

        # WATCH : Return empty (0, 2) array if all beams are invalid or out of range
        if not np.any(valid):
            return np.zeros((0, 2), dtype=float)

        # Step 3. Transform valid polar beams from robot frame to world frame
        r_v = ranges_arr[valid]
        a_v = angles[valid]
        lx = r_v * np.cos(a_v)
        ly = r_v * np.sin(a_v)

        rx, ry, rth = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
        c, s = math.cos(rth), math.sin(rth)
        wx = rx + c * lx - s * ly
        wy = ry + s * lx + c * ly
        return np.column_stack((wx, wy))

    # 02.4 FILTER STATIC OBSTACLE POINTS - - -
    def filter_static_points(self, world_points):
        """
        WHY : Discards scan points that land on known static obstacles or outside the map bounds

        HOW : Maps world (x, y) coordinates into grid indices and rejects out-of-bounds or static_mask cells

        RETURNS : Float array of shape (M, 2) containing non-static foreground points
        """
        pts = np.asarray(world_points, dtype=float)

        # WATCH : Return empty (0, 2) array when given no input points
        if pts.size == 0:
            return np.zeros((0, 2), dtype=float)

        # Step 1. Convert world points to grid indices and check map bounds
        gx = np.floor((pts[:, 0] - self.origin_x) / self.res).astype(np.int32)
        gy = np.floor((pts[:, 1] - self.origin_y) / self.res).astype(np.int32)
        in_bounds = (gx >= 0) & (gx < self.map_w) & (gy >= 0) & (gy < self.map_h)

        # Step 2. Keep only in-bounds points whose grid cell is not marked static
        keep = np.zeros(len(pts), dtype=bool)
        valid_idx = np.where(in_bounds)[0]
        if len(valid_idx) > 0:
            is_static = self.static_mask[gy[valid_idx], gx[valid_idx]]
            keep[valid_idx] = ~is_static

        return pts[keep]

    # 02.5 CLUSTER FOREGROUND POINTS - - -
    def cluster_points(self, dynamic_points):
        """
        WHY : Groups nearby non-static points into candidate pedestrian detections

        HOW : Runs breadth-first radius clustering within cluster_radius and averages points for clusters meeting min_points

        RETURNS : List of (cx, cy) cluster centroid tuples
        """
        pts = np.asarray(dynamic_points, dtype=float)

        # WATCH : Return empty list when no dynamic points remain
        if len(pts) == 0:
            return []

        # Step 1. Compute pairwise squared distances across all dynamic points
        visited = np.zeros(len(pts), dtype=bool)
        detections = []
        r2 = self.cluster_radius ** 2
        diffs = pts[:, None, :] - pts[None, :, :]
        dist2_all = diffs[:, :, 0] ** 2 + diffs[:, :, 1] ** 2

        # Step 2. Expand connected components within cluster_radius and record valid centroids
        for i in range(len(pts)):
            if visited[i]:
                continue

            queue = [i]
            visited[i] = True
            member_indices = []

            while queue:
                curr = queue.pop(0)
                member_indices.append(curr)
                neighbors = np.where((~visited) & (dist2_all[curr] <= r2))[0]
                for nb in neighbors:
                    visited[nb] = True
                    queue.append(int(nb))

            # WATCH : Ignore small point groups below min_points to reject stray noise
            if len(member_indices) < self.min_points:
                continue

            cluster_pts = pts[member_indices]
            cx = float(np.mean(cluster_pts[:, 0]))
            cy = float(np.mean(cluster_pts[:, 1]))
            detections.append((cx, cy))

        return detections

    # 02.6 UPDATE PEDESTRIAN TRACKS - - -
    def update(self, world_pts, dt=0.1):
        """
        WHY : Advances pedestrian tracks from a new batch of world-frame LiDAR points

        HOW : Filters static points, clusters detections, matches against constant-velocity predictions, and prunes stale tracks

        RETURNS : List of observation dicts with id, x, y, vx, and vy for active detections
        """
        # Step 1. Filter static points, cluster detections, and project predicted track positions
        step_dt = max(float(dt), 1e-3)
        dyn_pts = self.filter_static_points(world_pts)
        detections = self.cluster_points(dyn_pts)

        predicted_xy = {}
        for tid, tr in self.tracks.items():
            predicted_xy[tid] = (tr["x"] + tr["vx"] * step_dt, tr["y"] + tr["vy"] * step_dt)

        # Step 2. Associate detections to predicted tracks via greedy nearest-neighbor within max_assoc_dist
        unmatched_tracks = set(self.tracks.keys())
        observations = []

        for det_x, det_y in detections:
            best_tid = None
            best_dist = self.max_assoc_dist

            for tid in list(unmatched_tracks):
                px, py = predicted_xy[tid]
                d = math.hypot(det_x - px, det_y - py)
                if d <= best_dist:
                    best_dist = d
                    best_tid = tid

            if best_tid is not None:
                # Smooth velocity with exponential filter (vel_alpha) and reset missed counter
                tr = self.tracks[best_tid]
                inst_vx = (det_x - tr["x"]) / step_dt
                inst_vy = (det_y - tr["y"]) / step_dt
                vx = self.vel_alpha * inst_vx + (1.0 - self.vel_alpha) * tr["vx"]
                vy = self.vel_alpha * inst_vy + (1.0 - self.vel_alpha) * tr["vy"]

                tr["x"] = det_x
                tr["y"] = det_y
                tr["vx"] = vx
                tr["vy"] = vy
                tr["missed"] = 0
                unmatched_tracks.remove(best_tid)

                observations.append({"id": best_tid, "x": det_x, "y": det_y, "vx": vx, "vy": vy})
            else:
                # Initialize a new track with zero initial velocity
                tid = f"ped_{self._next_id}"
                self._next_id += 1
                self.tracks[tid] = {"x": det_x, "y": det_y, "vx": 0.0, "vy": 0.0, "missed": 0}
                observations.append({"id": tid, "x": det_x, "y": det_y, "vx": 0.0, "vy": 0.0})

        # Step 3. Increment missed counts for unmatched tracks and remove tracks exceeding max_missed_steps
        for tid in list(unmatched_tracks):
            tr = self.tracks[tid]
            tr["missed"] += 1
            # WATCH : Delete tracks that remain unmatched past max_missed_steps
            if tr["missed"] > self.max_missed_steps:
                del self.tracks[tid]

        return observations

# 03. NOISY GROUND-TRUTH OBSERVATION GENERATOR - - - -

# 03.1 GENERATE NOISY PEDESTRIAN DETECTIONS - - -
def noisy_observations_from_gt(gt_pedestrians, rng, pos_std=0.06, vel_std=0.08, detect_prob=0.92, false_alarm_rate=0.03, arena_half=6.0):
    """
    WHY : Simulates imperfect pedestrian detections from ground-truth states for open-arena experiments

    HOW : Applies random missed detections, Gaussian position/velocity noise, and optional uniform clutter

    RETURNS : List of noisy observation dictionaries including true detections and any false alarms
    """
    # Step 1. Sample noisy detections from ground-truth pedestrians according to detect_prob
    obs = []
    for i, ped in enumerate(gt_pedestrians or []):
        # WATCH : Randomly drop detections according to 1 - detect_prob
        if rng.random() > float(detect_prob):
            continue

        x = float(ped["x"]) + float(rng.gauss(0.0, pos_std))
        y = float(ped["y"]) + float(rng.gauss(0.0, pos_std))
        vx = float(ped.get("vx", 0.0)) + float(rng.gauss(0.0, vel_std))
        vy = float(ped.get("vy", 0.0)) + float(rng.gauss(0.0, vel_std))
        obs.append({"id": ped.get("name", ped.get("id", f"ped_{i}")), "x": x, "y": y, "vx": vx, "vy": vy, "radius": float(ped.get("radius", 0.25))})

    # Step 2. Optionally inject a false-alarm clutter detection inside the arena bounds
    for _ in range(int(rng.random() < float(false_alarm_rate))):
        obs.append({"id": f"clutter_{int(rng.random() * 1e6)}", "x": float(rng.uniform(-float(arena_half), float(arena_half))), "y": float(rng.uniform(-float(arena_half), float(arena_half))), "vx": float(rng.gauss(0.0, vel_std)), "vy": float(rng.gauss(0.0, vel_std)), "radius": float(rng.uniform(0.10, 0.30))})

    return obs