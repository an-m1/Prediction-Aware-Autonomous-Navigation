import heapq
import math
import numpy as np

from grid_utils import inflate_disc

# A* (A-Star) is a grid-based, deterministic global path planning algorithm.
# It uses an admissible heuristic (Euclidean distance) to guarantee an optimal path
# on the discrete occupancy grid.

class AStarPlanner:
    """Sets up the A* planner with an occupancy grid, metric resolution (0.05 m/px),
    origin coordinates, and the robot's physical radius for obstacle inflation."""

    def __init__(self, grid, resolution, origin_x, origin_y, robot_radius=0.18):
        self.grid = np.array(grid)
        self.map_h, self.map_w = self.grid.shape
        self.res = float(resolution)
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.robot_radius = float(robot_radius)
        # Converts robot's physical radius to pixels for safety boundary inflation
        self.inflation_px = int(math.ceil(self.robot_radius / self.res))
        # Pre-computes the obstacle mask so path planning queries stay fast
        self.blocked = self._compute_inflated_grid()
        self.last_explored_edges = []

    def _world_to_grid(self, x_m, y_m):
        gx = int((x_m - self.origin_x) / self.res)
        gy = int((y_m - self.origin_y) / self.res)
        return gx, gy

    def _grid_to_world(self, gx, gy):
        x_m = self.origin_x + (gx + 0.5) * self.res
        y_m = self.origin_y + (gy + 0.5) * self.res
        return x_m, y_m

    def _compute_inflated_grid(self):
        """
        Finds every obstacle pixel and puffs it outward by a circle of radius self.inflation_px.
        Matches the exact costmap inflation used by RRT for fair comparison.
        """
        if np.max(self.grid) <= 100 and np.any(self.grid == 100):
            # ROS OccupancyGrid convention: 100 is occupied, -1 is unknown
            is_obs = (self.grid >= 50) | (self.grid == -1)
        else:
            # Image / PGM convention: 0 is occupied (black), 255 is free (white)
            is_obs = (self.grid < 128)

        # Keep the un-inflated mask: it is what tells "the robot is genuinely
        # inside an obstacle" apart from "the robot is merely inside the safety halo".
        self.raw_obs = np.copy(is_obs)

        r = self.inflation_px
        blocked = inflate_disc(is_obs, r)

        return blocked

    def _snap_to_free(self, gx, gy, max_cells=60):
        """Nearest cell that is outside the inflation halo, found by ring search.

        Used when the requested start/goal is physically in free space but sits
        inside the safety halo of a nearby obstacle. Returning None means truly
        trapped (inside a real obstacle, or no halo-free cell within max_cells).
        """
        for d in range(0, max_cells + 1):
            best = None
            best_d2 = None
            for dy in range(-d, d + 1):
                for dx in range(-d, d + 1):
                    if max(abs(dx), abs(dy)) != d:
                        continue            # only the ring at Chebyshev radius d
                    nx, ny = gx + dx, gy + dy
                    if not (0 <= nx < self.map_w and 0 <= ny < self.map_h):
                        continue
                    if self.blocked[ny, nx]:
                        continue
                    d2 = dx * dx + dy * dy
                    if best_d2 is None or d2 < best_d2:
                        best, best_d2 = (nx, ny), d2
            if best is not None:
                return best
        return None

    def resolve_start(self, start_xy):
        """Return (plannable_xy, was_snapped) for a start pose.

        This is the fix for the replan bail-out: `plan()` used to return None the
        moment the start cell fell inside the inflated footprint, which happens to
        ~28% of otherwise-free poses in the warehouse map (anywhere within 0.28 m
        of a rack). A path from a few centimetres away almost always exists.
        """
        gx, gy = self._world_to_grid(float(start_xy[0]), float(start_xy[1]))
        if not (0 <= gx < self.map_w and 0 <= gy < self.map_h):
            return start_xy, False
        if not self.blocked[gy, gx]:
            return start_xy, False
        # Inside the halo but not inside an actual obstacle -> snap out of the halo
        if not self.raw_obs[gy, gx]:
            snap = self._snap_to_free(gx, gy)
            if snap is not None:
                return self._grid_to_world(*snap), True
        return start_xy, False

    def set_dynamic_obstacles(self, circles):
        """Stamp transient circles (x, y, radius) into the planning mask.

        Used to route the global path *around* a pedestrian that has stopped in
        an aisle, instead of waiting behind it forever.
        """
        if not hasattr(self, "_base_blocked"):
            self._base_blocked = np.copy(self.blocked)
        self.blocked = np.copy(self._base_blocked)
        for (cx, cy, r) in circles or []:
            rr = int(math.ceil(float(r) / self.res))
            gx, gy = self._world_to_grid(float(cx), float(cy))
            for dy in range(-rr, rr + 1):
                for dx in range(-rr, rr + 1):
                    if dx * dx + dy * dy <= rr * rr:
                        nx, ny = gx + dx, gy + dy
                        if 0 <= nx < self.map_w and 0 <= ny < self.map_h:
                            self.blocked[ny, nx] = True

    def clear_dynamic_obstacles(self):
        if hasattr(self, "_base_blocked"):
            self.blocked = np.copy(self._base_blocked)

    def _is_point_valid(self, x, y):
        """Checks if continuous world coordinate is inside the map and clear of obstacles."""
        gx, gy = self._world_to_grid(x, y)
        if not (0 <= gx < self.map_w and 0 <= gy < self.map_h):
            return False
        return not self.blocked[gy, gx]

    def plan(self, start_xy, goal_xy):
        """
        Plans an optimal path from start_xy to goal_xy on the 8-connected grid.
        Returns a list of (x, y) tuples from start to goal in meters, or None if no path found.

        A start/goal that lies in free space but inside the inflated safety halo is
        snapped to the nearest halo-free cell and re-attached, instead of aborting.
        """
        start_x, start_y = float(start_xy[0]), float(start_xy[1])
        goal_x, goal_y = float(goal_xy[0]), float(goal_xy[1])
        self.last_explored_edges = []

        start_gx, start_gy = self._world_to_grid(start_x, start_y)
        goal_gx, goal_gy = self._world_to_grid(goal_x, goal_y)

        # Resolve start: only fail when the robot is genuinely inside an obstacle
        prepend_start = False
        if not (0 <= start_gx < self.map_w and 0 <= start_gy < self.map_h):
            return None
        if self.blocked[start_gy, start_gx]:
            if self.raw_obs[start_gy, start_gx]:
                return None                     # truly inside a rack/wall
            snap = self._snap_to_free(start_gx, start_gy)
            if snap is None:
                return None
            start_gx, start_gy = snap
            prepend_start = True

        # Resolve goal the same way (a goal in the halo is still physically reachable)
        if not (0 <= goal_gx < self.map_w and 0 <= goal_gy < self.map_h):
            return None
        if self.blocked[goal_gy, goal_gx]:
            if self.raw_obs[goal_gy, goal_gx]:
                return None
            snap = self._snap_to_free(goal_gx, goal_gy)
            if snap is None:
                return None
            goal_gx, goal_gy = snap

        if (start_gx, start_gy) == (goal_gx, goal_gy):
            if prepend_start:
                return [(start_x, start_y), self._grid_to_world(goal_gx, goal_gy), (goal_x, goal_y)]
            return [(start_x, start_y), (goal_x, goal_y)]

        # 8-connected grid moves with (dx, dy, move_cost)
        SQRT2 = math.sqrt(2.0)
        motions = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (-1, -1, SQRT2)
        ]

        # Priority queue stores: (f_score, counter, (gx, gy))
        counter = 0
        open_set = []
        start_h = math.hypot(start_gx - goal_gx, start_gy - goal_gy) * self.res
        heapq.heappush(open_set, (start_h, counter, (start_gx, start_gy)))

        g_scores = {(start_gx, start_gy): 0.0}
        came_from = {}
        closed_set = set()

        while open_set:
            current_f, _, current = heapq.heappop(open_set)
            cgx, cgy = current

            if current in closed_set:
                continue
            closed_set.add(current)

            if current == (goal_gx, goal_gy):
                # Goal reached: reconstruct path
                raw_path = [current]
                while raw_path[-1] in came_from:
                    raw_path.append(came_from[raw_path[-1]])
                raw_path.reverse()

                # Convert to world meters and attach exact start and goal coordinates
                world_path = []
                if prepend_start:
                    world_path.append((start_x, start_y))
                else:
                    world_path.append((start_x, start_y))
                for gx, gy in raw_path[1:-1]:
                    world_path.append(self._grid_to_world(gx, gy))
                world_path.append((goal_x, goal_y))
                return world_path

            current_g = g_scores[current]

            for dx, dy, move_cost in motions:
                ngx, ngy = cgx + dx, cgy + dy
                neighbor = (ngx, ngy)

                if neighbor in closed_set:
                    continue

                if not (0 <= ngx < self.map_w and 0 <= ngy < self.map_h):
                    continue

                if self.blocked[ngy, ngx]:
                    continue

                # Prevent diagonal corner cutting through adjacent obstacles
                if dx != 0 and dy != 0:
                    if self.blocked[cgy, ngx] and self.blocked[ngy, cgx]:
                        continue

                tentative_g = current_g + move_cost * self.res

                if tentative_g < g_scores.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    g_scores[neighbor] = tentative_g
                    if len(self.last_explored_edges) < 4000:
                        self.last_explored_edges.append((
                            self._grid_to_world(cgx, cgy),
                            self._grid_to_world(ngx, ngy),
                        ))
                    h_score = math.hypot(ngx - goal_gx, ngy - goal_gy) * self.res
                    f_score = tentative_g + h_score
                    counter += 1
                    heapq.heappush(open_set, (f_score, counter, neighbor))

        return None  # Path not found

    @staticmethod
    def resample_path(path, spacing=0.1):
        """Resamples path into equidistant waypoints for smooth local trajectory tracking."""
        if not path or len(path) < 2:
            return path
        resampled = [path[0]]
        for i in range(len(path) - 1):
            p1 = path[i]
            p2 = path[i + 1]
            dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            if dist < 1e-6:
                continue
            steps = max(1, int(math.ceil(dist / spacing)))
            for s in range(1, steps):
                t = s / float(steps)
                resampled.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
            resampled.append(p2)
        return resampled
