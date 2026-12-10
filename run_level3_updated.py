"""
RUN_LEVEL3_UPDATED ::: WAREHOUSE 2X2 BENCHMARK WITH LIDAR SIMULATION

=================================

# WHY :
# Evaluates 2x2 planner/controller combinations in a warehouse rack environment using simulated 2D LiDAR tracking.

# HOW :
# 1. Builds warehouse rack geometry, occupancy grids, clearance maps, and aisle pedestrian scripts
# 2. Simulates noisy 2D LiDAR scans, tracks dynamic clusters, and checks path/clearance constraints
# 3. Runs paired Level 3 trials sequentially or in parallel with optional live ROS 2 publishing and exports CSV/JSON/PNG outputs
# 4. Delegates statistical summaries and w_risk sweep reporting to stats_utils

# OUTPUT :
# Trial CSV/JSON files, trace JSON, scenario grid PNGs, w_risk sweep outputs, and stats JSON
"""

# 01. LIBRARY IMPORTS - - - -

# WHY : Standard library tools, plotting, array math, statistical helpers, and navigation/benchmark modules

import argparse  # CLI option parsing
import csv  # CSV table export
import json  # JSON report and trace serialization
import math  # Geometry, trigonometry, and rounding helpers
import multiprocessing  # Parallel worker execution for trials
import random  # Reproducible scenario sampling, scripts, and sensor RNGs
import time  # High-resolution timing for planning and control loops
import zlib  # Deterministic per-config observation seed offsets
from pathlib import Path  # Output directory and file path management

import matplotlib.pyplot as plt  # Scenario trace grid plotting
from matplotlib.patches import Circle, Rectangle  # Obstacle shapes on matplotlib axes
import numpy as np  # Array math, grids, and distance calculations

from stats_utils import (_bootstrap_ci_95, _holm_adjust, _mcnemar_p, _wilcoxon_two_sided, plot_w_risk_sweep, report_level3_stats, summarize_2x2_stats, summarize_w_risk_sweep)  # Shared statistical analysis and sweep plotting helpers
from astar import AStarPlanner  # Grid A* global planner
from dwb import DWBLocalPlanner  # Reactive DWB local controller
from rrt import RRTPlanner  # Sampling-based RRT global planner
from mdwb import MDWBLocalPlanner  # Markov prediction-aware DWB local controller
from lidar_tracker import LidarPedestrianTracker  # 2D LiDAR dynamic point filtering and tracking
from grid_utils import inflate_disc  # Morphological disc inflation helper
from pedestrian_motion import evaluate_pedestrians, move_pedestrians  # Scripted pedestrian motion and Gazebo pose sync
from run_level2 import CRUISE, HALF, ORIGIN, PLAN_RADIUS, RADIUS, RES, generate_level2_map_pgm  # Arena constants and PGM map writer

# 02. CONSTANTS AND CACHES - - - -

# WHY : Defines 2x2 benchmark configs, warehouse layout dimensions, staging points, and lookup caches
# HOW : Stores layout parameters as tuples/constants and caches derived grids, masks, and beam angles by key

CONFIGS = [("AStar", "DWB"), ("RRT", "DWB"), ("AStar", "MDWB"), ("RRT", "MDWB")]

CONFIG_COLORS = {"AStar+DWB": "tab:blue", "RRT+DWB": "tab:orange", "AStar+MDWB": "tab:green", "RRT+MDWB": "tab:purple"}

AISLE_W = 2.35
RACK_GAP = 1.60
RACK_COLUMNS = ((-4.60, -4.05), (-1.75, -1.20), (1.20, 1.75), (4.05, 4.60))
RACK_BANDS = ((-4.60, -1.15), (1.15, 4.60))

WAREHOUSE_STAGING_POINTS = ((-5.5, -5.5), (5.5, -5.5), (-5.5, 5.5), (5.5, 5.5), (-5.5, 3.0), (5.5, -3.0), (-5.5, -3.0), (5.5, 3.0), (-2.70, -5.5), (0.0, -5.5), (2.70, -5.5), (-2.70, 5.5), (0.0, 5.5), (2.70, 5.5))

_FREE_DIST_CACHE = {}
_STATIC_OCC_CACHE = {}
_BEAM_ANGLE_CACHE = {}
_INFLATED_STATIC_CACHE = {}

# 03. WAREHOUSE LAYOUT AND SCENARIO SAMPLING - - - -

# 03.1 BUILD WAREHOUSE RACK RECTANGLES - - -
def _build_rack_rects():
    """
    WHY : Partitions warehouse rack columns and bands into individual shelving rectangles

    HOW : Subdivides bands taller than 2.5 m into two rack units separated by RACK_GAP

    RETURNS : Tuple of (cx, cy, width, height) rack tuples
    """
    racks = []
    for x0, x1 in RACK_COLUMNS:
        cx, w = 0.5 * (x0 + x1), (x1 - x0)
        for y0, y1 in RACK_BANDS:
            n_units = 2 if (y1 - y0) > 2.5 else 1
            unit = ((y1 - y0) - RACK_GAP * (n_units - 1)) / n_units
            for i in range(n_units):
                by0 = y0 + i * (unit + RACK_GAP)
                racks.append((cx, by0 + 0.5 * unit, w, unit))
    return tuple(racks)

WAREHOUSE_RACKS = _build_rack_rects()

# 03.2 BUILD WAREHOUSE OBSTACLE DICTS - - -
def warehouse_obstacles():
    """
    WHY : Formats warehouse rack rectangles as obstacle dictionaries for clearance and plotting

    HOW : Maps each (cx, cy, w, h) rack tuple to a labeled axis-aligned box dictionary

    RETURNS : List of obstacle dictionaries
    """
    return [{"type": "box", "x": rx, "y": ry, "w": rw, "h": rh, "yaw": 0.0, "label": f"R{i + 1}"} for i, (rx, ry, rw, rh) in enumerate(WAREHOUSE_RACKS)]

# 03.3 RASTERIZE OBSTACLES TO GRID - - -
def _rasterize_obstacles(obstacles, resolution=RES):
    """
    WHY : Converts arena walls and box obstacles into a ROS-convention uint8 occupancy grid

    HOW : Initializes free cells to 255, stamps border walls and rotated/axis-aligned boxes to 0

    RETURNS : Uint8 2D NumPy occupancy grid
    """
    n = round(2 * HALF / resolution)
    grid = np.full((n, n), 255, dtype=np.uint8)
    wall = max(1, round(0.1 / resolution))
    grid[:wall, :] = grid[-wall:, :] = 0
    grid[:, :wall] = grid[:, -wall:] = 0

    yy, xx = np.indices(grid.shape, dtype=float)
    wx = ORIGIN + (xx + 0.5) * resolution
    wy = ORIGIN + (yy + 0.5) * resolution

    for ob in obstacles:
        c, s = math.cos(ob.get("yaw", 0.0)), math.sin(ob.get("yaw", 0.0))
        dx, dy = wx - ob["x"], wy - ob["y"]
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        grid[(np.abs(lx) <= ob["w"] / 2) & (np.abs(ly) <= ob["h"] / 2)] = 0
    return grid

# 03.4 BUILD WAREHOUSE OCCUPANCY GRID - - -
def build_warehouse_grid():
    """
    WHY : Constructs the static occupancy grid for the warehouse benchmark layout

    HOW : Calls _rasterize_obstacles with warehouse_obstacles()

    RETURNS : Uint8 2D NumPy occupancy grid
    """
    return _rasterize_obstacles(warehouse_obstacles())

# 03.5 COMPUTE SIGNED SCENE CLEARANCE - - -
def scene_clearance(x, y, obstacles, robot_radius=RADIUS):
    """
    WHY : Computes signed clearance from point (x, y) to the nearest arena wall or rack minus robot_radius

    HOW : Checks distance to [-HALF, HALF] walls and signed/unsigned distance to each box obstacle

    RETURNS : Signed clearance distance in meters
    """
    d = min(HALF - abs(x), HALF - abs(y))
    for ob in obstacles:
        c, s = math.cos(ob.get("yaw", 0.0)), math.sin(ob.get("yaw", 0.0))
        dx, dy = x - ob["x"], y - ob["y"]
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        qx = max(abs(lx) - ob["w"] / 2, 0.0)
        qy = max(abs(ly) - ob["h"] / 2, 0.0)

        # WATCH : Use negative penetration depth when (x, y) lies inside a box obstacle
        if qx == 0.0 and qy == 0.0:
            dist = -min(ob["w"] / 2 - abs(lx), ob["h"] / 2 - abs(ly))
        else:
            dist = math.hypot(qx, qy)
        d = min(d, dist)
    return d - float(robot_radius)

# 03.6 COMPUTE CACHED FREE-SPACE DISTANCE MAP - - -
def _free_distance_map(grid):
    """
    WHY : Computes approximate metric distance from each free cell to the nearest occupied cell

    HOW : Evaluates local offsets within [-80, 80] cells (< 4.0 m) from occupied cells and caches by grid bytes

    RETURNS : Float 2D distance array
    """
    key = (grid.shape, grid.tobytes())
    dist = _FREE_DIST_CACHE.get(key)
    if dist is None:
        free = grid >= 128
        occ_y, occ_x = np.nonzero(~free)
        dist = np.full(grid.shape, np.inf, dtype=float)
        if len(occ_x):
            for dy in range(-80, 81):
                ys = np.clip(occ_y + dy, 0, grid.shape[0] - 1)
                within = np.abs(dy) * RES
                for dx in range(-80, 81):
                    d = math.hypot(dx * RES, within)
                    if d >= 4.0:
                        continue
                    xs = np.clip(occ_x + dx, 0, grid.shape[1] - 1)
                    np.minimum.at(dist, (ys, xs), d)
        _FREE_DIST_CACHE.clear()
        _FREE_DIST_CACHE[key] = dist
    return dist

# 03.7 FIND NEAREST FREE COORDINATE WITH CLEARANCE - - -
def _find_nearest_free_xy(xy, grid, min_clearance_m=PLAN_RADIUS + 0.15, max_search_m=2.0):
    """
    WHY : Snaps a candidate start or goal point to a nearby free location with sufficient clearance

    HOW : Searches a square window around xy in _free_distance_map and picks the closest cell meeting min_clearance_m

    RETURNS : Tuple (wx, wy) of snapped free-space world coordinates
    """
    dist = _free_distance_map(grid)
    gx = int((float(xy[0]) - ORIGIN) / RES)
    gy = int((float(xy[1]) - ORIGIN) / RES)
    rad = int(math.ceil(max_search_m / RES))
    x0, x1 = max(0, gx - rad), min(grid.shape[1], gx + rad + 1)
    y0, y1 = max(0, gy - rad), min(grid.shape[0], gy + rad + 1)
    window = dist[y0:y1, x0:x1]
    ok = window >= min_clearance_m

    # WATCH : Fall back to the highest-clearance cell in the window if none meet min_clearance_m
    if not np.any(ok):
        idx = np.unravel_index(int(np.argmax(window)), window.shape)
        return (ORIGIN + (x0 + idx[1] + 0.5) * RES, ORIGIN + (y0 + idx[0] + 0.5) * RES)

    gy_i, gx_i = np.nonzero(ok)
    d2 = (gx_i + x0 - gx) ** 2 + (gy_i + y0 - gy) ** 2
    best = int(np.argmin(d2))
    return (ORIGIN + (gx_i[best] + x0 + 0.5) * RES, ORIGIN + (gy_i[best] + y0 + 0.5) * RES)

# 03.8 CHECK INITIAL PEDESTRIAN CLEARANCE FOR POSE - - -
def _clear_of_peds(xy, scripts, horizon_s=2.0, step_s=0.5, margin=0.55):
    """
    WHY : Ensures a candidate start or goal is not immediately crowded by pedestrians at trial onset

    HOW : Samples pedestrian positions every step_s up to horizon_s and checks minimum separation

    RETURNS : True if clear of all pedestrians over the window; False otherwise
    """
    t = 0.0
    while t <= horizon_s + 1e-9:
        for ped in evaluate_pedestrians(t, scripts=scripts):
            if math.hypot(xy[0] - ped["x"], xy[1] - ped["y"]) <= float(ped.get("radius", 0.25)) + RADIUS + margin:
                return False
        t += step_s
    return True

# 03.9 BUILD WAREHOUSE PEDESTRIAN SCRIPTS - - -
def make_warehouse_scripts(mode, rng):
    """
    WHY : Generates pedestrian and Ped_AMR aisle-walking scripts for warehouse scenario 'a', 'b', or 'c'

    HOW : Places cross-aisle and longitudinal aisle scripts with randomized speeds and optional stops

    RETURNS : List of pedestrian script dictionaries
    """
    # Step 1. Compute cross-aisle y and west/mid/east aisle x coordinates
    cross_y = 0.5 * (RACK_BANDS[0][1] + RACK_BANDS[1][0])
    west_aisle_x = 0.5 * (RACK_COLUMNS[0][1] + RACK_COLUMNS[1][0])
    mid_aisle_x = 0.5 * (RACK_COLUMNS[1][1] + RACK_COLUMNS[2][0])
    east_aisle_x = 0.5 * (RACK_COLUMNS[2][1] + RACK_COLUMNS[3][0])

    spd_jitter = rng.uniform(0.55, 0.80)
    pause_jitter = rng.uniform(2.0, 3.5)

    ped1_waypoints = [(-5.5, cross_y), (west_aisle_x, cross_y), (mid_aisle_x, cross_y), (east_aisle_x, cross_y), (5.5, cross_y)]

    # Step 2. Build primary pedestrian scripts for scenario mode 'a', 'b', or 'c'
    scripts = []
    if mode == "a":
        scripts.append({"id": "pedestrian_1", "waypoints": ped1_waypoints, "speed": spd_jitter, "stop_at_idx": None, "stop_duration": 0.0, "radius": 0.25})
    elif mode == "b":
        scripts.append({"id": "pedestrian_1", "waypoints": ped1_waypoints, "speed": spd_jitter, "stop_at_idx": 2, "stop_duration": pause_jitter, "radius": 0.25})
    else:
        scripts.append({"id": "pedestrian_1", "waypoints": ped1_waypoints, "speed": rng.uniform(0.60, 0.85), "stop_at_idx": 2, "stop_duration": rng.uniform(1.0, 2.0), "radius": 0.25})
        scripts.append({"id": "pedestrian_2", "waypoints": [(mid_aisle_x, 4.80), (mid_aisle_x, cross_y), (mid_aisle_x, -4.80)], "speed": rng.uniform(0.50, 0.75), "stop_at_idx": 1, "stop_duration": rng.uniform(1.0, 2.0), "radius": 0.25})

    # Step 3. Add longitudinal Ped_AMR scripts along west and east aisles
    scripts.append({"id": "ped_amr_1", "waypoints": [(west_aisle_x - 0.25, -4.20), (west_aisle_x - 0.25, cross_y), (west_aisle_x - 0.25, 4.20)], "speed": rng.uniform(0.50, 0.75), "stop_at_idx": None, "stop_duration": 0.0, "radius": 0.25})
    scripts.append({"id": "ped_amr_2", "waypoints": [(east_aisle_x + 0.25, 4.20), (east_aisle_x + 0.25, cross_y), (east_aisle_x + 0.25, -4.20)], "speed": rng.uniform(0.50, 0.75), "stop_at_idx": None, "stop_duration": 0.0, "radius": 0.25})
    return scripts

# 03.10 BACKWARD-COMPATIBLE SCRIPT WRAPPER - - -
def make_scenario_scripts(mode, start_xy, goal_xy, rng):
    """
    WHY : Preserves the Level 3 script builder signature while delegating to make_warehouse_scripts

    HOW : Forwards mode and rng to make_warehouse_scripts

    RETURNS : List of pedestrian script dictionaries
    """
    return make_warehouse_scripts(mode, rng)

# 03.11 SAMPLE FEASIBLE WAREHOUSE START AND GOAL - - -
def sample_warehouse_scenario(rng, grid, mode="b"):
    """
    WHY : Samples a well-separated, obstacle-clear, and initially pedestrian-clear start/goal pair

    HOW : Draws staging pairs at least 7.5 m apart, jitters and snaps to free space, and validates clearance

    RETURNS : Scenario dictionary {"start": s_xy, "goal": g_xy, "obstacles": obstacles}
    """
    obstacles = warehouse_obstacles()
    scripts = make_warehouse_scripts(mode, rng)
    pair_pool = [(s, g) for s in WAREHOUSE_STAGING_POINTS for g in WAREHOUSE_STAGING_POINTS if math.hypot(g[0] - s[0], g[1] - s[1]) >= 7.5]

    for _ in range(300):
        raw_s, raw_g = rng.choice(pair_pool)
        s_xy = _find_nearest_free_xy((raw_s[0] + rng.uniform(-0.2, 0.2), raw_s[1] + rng.uniform(-0.2, 0.2)), grid, min_clearance_m=PLAN_RADIUS + 0.15)
        g_xy = _find_nearest_free_xy((raw_g[0] + rng.uniform(-0.2, 0.2), raw_g[1] + rng.uniform(-0.2, 0.2)), grid, min_clearance_m=PLAN_RADIUS + 0.15)

        if scene_clearance(s_xy[0], s_xy[1], obstacles, robot_radius=PLAN_RADIUS) <= 0.05:
            continue
        if scene_clearance(g_xy[0], g_xy[1], obstacles, robot_radius=PLAN_RADIUS) <= 0.05:
            continue
        if not all(_clear_of_peds(pt, scripts) for pt in (s_xy, g_xy)):
            continue
        return {"start": s_xy, "goal": g_xy, "obstacles": obstacles}

    # WATCH : Raise RuntimeError if 300 sampling attempts fail to find a valid start/goal pair
    raise RuntimeError("Could not sample a feasible warehouse start/goal pair")

# 04. LIDAR SIMULATION AND MASKS - - - -

# 04.1 COMPUTE OR FETCH STATIC OCCUPANCY MASK - - -
def _static_occ_mask(grid):
    """
    WHY : Builds and caches a boolean static obstacle mask matching grid conventions

    HOW : Handles 0-100 ROS occupancy grids and 0-255 image grids, caching by grid shape and bytes

    RETURNS : Boolean 2D NumPy obstacle mask
    """
    key = (grid.shape, grid.tobytes())
    mask = _STATIC_OCC_CACHE.get(key)
    if mask is None:
        if np.max(grid) <= 100 and np.any(grid == 100):
            mask = (grid >= 50) | (grid == -1)
        else:
            mask = grid < 128
        _STATIC_OCC_CACHE.clear()
        _STATIC_OCC_CACHE[key] = mask
    return mask

# 04.2 COMPUTE OR FETCH LIDAR BEAM ANGLES - - -
def _beam_angles(num_beams):
    """
    WHY : Returns evenly spaced 360-degree scan angles in [-pi, pi) for num_beams

    HOW : Looks up or creates a cached NumPy angle array

    RETURNS : Float 1D array of beam angles in radians
    """
    angles = _BEAM_ANGLE_CACHE.get(num_beams)
    if angles is None:
        angles = np.linspace(-math.pi, math.pi, num_beams, endpoint=False)
        _BEAM_ANGLE_CACHE[num_beams] = angles
    return angles

# 04.3 SIMULATE 2D LIDAR WORLD POINTS - - -
def simulate_lidar_world_points(robot_pose, grid, gt_peds, num_beams=180, max_range=8.0, range_step=0.05, noise_std=0.02, angle_noise_std=0.004, range_sigma_frac=0.012, dropout_rate=0.05, rng=None):
    """
    WHY : Ray-marches 2D LiDAR beams against static obstacles and pedestrians with realistic noise/dropouts

    HOW : Samples range steps along perturbed beam directions, detects first hit on static map or pedestrian discs, and adds range noise/dropouts

    RETURNS : Float array of shape (K, 2) containing world-frame scan hit points
    """
    # Step 1. Unpack robot pose and march range samples along all scan beams
    rx, ry, rth = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
    map_h, map_w = grid.shape
    static_occ = _static_occ_mask(grid)

    angles = _beam_angles(num_beams)
    if rng is not None:
        angles = angles + np.array([rng.gauss(0.0, angle_noise_std) for _ in range(num_beams)], dtype=float)
    dists = np.arange(range_step, max_range + range_step, range_step)
    beam_th = rth + angles
    ca = np.cos(beam_th)
    sa = np.sin(beam_th)

    px = rx + dists[None, :] * ca[:, None]
    py = ry + dists[None, :] * sa[:, None]
    gx = np.floor((px - ORIGIN) / RES).astype(np.int32)
    gy = np.floor((py - ORIGIN) / RES).astype(np.int32)

    # Step 2. Test hits against map bounds, static obstacles, and circular pedestrians
    hit = (gx < 0) | (gx >= map_w) | (gy < 0) | (gy >= map_h)
    hit |= static_occ[np.clip(gy, 0, map_h - 1), np.clip(gx, 0, map_w - 1)]
    for ped in gt_peds or []:
        cx, cy, cr = float(ped["x"]), float(ped["y"]), float(ped.get("radius", 0.25))
        hit |= (px - cx) ** 2 + (py - cy) ** 2 <= cr * cr

    has_hit = hit.any(axis=1)

    # WATCH : Return empty (0, 2) array when no beam intersects an obstacle or pedestrian
    if not np.any(has_hit):
        return np.zeros((0, 2), dtype=float)

    # Step 3. Extract first hit distance per beam and apply range noise and random dropouts
    sel = np.nonzero(has_hit)[0]
    hit_r = dists[np.argmax(hit, axis=1)[sel]]
    if rng is not None:
        noise = np.array([rng.gauss(0.0, noise_std + range_sigma_frac * r) for r in hit_r], dtype=float)
        r_noisy = np.maximum(0.05, hit_r + noise)
        at_max = hit_r >= max_range - 1e-9
        keep = np.array([rng.random() > dropout_rate for _ in range(len(sel))], dtype=bool) | at_max
        sel = sel[keep]
        r_noisy = r_noisy[keep]
        at_max = at_max[keep]

        # WATCH : Return empty (0, 2) array if all non-max-range hits were dropped
        if len(sel) == 0:
            return np.zeros((0, 2), dtype=float)

        r_noisy = np.where(at_max, np.maximum(0.05, r_noisy + np.array([rng.gauss(0.0, 2.0 * noise_std) for _ in range(len(r_noisy))], dtype=float)), r_noisy)
    else:
        r_noisy = np.maximum(0.05, hit_r)

    return np.column_stack((rx + r_noisy * ca[sel], ry + r_noisy * sa[sel]))

# 04.4 COMPUTE OR FETCH DILATED STATIC MASK - - -
def _inflated_static_mask(grid):
    """
    WHY : Inflates static obstacles by 2 cells so noisy range hits near racks/walls remain filtered as static

    HOW : Looks up or computes a 2-cell disc dilation of (grid < 128) keyed by grid shape and bytes

    RETURNS : Boolean 2D NumPy array of dilated static obstacles
    """
    key = (grid.shape, grid.tobytes())
    mask = _INFLATED_STATIC_CACHE.get(key)
    if mask is None:
        mask = inflate_disc(np.asarray(grid) < 128, 2)
        _INFLATED_STATIC_CACHE.clear()
        _INFLATED_STATIC_CACHE[key] = mask
    return mask

# 05. PLANNING, PREDICTION, AND METRICS - - - -

# 05.1 PLAN PATH WITHIN WALL-CLOCK BUDGET - - -
def plan_with_budget(planner_name, planner, start_xy, goal_xy, rrt_seed=None, time_budget_s=2.0):
    """
    WHY : Runs global planning while discarding paths that exceed time_budget_s

    HOW : Measures perf_counter around RRT or AStar planning and enforces the millisecond time limit

    RETURNS : Tuple (path_or_None, elapsed_ms)
    """
    t0 = time.perf_counter()
    path = planner.plan(start_xy, goal_xy, seed=rrt_seed) if planner_name == "RRT" else planner.plan(start_xy, goal_xy)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # WATCH : Reject paths whose planning duration exceeds time_budget_s
    if elapsed_ms > time_budget_s * 1000.0:
        return None, elapsed_ms
    return path, elapsed_ms

# 05.2 CHECK UPCOMING PATH CLEARANCE AND MOVING PEDESTRIANS - - -
def path_is_blocked(path, wp_idx, obstacles, pedestrians=(), margin=RADIUS * 0.5):
    """
    WHY : Checks whether upcoming path points lack static clearance or overlap a moving pedestrian

    HOW : Scans up to 12 waypoints from wp_idx against scene_clearance and moving pedestrians (speed >= 0.10 m/s)

    RETURNS : True if path is missing/exhausted, too close to obstacles, or obstructed by a moving pedestrian
    """
    # WATCH : Treat empty or exhausted paths as blocked
    if not path or wp_idx >= len(path):
        return True
    for px, py in path[wp_idx : min(len(path), wp_idx + 12)]:
        if scene_clearance(px, py, obstacles) <= margin:
            return True
        for ped_x, ped_y, ped_r, ped_speed in pedestrians:
            if ped_speed < 0.10:
                continue
            if math.hypot(px - ped_x, py - ped_y) <= RADIUS + ped_r:
                return True
    return False

# 05.3 COMPUTE MULTI-STEP BRIER SCORE - - -
def compute_brier_score(controller, robot_pose, future_peds, horizon_steps=5, step_dt=0.5):
    """
    WHY : Evaluates occupancy forecast accuracy by comparing predicted heatmaps against future ground-truth masks

    HOW : Maps horizon heatmaps to future pedestrian slices on the local window and averages MSE across steps

    RETURNS : Mean Brier score float, or None when heatmaps or future pedestrians are unavailable
    """
    predictor = getattr(controller, "predictor", controller)
    heatmaps = getattr(controller, "_latest_heatmaps", None)
    if heatmaps is None:
        heatmaps = getattr(predictor, "_latest_heatmaps", None)

    # WATCH : Return None if heatmaps or future pedestrian slices are missing
    if not heatmaps or not future_peds:
        return None

    rx, ry = float(robot_pose[0]), float(robot_pose[1])
    half_w = predictor.half_window
    n_cells = predictor.n_cells
    pred_dt = max(predictor.dt, 1e-6)

    cx = (rx - half_w) + predictor._cell_off_x
    cy = (ry - half_w) + predictor._cell_off_y
    scores = []

    for k_idx in range(min(horizon_steps, len(future_peds))):
        peds_at_k = future_peds[k_idx]
        t_ahead = (k_idx + 1) * step_dt
        l_idx = min(max(0, int(round(t_ahead / pred_dt)) - 1), len(heatmaps) - 1)
        occ_grid = heatmaps[l_idx]

        # Build binary ground-truth pedestrian occupancy mask over the local window
        gt_occ = np.zeros((n_cells, n_cells), dtype=float)
        for ped in peds_at_k:
            r_ped = float(ped.get("radius", 0.25))
            inside = ((cx - ped["x"]) ** 2 + (cy - ped["y"]) ** 2) <= (r_ped + 0.15) ** 2
            gt_occ = np.maximum(gt_occ, inside.astype(float))

        scores.append(float(np.mean((occ_grid - gt_occ) ** 2)))

    return float(np.mean(scores)) if scores else None

# 05.4 RESAMPLE PATH WAYPOINTS - - -
def _resample_path(path, step=0.1):
    """
    WHY : Subdivides path segments into approximately uniform step spacing for local tracking

    HOW : Interpolates intermediate points along each segment of length > 1e-9

    RETURNS : List of resampled (x, y) tuples
    """
    # WATCH : Return shallow copy or empty list when path has fewer than two points
    if not path or len(path) < 2:
        return list(path) if path else []

    step = max(float(step), 1e-3)
    resampled = [(float(path[0][0]), float(path[0][1]))]

    for i in range(len(path) - 1):
        x0, y0 = float(path[i][0]), float(path[i][1])
        x1, y1 = float(path[i + 1][0]), float(path[i + 1][1])
        seg_len = math.hypot(x1 - x0, y1 - y0)

        # WATCH : Skip zero-length duplicate points
        if seg_len <= 1e-9:
            continue

        n_segs = max(1, int(math.ceil(seg_len / step)))
        for k in range(1, n_segs + 1):
            t = k / n_segs
            resampled.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))

    return resampled

# 05.5 COMPUTE PATH JAGGEDNESS - - -
def _jaggedness(path):
    """
    WHY : Measures cumulative heading change across consecutive segments of a global path

    HOW : Sums wrapped angular differences between successive segment headings

    RETURNS : Cumulative turn angle in radians
    """
    # WATCH : Return 0.0 for paths with fewer than three waypoints
    if not path or len(path) < 3:
        return 0.0
    total = 0.0
    for i in range(len(path) - 2):
        th1 = math.atan2(path[i + 1][1] - path[i][1], path[i + 1][0] - path[i][0])
        th2 = math.atan2(path[i + 2][1] - path[i + 1][1], path[i + 2][0] - path[i + 1][0])
        total += abs(math.atan2(math.sin(th2 - th1), math.cos(th2 - th1)))
    return total

# 05.6 PACKAGE TRIAL METRICS AND TRACE - - -
def _pack_result(success, failure_reason, elapsed, path_arr, path, min_clear, errors, ang_accels, init_lat_ms, replan_latencies_ms, ctrl_times_ms, brier_scores, trace):
    """
    WHY : Builds standardized metric and trace dictionaries from raw simulation logs

    HOW : Computes path length, RMS tracking error, jaggedness, smoothness mean, and latency/Brier means

    RETURNS : Dictionary {"metrics": ..., "trace": ...}
    """
    return {"metrics": {"success": success, "failure_reason": failure_reason, "completion_time_s": elapsed, "path_length_m": float(np.linalg.norm(np.diff(path_arr, axis=0), axis=1).sum()) if len(path_arr) >= 2 else 0.0, "min_clearance_m": max(0.0, min_clear), "tracking_error_rms_m": float(np.sqrt(np.mean(np.square(errors)))) if errors else 0.0, "path_jaggedness_rad": _jaggedness(path), "control_smoothness": float(np.mean(ang_accels)) if ang_accels else 0.0, "initial_plan_latency_ms": init_lat_ms, "replan_count": len(replan_latencies_ms), "mean_replan_latency_ms": float(np.mean(replan_latencies_ms)) if replan_latencies_ms else 0.0, "mean_controller_ms": float(np.mean(ctrl_times_ms)) if ctrl_times_ms else 0.0, "mean_brier_score": float(np.mean(brier_scores)) if brier_scores else 0.0}, "trace": trace}

# 06. SIMULATION LOOP AND WORKER ENTRYPOINT - - - -

# 06.1 RUN SINGLE WAREHOUSE TRIAL - - -
def run_single_trial(planner_name, ctrl_name, grid, sc, scripts, rrt_seed, obs_rng, max_time=120.0, dt=0.1, w_risk=25.0, replan_time_budget_s=2.0, gz_world=None, record_trace=False, visualizer=None, trial_index=None, trial_mode=None):
    """
    WHY : Simulates one Level 3 warehouse trial with LiDAR tracking for MDWB and optional replanning

    HOW : Plans initial path, publishes the live trial frame, advances pedestrians/Gazebo poses, checks clearance/goal/replan conditions, runs local control, and logs metrics

    RETURNS : Dictionary containing "metrics" and "trace"
    """
    # Step 1. Instantiate planner, controller, and reset LiDAR tracker state
    planner = RRTPlanner(grid, RES, ORIGIN, ORIGIN, robot_radius=PLAN_RADIUS) if planner_name == "RRT" else AStarPlanner(grid, RES, ORIGIN, ORIGIN, robot_radius=PLAN_RADIUS)

    if ctrl_name == "MDWB":
        controller = MDWBLocalPlanner(grid, RES, ORIGIN, ORIGIN, robot_radius=0.20, max_vel_x=max(0.5, CRUISE), goal_tolerance=0.25, cruise_speed_mps=CRUISE, w_risk=w_risk)
    else:
        controller = DWBLocalPlanner(grid, RES, ORIGIN, ORIGIN, robot_radius=0.20, max_vel_x=max(0.5, CRUISE), goal_tolerance=0.25, cruise_speed_mps=CRUISE, w_risk=0.0)

    tracker = LidarPedestrianTracker(grid, RES, ORIGIN, ORIGIN, static_inflated=_inflated_static_mask(grid))
    tracker.reset()

    # Step 2. Plan initial path within budget
    raw_path, init_lat_ms = plan_with_budget(planner_name, planner, sc["start"], sc["goal"], rrt_seed=rrt_seed, time_budget_s=replan_time_budget_s)
    replan_latencies_ms = []
    empty_trace = {"start": list(sc["start"]), "goal": list(sc["goal"]), "obstacles": sc["obstacles"], "global_path": raw_path or [], "steps": []}

    # WATCH : Return planning_failed immediately if initial global planning fails or times out
    if not raw_path or len(raw_path) < 2:
        return _pack_result(False, "planning_failed", max_time, np.zeros((0, 2)), [], 0.0, [], [], init_lat_ms, [], [], [], empty_trace)

    # Step 3. Resample waypoints and initialize robot pose, velocity, and tracking arrays
    resampler = getattr(planner, "resample_path", _resample_path)
    path = resampler(raw_path, 0.1)
    path_arr = np.asarray(path, dtype=float)
    heading = math.atan2(path[1][1] - path[0][1], path[1][0] - path[0][0])
    pose = (sc["start"][0], sc["start"][1], heading)
    vel = (0.0, 0.0)

    # Step 4. Publish the trial layout, planned path, and starting pose to the live visualizer
    if visualizer:
        visualizer.publish_scenario(trial_mode, trial_index, planner_name, ctrl_name, sc, path)
        visualizer.publish_pose(*pose)

    wp_idx = 0
    min_clear = float("inf")
    errors = []
    ang_accels = []
    ctrl_times_ms = []
    brier_scores = []
    progress_history = [(0.0, pose[0], pose[1])]
    stall_ref_idx = 0
    last_replan_t = -5.0
    trace_steps = []

    # Step 5. Step unicycle simulation over horizon
    steps = int(round(max_time / dt))
    for step in range(steps):
        elapsed = step * dt
        x, y, th = pose
        curr_v, curr_w = vel

        gt_peds = evaluate_pedestrians(elapsed, scripts=scripts)
        if gz_world:
            move_pedestrians([(p["id"], p["x"], p["y"]) for p in gt_peds], world=gz_world)
        if visualizer:
            visualizer.publish_pedestrians(gt_peds)
            visualizer.publish_pose(*pose)

        # Evaluate minimum clearance against racks/walls and pedestrians
        clear = scene_clearance(x, y, sc["obstacles"])
        for ped in gt_peds:
            d_ped = math.hypot(x - ped["x"], y - ped["y"]) - RADIUS - float(ped.get("radius", 0.25))
            clear = min(clear, d_ped)
        min_clear = min(min_clear, clear)

        if record_trace:
            trace_steps.append({"t": elapsed, "x": x, "y": y, "th": th, "peds": [{"id": p["id"], "x": p["x"], "y": p["y"]} for p in gt_peds]})

        trace_obj = {"start": list(sc["start"]), "goal": list(sc["goal"]), "obstacles": sc["obstacles"], "global_path": path, "steps": trace_steps}

        # WATCH : Abort trial with collision if minimum clearance drops to or below zero
        if clear <= 0.0:
            return _pack_result(False, "collision", elapsed, path_arr, path, min_clear, errors, ang_accels, init_lat_ms, replan_latencies_ms, ctrl_times_ms, brier_scores, trace_obj)

        # WATCH : Mark trial successful once robot reaches within goal_tolerance of goal
        if math.dist((x, y), sc["goal"]) <= controller.goal_tolerance:
            return _pack_result(True, "", elapsed, path_arr, path, min_clear, errors, ang_accels, init_lat_ms, replan_latencies_ms, ctrl_times_ms, brier_scores, trace_obj)

        # Step 6. Replan globally when stalled over 5 s or obstructed ahead (throttled every 2 s)
        progress_history.append((elapsed, x, y))
        while stall_ref_idx < len(progress_history) and elapsed - progress_history[stall_ref_idx][0] >= 5.0:
            stall_ref_idx += 1
        stalled = False
        if stall_ref_idx > 0:
            ref_t, ref_x, ref_y = progress_history[stall_ref_idx - 1]
            if math.hypot(x - ref_x, y - ref_y) < 0.10:
                stalled = True

        ped_tuples = [(p["x"], p["y"], float(p.get("radius", 0.25)), math.hypot(p.get("vx", 0.0), p.get("vy", 0.0))) for p in gt_peds]
        blocked_ahead = path_is_blocked(path, wp_idx, sc["obstacles"], ped_tuples)
        if (stalled or blocked_ahead) and (elapsed - last_replan_t >= 2.0):
            last_replan_t = elapsed
            seed_step = None if rrt_seed is None else rrt_seed + (len(replan_latencies_ms) + 1) * 101
            new_raw, rep_ms = plan_with_budget(planner_name, planner, (x, y), sc["goal"], rrt_seed=seed_step, time_budget_s=replan_time_budget_s)
            replan_latencies_ms.append(rep_ms)

            # WATCH : End trial as replan_failed if replanning returns no valid path
            if not new_raw or len(new_raw) < 2:
                return _pack_result(False, "replan_failed", elapsed, path_arr, path, min_clear, errors, ang_accels, init_lat_ms, replan_latencies_ms, ctrl_times_ms, brier_scores, trace_obj)

            path = resampler(new_raw, 0.1)
            path_arr = np.asarray(path, dtype=float)
            wp_idx = 0

        errors.append(float(np.min(np.hypot(path_arr[:, 0] - x, path_arr[:, 1] - y))))

        # Step 7. Compute local velocity command and evaluate Brier score for MDWB
        t_ctrl0 = time.perf_counter()
        if ctrl_name == "MDWB":
            lidar_world_pts = simulate_lidar_world_points(pose, grid, gt_peds, num_beams=180, max_range=8.0, rng=obs_rng)
            tracked_peds = tracker.update(lidar_world_pts, dt=dt)
            obs = [{"id": tr["id"], "x": tr["x"], "y": tr["y"], "vx": tr["vx"], "vy": tr["vy"], "radius": 0.25} for tr in tracked_peds]
            cmd_v, cmd_w, info = controller.compute_velocity_commands(pose, vel, path, dt=dt, last_waypoint_idx=wp_idx, pedestrian_observations=obs)
            future_slice = [evaluate_pedestrians(elapsed + (k + 1) * 0.5, scripts=scripts) for k in range(5)]
            bs = compute_brier_score(controller, pose, future_slice, horizon_steps=5, step_dt=0.5)
            if bs is not None:
                brier_scores.append(bs)
        else:
            cmd_v, cmd_w, info = controller.compute_velocity_commands(pose, vel, path, dt=dt, last_waypoint_idx=wp_idx)
        ctrl_times_ms.append((time.perf_counter() - t_ctrl0) * 1000.0)

        # Step 8. Integrate unicycle dynamics and record angular acceleration
        wp_idx = info.get("waypoint_idx", wp_idx)
        ang_accels.append(abs(cmd_w - curr_w) / dt)
        new_th = th + cmd_w * dt
        new_x = x + cmd_v * math.cos(new_th) * dt
        new_y = y + cmd_v * math.sin(new_th) * dt
        pose = (new_x, new_y, new_th)
        vel = (cmd_v, cmd_w)

    # Step 9. Return timeout failure if horizon expires before reaching goal
    trace_obj = {"start": list(sc["start"]), "goal": list(sc["goal"]), "obstacles": sc["obstacles"], "global_path": path, "steps": trace_steps}
    return _pack_result(False, "timeout", max_time, path_arr, path, min_clear, errors, ang_accels, init_lat_ms, replan_latencies_ms, ctrl_times_ms, brier_scores, trace_obj)

# 06.2 WORKER ENTRYPOINT FOR TRIAL JOB - - -
def _run_trial_job(job):
    """
    WHY : Runs a single trial job tuple and formats its metric row and optional trace record

    HOW : Seeds observation RNG, invokes run_single_trial, and attaches scenario/trial/config metadata

    RETURNS : Tuple (row_dict, trace_dict_or_None)
    """
    mode, t_idx, p_name, c_name, sc, scripts, rrt_seed, obs_seed, grid, trial_kwargs = job
    obs_rng = random.Random(obs_seed)
    out = run_single_trial(p_name, c_name, grid, sc, scripts, rrt_seed=rrt_seed, obs_rng=obs_rng, trial_index=t_idx, trial_mode=mode, **trial_kwargs)
    res = out["metrics"]

    row = {"scenario": mode, "trial": t_idx, "planner": p_name, "controller": c_name, "config": f"{p_name}+{c_name}", "w_risk": float(trial_kwargs.get("w_risk", 0.0)), **res}
    trace = None
    if trial_kwargs.get("record_trace"):
        trace = {"scenario": mode, "trial": t_idx, "planner": p_name, "controller": c_name, "config": f"{p_name}+{c_name}", "success": res["success"], "failure_reason": res["failure_reason"], **out["trace"]}
    return row, trace

# 07. PLOTTING AND CSV EXPORT - - - -

# 07.1 DRAW STATIC OBSTACLES LAYER - - -
def _draw_static_layer(ax, obstacles, facecolor="dimgray", edgecolor="none"):
    """
    WHY : Renders box and circular obstacles onto a matplotlib Axes

    HOW : Iterates over obstacle dicts or (x, y, r) tuples and adds Rectangle or Circle patches

    RETURNS : None
    """
    for obs in obstacles or []:
        if isinstance(obs, dict):
            ox, oy = float(obs["x"]), float(obs["y"])
            if "w" in obs and "h" in obs:
                ax.add_patch(Rectangle((ox - obs["w"] / 2, oy - obs["h"] / 2), obs["w"], obs["h"], facecolor=facecolor, edgecolor=edgecolor, alpha=0.85))
            else:
                ax.add_patch(Circle((ox, oy), float(obs.get("radius", 0.25)), color=facecolor, alpha=0.8))
        else:
            ax.add_patch(Circle((float(obs[0]), float(obs[1])), float(obs[2]), color=facecolor, alpha=0.8))

# 07.2 CONFIGURE ARENA AXES LIMITS AND GRID - - -
def _setup_half_axes(ax):
    """
    WHY : Applies consistent arena bounds, equal aspect ratio, and light grid lines to an Axes

    HOW : Sets [-HALF, HALF] limits on x/y, equal aspect with 'box' adjustment, and alpha=0.3 grid

    RETURNS : None
    """
    ax.set_xlim(-HALF, HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)

# 07.3 COLLECT PEDESTRIAN TRAJECTORIES FROM STEPS - - -
def _collect_ped_tracks(steps, ped_tracks=None):
    """
    WHY : Groups recorded pedestrian positions across simulation steps by pedestrian ID

    HOW : Appends (x, y) coordinates into per-ID coordinate lists in a dictionary

    RETURNS : Dictionary mapping pedestrian ID to ([xs], [ys]) lists
    """
    tracks = {} if ped_tracks is None else ped_tracks
    for s in steps or []:
        for p in s.get("peds", []):
            px, py = tracks.setdefault(p["id"], ([], []))
            px.append(p["x"])
            py.append(p["y"])
    return tracks

# 07.4 DRAW PEDESTRIAN TRAJECTORIES - - -
def _draw_ped_tracks(ax, ped_tracks, compact=True, color=None, annotate=False):
    """
    WHY : Plots dashed pedestrian trails and optional start labels on an Axes

    HOW : Iterates over {id: (xs, ys)} entries, draws dashed lines, and annotates full plots when requested

    RETURNS : None
    """
    for name, (px, py) in ped_tracks.items():
        ax.plot(px, py, "--", color=color, lw=1.0 if compact else 1.6, alpha=0.75)
        if annotate and not compact and px:
            ax.annotate(name, (px[0], py[0]), fontsize=7, alpha=0.8)

# 07.5 DRAW SINGLE TRIAL TRACE ON AXES - - -
def _draw_trace_on_ax(ax, trace, compact=True):
    """
    WHY : Renders obstacles, start/goal markers, robot path, collision marker, and pedestrian trails for one trace

    HOW : Composes _draw_static_layer, scatter markers, robot trajectory line, _draw_ped_tracks, and _setup_half_axes

    RETURNS : None
    """
    # Step 1. Draw static racks/walls and start/goal markers
    _draw_static_layer(ax, trace.get("obstacles", []))

    sx, sy = trace["start"]
    gx, gy = trace["goal"]
    ax.scatter([sx], [sy], c="green", s=24 if compact else 80, zorder=5)
    ax.scatter([gx], [gy], c="gold", edgecolors="black", s=30 if compact else 100, zorder=5)

    # Step 2. Plot robot trajectory and mark collision point if trial failed by collision
    steps = trace.get("steps", [])
    cfg_color = CONFIG_COLORS.get(trace.get("config", ""), "tab:blue")
    if steps:
        rx = [s["x"] for s in steps]
        ry = [s["y"] for s in steps]
        ax.plot(rx, ry, c=cfg_color, lw=1.2 if compact else 2.0)
        if trace.get("failure_reason") == "collision":
            ax.scatter([rx[-1]], [ry[-1]], c="red", marker="x", s=40 if compact else 110, zorder=6)

    # Step 3. Plot pedestrian trails and format axes
    _draw_ped_tracks(ax, _collect_ped_tracks(steps), compact=compact, annotate=True)
    _setup_half_axes(ax)

    if compact:
        ok_tag = "OK" if trace.get("success") else "X"
        short_cfg = trace.get("config", "").replace("AStar", "A*").replace("+MDWB", "+M")
        ax.set_title(f"T{trace['trial']:02d} {short_cfg} [{ok_tag}]", fontsize=6.5)
        ax.tick_params(labelsize=5)
    else:
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"Scenario {trace['scenario'].upper()} | Trial {trace['trial']} | {trace['config']} (ok={trace['success']})")

# 07.6 PLOT SCENARIO TRACE GRID - - -
def plot_scenario_grid(mode, traces, out_file, cols=8):
    """
    WHY : Renders all trial traces for a scenario into a multi-panel grid PNG

    HOW : Filters traces matching mode, arranges into rows x cols subplots, and saves to out_file

    RETURNS : Saved output path, or None if no traces match mode
    """
    sc_traces = [t for t in traces if t.get("scenario") == mode]

    # WATCH : Return None when there are no traces for the specified scenario mode
    if not sc_traces:
        return None

    n = len(sc_traces)
    rows = max(1, int(math.ceil(n / float(cols))))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.2))
    axes_arr = np.atleast_2d(axes)

    for idx in range(rows * cols):
        r_i, c_i = divmod(idx, cols)
        ax = axes_arr[r_i, c_i]
        if idx < n:
            _draw_trace_on_ax(ax, sc_traces[idx], compact=True)
        else:
            ax.axis("off")

    fig.suptitle(f"Level 3 | Scenario {mode.upper()} ({n} runs) | A*+DWB (Blue), RRT+DWB (Orange), A*+MDWB (Green), RRT+MDWB (Purple)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file

# 07.7 WRITE DICT ROWS TO CSV - - -
def _write_csv(path, rows):
    """
    WHY : Exports a sequence of row dictionaries to a UTF-8 CSV file

    HOW : Uses csv.DictWriter with the first row's keys as columns

    RETURNS : None
    """
    # WATCH : Do nothing if rows is empty so no empty file is written
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

# 08. OPTIONAL ROS 2 VISUALIZATION PUBLISHER - - - -

# 08.1 CREATE LIVE VISUALIZATION PUBLISHER - - -
def create_level3_publisher():
    """
    WHY : Builds the optional ROS 2 publisher that streams Level 3 trials to navigation_visualizer.py

    HOW : Imports rclpy lazily, defines a Level3Publisher over /level3/visualization, and starts the rclpy context

    RETURNS : Started Level3Publisher instance
    """
    try:
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String

        class Level3Publisher:
            """
            WHY : Serializes each Level 3 trial as scenario, robot pose, and pedestrian JSON frames

            HOW : Publishes on /level3/visualization/{scenario,robot_pose,pedestrians} and spins once per frame

            RETURNS : None
            """

            def __init__(self):
                """
                WHY : Creates the visualization node and its three publishers

                HOW : Keeps the scenario on transient-local QoS so a late visualizer still receives the latest trial

                RETURNS : None
                """
                self.node = rclpy.create_node("level3_trial_visualization")
                scenario_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
                self.scenario_pub = self.node.create_publisher(String, "/level3/visualization/scenario", scenario_qos)
                self.pose_pub = self.node.create_publisher(PoseStamped, "/level3/visualization/robot_pose", 10)
                self.pedestrian_pub = self.node.create_publisher(String, "/level3/visualization/pedestrians", 10)

            def publish_scenario(self, mode, trial_index, planner_name, ctrl_name, sc, path):
                """
                WHY : Sends the trial arena, start/goal, and current global path to the visualizer

                HOW : Rounds coordinates to 4 decimals and fills only the A* or RRT path slot the trial is using

                RETURNS : None
                """
                points = [[round(float(x), 4), round(float(y), 4)] for x, y in (path or [])]
                start = [round(float(sc["start"][0]), 4), round(float(sc["start"][1]), 4)]
                goal = [round(float(sc["goal"][0]), 4), round(float(sc["goal"][1]), 4)]
                message = String()
                message.data = json.dumps({
                    "trial": trial_index, "clutter": f"{mode.upper()} | {planner_name}+{ctrl_name}", "arena_half": HALF,
                    "start": start, "goal": goal, "obstacles": sc["obstacles"],
                    # WATCH : The visualizer colors the blue A* slot and red RRT slot, so only the active planner fills one
                    "astar_path": points if planner_name == "AStar" else [], "rrt_path": [] if planner_name == "AStar" else points,
                }, separators=(",", ":"))
                self.scenario_pub.publish(message)
                rclpy.spin_once(self.node, timeout_sec=0.05)

            def publish_pose(self, x, y, yaw):
                """
                WHY : Streams the simulated robot pose so the visualizer can draw the live trail

                HOW : Fills a world-frame PoseStamped yaw quaternion and publishes it

                RETURNS : None
                """
                message = PoseStamped()
                message.header.frame_id = "world"
                message.header.stamp = self.node.get_clock().now().to_msg()
                message.pose.position.x, message.pose.position.y = float(x), float(y)
                message.pose.orientation.z = math.sin(yaw / 2)
                message.pose.orientation.w = math.cos(yaw / 2)
                self.pose_pub.publish(message)
                rclpy.spin_once(self.node, timeout_sec=0.0)

            def publish_pedestrians(self, pedestrians):
                """
                WHY : Sends the current scripted pedestrian positions so the visualizer draws the moving crowd

                HOW : Serializes id, position, and radius per pedestrian as a JSON frame

                RETURNS : None
                """
                message = String()
                message.data = json.dumps([
                    {"id": p["id"], "x": round(float(p["x"]), 4), "y": round(float(p["y"]), 4), "radius": round(float(p.get("radius", 0.25)), 4)}
                    for p in pedestrians or []
                ], separators=(",", ":"))
                self.pedestrian_pub.publish(message)
                rclpy.spin_once(self.node, timeout_sec=0.0)

            def shutdown(self):
                """
                WHY : Releases the visualization node once every trial has finished

                HOW : Destroys the node and shuts the rclpy context down while it is still running

                RETURNS : None
                """
                self.node.destroy_node()
                if rclpy.ok():
                    rclpy.shutdown()

        rclpy.init()
        return Level3Publisher()
    except ImportError as exc:
        raise SystemExit("ROS 2 Python packages are unavailable. Source install/setup.bash first.") from exc

# 09. CLI ENTRYPOINT - - - -

# 09.1 RUN WAREHOUSE BENCHMARK CLI - - -
def main():
    """
    WHY : Parses CLI arguments, executes warehouse Level 3 benchmark trials, and saves reports/plots

    HOW : Builds warehouse map and per-trial scenarios/scripts, runs jobs sequentially or via fork pool, deduplicates sweep rows, and writes CSV/JSON/PNG outputs

    RETURNS : None
    """
    # Step 1. Parse command-line arguments and prepare output paths
    parser = argparse.ArgumentParser(description="Level 3 2x2 A*/RRT x DWB/M-DWB benchmark runner.")
    parser.add_argument("--scenarios", nargs="+", choices=["a", "b", "c"], default=["a", "b", "c"])
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--max-time", type=float, default=120.0)
    parser.add_argument("--w-risk", type=float, default=25.0)
    parser.add_argument("--w-risk-sweep", nargs="+", type=float, default=None, help="Sweep w_risk for the MDWB configurations, e.g. 5 10 25 50")
    parser.add_argument("--replan-budget-s", type=float, default=2.0)
    parser.add_argument("--gz-world", default=None, help="Set e.g. level3_world to push poses to Gazebo")
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--no-traces", action="store_true", help="Skip saving per-step traces and grid plots")
    parser.add_argument("--grid-cols", type=int, default=8, help="Columns per scenario grid PNG")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes (independent trials)")
    parser.add_argument("--ros2", action="store_true", help="Publish live scenario, pose, and pedestrian updates to level3_visualizer.launch.py.")
    args = parser.parse_args()

    # WATCH : Live publishing needs the trials inside this process, so ROS 2 mode falls back to sequential workers
    if args.ros2 and args.workers > 1:
        print("[INFO] --ros2 publishes from this process; running with --workers 1.")
        args.workers = 1

    record_traces = not args.no_traces
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pgm_path = out_dir / "_level3_2x2_map.pgm"

    # Build the shared warehouse occupancy grid and export its PGM map once
    grid = build_warehouse_grid()
    generate_level2_map_pgm(pgm_path, warehouse_obstacles(), resolution=RES)

    visualizer = create_level3_publisher() if args.ros2 else None
    if visualizer:
        print("[INFO] Live Level 3 updates are publishing. Start the Python map with "
              "ros2 launch vehicle_description level3_visualizer.launch.py")

    trial_kwargs = {"max_time": args.max_time, "w_risk": args.w_risk, "replan_time_budget_s": args.replan_budget_s, "gz_world": args.gz_world, "record_trace": record_traces, "visualizer": visualizer}

    # Step 2. Sample warehouse scenarios/scripts and queue trial jobs across configs
    jobs = []
    for mode in args.scenarios:
        for t_idx in range(1, args.trials + 1):
            trial_rng = random.Random(args.seed * 7919 + t_idx * 104729 + ord(mode))
            sc = sample_warehouse_scenario(trial_rng, grid, mode)
            scripts = make_warehouse_scripts(mode, trial_rng)
            rrt_seed = args.seed + t_idx * 7919

            for p_name, c_name in CONFIGS:
                obs_seed = args.seed + t_idx * 31 + zlib.crc32(f"{mode}|{p_name}|{c_name}".encode("utf-8")) % 10000
                jobs.append((mode, t_idx, p_name, c_name, sc, scripts, rrt_seed, obs_seed, grid, trial_kwargs))

            if args.w_risk_sweep:
                for w_val in args.w_risk_sweep:
                    sweep_kwargs = dict(trial_kwargs)
                    sweep_kwargs["w_risk"] = float(w_val)
                    for p_name, c_name in CONFIGS:
                        # WATCH : Only run w_risk sweep jobs for MDWB controller configurations
                        if c_name != "MDWB":
                            continue
                        obs_seed = args.seed + t_idx * 31 + zlib.crc32(f"{mode}|{p_name}|{c_name}|{w_val}".encode("utf-8")) % 10000
                        jobs.append((mode, t_idx, p_name, c_name, sc, scripts, rrt_seed, obs_seed, grid, sweep_kwargs))

    # Step 3. Execute trial jobs sequentially or in a fork worker pool
    if args.workers > 1:
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            results = list(pool.imap(_run_trial_job, jobs, chunksize=1))
    else:
        results = [_run_trial_job(job) for job in jobs]

    all_rows = [row for row, _ in results]
    all_traces = [trace for _, trace in results if trace]

    # Step 4. Deduplicate sweep rows if w_risk_sweep is enabled
    if args.w_risk_sweep:
        seen_keys = set()
        deduped_rows = []
        for row in all_rows:
            row_key = (row["scenario"], row["trial"], row["config"], round(float(row.get("w_risk", 0.0)), 6))
            # WATCH : Skip duplicate sweep rows sharing scenario, trial, config, and rounded w_risk
            if row_key in seen_keys:
                continue
            seen_keys.add(row_key)
            deduped_rows.append(row)
        all_rows = deduped_rows

    # Step 5. Save per-scenario CSVs, scenario trace grid PNGs, and success rate logs
    grid_files = []
    for mode in args.scenarios:
        mode_rows = [r for r in all_rows if r["scenario"] == mode]

        sc_csv_path = out_dir / f"level3_scenario_{mode}.csv"
        _write_csv(sc_csv_path, mode_rows)

        if record_traces:
            sc_grid_path = plot_scenario_grid(mode, all_traces, out_dir / f"level3_grid_{mode}.png", cols=args.grid_cols)
            if sc_grid_path:
                grid_files.append(Path(sc_grid_path))

        for p_name, c_name in CONFIGS:
            sub = [r for r in mode_rows if r["planner"] == p_name and r["controller"] == c_name]
            rate = 100.0 * sum(r["success"] for r in sub) / max(len(sub), 1)
            print(f"[SCENARIO {mode.upper()}] {p_name}+{c_name}: success={rate:.1f}% ({len(sub)} trials)")

    # Step 6. Write combined results, traces, statistical summary, and w_risk sweep outputs
    csv_path = out_dir / "level3_2x2_results.csv"
    _write_csv(csv_path, all_rows)

    json_path = out_dir / "level3_2x2_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"metadata": vars(args), "rows": all_rows}, f, indent=2)

    if record_traces:
        traces_path = out_dir / "level3_2x2_traces.json"
        with open(traces_path, "w", encoding="utf-8") as f:
            json.dump(all_traces, f, indent=2)

    print(f"[SAVED] Combined CSV: {csv_path} and per-scenario CSVs in {out_dir}")
    for gf in grid_files:
        print(f"[SAVED] Grid plot: {gf.resolve()}")

    report_level3_stats(all_rows, out_dir)

    if args.w_risk_sweep:
        sweep = summarize_w_risk_sweep([r for r in all_rows if r["controller"] == "MDWB"], args.w_risk_sweep)
        _write_csv(out_dir / "level3_w_risk_sweep.csv", sweep["rows"])
        plot_w_risk_sweep(sweep, out_dir / "level3_w_risk_sweep.png")
        for rec in sweep["rows"]:
            print(f"[SWEEP w_risk={rec['w_risk']}] success={rec['success_rate']:.1f}% collisions={rec['collisions']} timeouts={rec['timeouts']} median_clearance={rec['median_min_clearance_m']:.2f} m")
        print(f"[SWEEP] best w_risk={sweep['best_w_risk']}")

    if visualizer:
        visualizer.shutdown()

# 09.2 SCRIPT EXECUTION GUARD - - -
if __name__ == "__main__":
    main()
