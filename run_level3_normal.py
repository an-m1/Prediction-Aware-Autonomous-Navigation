"""
RUN_LEVEL3_NORMAL ::: LEVEL 3 2X2 BENCHMARK RUNNER AND ANALYSIS

=================================

# WHY :
# Executes paired Level 3 navigation trials across planner/controller combinations, logs metrics/traces, and computes statistics.

# HOW :
# 1. Generates scenario scripts, maps, and paired trial jobs
# 2. Runs single-robot simulations with optional replanning, Gazebo sync, live ROS 2 publishing, and Brier scoring
# 3. Exports CSV/JSON results, trace grid plots, and optional w_risk sweep summaries
# 4. Computes Wilcoxon, McNemar, bootstrap CIs, and Holm-adjusted p-values

# OUTPUT :
# Trial CSV/JSON files, trace JSON, scenario grid PNGs, w_risk sweep outputs, and stats JSON
"""

# 01. LIBRARY IMPORTS - - - -

# WHY : Standard library tools, plotting, array math, and project navigation/benchmark modules

import argparse  # CLI argument parsing
import csv  # CSV result export
import json  # JSON report and trace serialization
import math  # Geometry and grid math
import multiprocessing  # Parallel trial execution
import random  # Reproducible scenario, script, and observation RNGs
import time  # High-resolution latency and compute timing
import zlib  # Deterministic per-config seed offsets
from pathlib import Path  # Cross-platform output path handling

import matplotlib.pyplot as plt  # Scenario trace grid and sweep plotting
from matplotlib.patches import Circle, Rectangle  # Obstacle patches in trace plots
import numpy as np  # Numerical arrays and statistical calculations

from astar import AStarPlanner  # Grid A* global planner
from dwb import DWBLocalPlanner  # Reactive DWB local controller
from rrt import RRTPlanner  # Sampling-based RRT global planner
from mdwb import MDWBLocalPlanner  # Markov prediction-aware DWB local controller
from lidar_tracker import LidarPedestrianTracker, noisy_observations_from_gt  # Perception and noisy GT observations
from grid_utils import inflate_disc  # Morphological obstacle inflation helper
from pedestrian_motion import evaluate_pedestrians, move_pedestrians  # Scripted pedestrian motion and Gazebo pose updates
from run_level2 import (CRUISE, HALF, ORIGIN, PLAN_RADIUS, RADIUS, RES, clearance, generate_level2_map_pgm, load_grid, scenario as sample_level2_scenario)  # Shared arena constants and Level 2 map/scenario helpers

# 02. SHARED CONSTANTS AND CACHES - - - -

# WHY : Defines the 2x2 planner-controller configurations, plot colors, and cached static masks
# HOW : Pairs AStar/RRT with DWB/MDWB and caches the dilated static mask by grid bytes

CONFIGS = [("AStar", "DWB"), ("RRT", "DWB"), ("AStar", "MDWB"), ("RRT", "MDWB")]

CONFIG_COLORS = {"AStar+DWB": "tab:blue", "RRT+DWB": "tab:orange", "AStar+MDWB": "tab:green", "RRT+MDWB": "tab:purple"}

_INFLATED_STATIC_CACHE = {}

# 03. SCENARIO SCRIPTS AND MAP HELPERS - - - -

# 03.1 BUILD PEDESTRIAN SCRIPTS FOR SCENARIO MODE - - -
def make_scenario_scripts(mode, start_xy, goal_xy, rng):
    """
    WHY : Builds scripted pedestrian waypoint trajectories relative to the start-goal corridor

    HOW : Computes corridor midpoint, unit along/normal vectors, jittered speeds/pauses, and scenario 'a', 'b', or 'c' scripts plus extra corridor walkers

    RETURNS : List of pedestrian script dictionaries
    """
    # Step 1. Compute start-goal midpoint along with unit corridor and perpendicular normal vectors
    sx, sy = start_xy
    gx, gy = goal_xy
    mx, my = 0.5 * (sx + gx), 0.5 * (sy + gy)
    dx, dy = gx - sx, gy - sy
    length = max(math.hypot(dx, dy), 1e-6)
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux

    spd_jitter = rng.uniform(0.55, 0.80)
    pause_jitter = rng.uniform(2.0, 3.5)

    # Step 2. Build primary pedestrian scripts for scenario 'a', 'b', or 'c'
    if mode == "a":
        base_scripts = [{"id": "pedestrian_1", "waypoints": [(mx - 3.2 * nx, my - 3.2 * ny), (mx + 3.2 * nx, my + 3.2 * ny)], "speed": spd_jitter, "stop_at_idx": None, "stop_duration": 0.0, "radius": 0.25}]
    elif mode == "b":
        base_scripts = [{"id": "pedestrian_1", "waypoints": [(mx - 3.2 * nx, my - 3.2 * ny), (mx, my), (mx + 3.2 * nx, my + 3.2 * ny)], "speed": spd_jitter, "stop_at_idx": 1, "stop_duration": pause_jitter, "radius": 0.25}]
    else:
        base_scripts = [{"id": "pedestrian_1", "waypoints": [(mx - 3.2 * nx - 0.8 * ux, my - 3.2 * ny - 0.8 * uy), (mx, my - 0.8 * uy), (mx + 3.2 * nx - 0.8 * ux, my + 3.2 * ny - 0.8 * uy)], "speed": rng.uniform(0.60, 0.85), "stop_at_idx": 1, "stop_duration": rng.uniform(1.0, 2.0), "radius": 0.25}, {"id": "pedestrian_2", "waypoints": [(mx + 3.2 * nx + 0.9 * ux, my + 3.2 * ny + 0.9 * uy), (mx - 3.2 * nx + 0.9 * ux, my - 3.2 * ny + 0.9 * uy)], "speed": rng.uniform(0.50, 0.75), "stop_at_idx": None, "stop_duration": 0.0, "radius": 0.25}]

    # Step 3. Append two offset background corridor walkers for consistent pedestrian load
    extra_peds = [{"id": "ped_amr_1", "waypoints": [(mx - 3.2 * nx - 1.6 * ux, my - 3.2 * ny - 1.6 * uy), (mx + 3.2 * nx - 1.6 * ux, my + 3.2 * ny - 1.6 * uy)], "speed": rng.uniform(0.50, 0.75), "stop_at_idx": None, "stop_duration": 0.0, "radius": 0.25}, {"id": "ped_amr_2", "waypoints": [(mx + 3.2 * nx + 1.6 * ux, my + 3.2 * ny + 1.6 * uy), (mx - 3.2 * nx + 1.6 * ux, my - 3.2 * ny + 1.6 * uy)], "speed": rng.uniform(0.50, 0.75), "stop_at_idx": None, "stop_duration": 0.0, "radius": 0.25}]

    return base_scripts + extra_peds

# 03.2 COMPUTE OR FETCH DILATED STATIC MASK - - -
def _inflated_static_mask(grid):
    """
    WHY : Dilates static obstacle cells by 2 pixels so range noise near walls/obstacles stays filtered as static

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

# 04. PLANNING AND EVALUATION HELPERS - - - -

# 04.1 PLAN PATH WITHIN WALL-CLOCK BUDGET - - -
def plan_with_budget(planner_name, planner, start_xy, goal_xy, rrt_seed=None, time_budget_s=2.0):
    """
    WHY : Runs global path planning while enforcing a wall-clock runtime limit

    HOW : Measures perf_counter duration around RRT or AStar planning and discards paths exceeding time_budget_s

    RETURNS : Tuple (path_or_None, elapsed_ms)
    """
    t0 = time.perf_counter()
    path = planner.plan(start_xy, goal_xy, seed=rrt_seed) if planner_name == "RRT" else planner.plan(start_xy, goal_xy)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # WATCH : Reject paths whose planning runtime exceeds time_budget_s
    if elapsed_ms > time_budget_s * 1000.0:
        return None, elapsed_ms
    return path, elapsed_ms

# 04.2 CHECK UPCOMING PATH CLEARANCE - - -
def path_is_blocked(path, wp_idx, obstacles, margin=RADIUS + 0.25):
    """
    WHY : Checks whether upcoming waypoints along the current global path lack obstacle clearance

    HOW : Inspects up to 12 waypoints starting at wp_idx and flags any point with clearance <= margin

    RETURNS : True if path is missing, exhausted, or too close to an obstacle; False otherwise
    """
    # WATCH : Treat empty or finished paths as blocked
    if not path or wp_idx >= len(path):
        return True
    for px, py in path[wp_idx : min(len(path), wp_idx + 12)]:
        if clearance(px, py, obstacles) <= margin:
            return True
    return False

# 04.3 COMPUTE MULTI-STEP BRIER SCORE - - -
def compute_brier_score(controller, robot_pose, future_peds, horizon_steps=5, step_dt=0.5):
    """
    WHY : Measures occupancy prediction accuracy by comparing predicted heatmaps against future ground-truth masks

    HOW : Samples each horizon heatmap on the local 8m grid and computes mean squared error against binary pedestrian masks

    RETURNS : Mean Brier score float, or None when heatmaps or future pedestrians are unavailable
    """
    predictor = getattr(controller, "predictor", controller)
    heatmaps = getattr(controller, "_latest_heatmaps", None)
    if heatmaps is None:
        heatmaps = getattr(predictor, "_latest_heatmaps", None)

    # WATCH : Return None if no occupancy heatmaps or future pedestrian slices exist
    if not heatmaps or not future_peds:
        return None

    rx, ry = float(robot_pose[0]), float(robot_pose[1])
    half_w = predictor.half_window
    g_res = predictor.grid_res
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

        # Build binary ground-truth pedestrian occupancy grid over the local window
        gt_occ = np.zeros((n_cells, n_cells), dtype=float)
        for ped in peds_at_k:
            r_ped = float(ped.get("radius", 0.25))
            inside = ((cx - ped["x"]) ** 2 + (cy - ped["y"]) ** 2) <= (r_ped + 0.15) ** 2
            gt_occ = np.maximum(gt_occ, inside.astype(float))

        scores.append(float(np.mean((occ_grid - gt_occ) ** 2)))

    return float(np.mean(scores)) if scores else None

# 04.4 RESAMPLE PATH WAYPOINTS - - -
def _resample_path(path, step=0.1):
    """
    WHY : Densifies polyline waypoints into roughly uniform spacing for local tracking

    HOW : Subdivides each segment by ceil(seg_len / step) and appends interpolated points

    RETURNS : List of resampled (x, y) waypoint tuples
    """
    # WATCH : Return shallow copy or empty list when fewer than two points exist
    if not path or len(path) < 2:
        return list(path) if path else []

    step = max(float(step), 1e-3)
    resampled = [(float(path[0][0]), float(path[0][1]))]

    for i in range(len(path) - 1):
        x0, y0 = float(path[i][0]), float(path[i][1])
        x1, y1 = float(path[i + 1][0]), float(path[i + 1][1])
        seg_len = math.hypot(x1 - x0, y1 - y0)

        # WATCH : Skip zero-length duplicate consecutive waypoints
        if seg_len <= 1e-9:
            continue

        n_segs = max(1, int(math.ceil(seg_len / step)))
        for k in range(1, n_segs + 1):
            t = k / n_segs
            resampled.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))

    return resampled

# 04.5 COMPUTE PATH JAGGEDNESS - - -
def _jaggedness(path):
    """
    WHY : Quantifies geometric turniness along a waypoint path

    HOW : Sums absolute wrapped heading changes across consecutive path segments

    RETURNS : Total cumulative heading change in radians
    """
    # WATCH : Return zero jaggedness for paths with fewer than three waypoints
    if not path or len(path) < 3:
        return 0.0
    total = 0.0
    for i in range(len(path) - 2):
        th1 = math.atan2(path[i + 1][1] - path[i][1], path[i + 1][0] - path[i][0])
        th2 = math.atan2(path[i + 2][1] - path[i + 1][1], path[i + 2][0] - path[i + 1][0])
        total += abs(math.atan2(math.sin(th2 - th1), math.cos(th2 - th1)))
    return total

# 04.6 PACKAGE TRIAL METRICS AND TRACE - - -
def _pack_result(success, failure_reason, elapsed, path_arr, path, min_clear, errors, ang_accels, init_lat_ms, replan_latencies_ms, ctrl_times_ms, brier_scores, trace):
    """
    WHY : Aggregates raw trial logs into standardized summary metrics and trace data

    HOW : Computes path length, RMS tracking error, angular acceleration mean, latency/Brier averages, and clamped clearance

    RETURNS : Dictionary with "metrics" and "trace" keys
    """
    return {"metrics": {"success": success, "failure_reason": failure_reason, "completion_time_s": elapsed, "path_length_m": float(np.linalg.norm(np.diff(path_arr, axis=0), axis=1).sum()) if len(path_arr) >= 2 else 0.0, "min_clearance_m": max(0.0, min_clear), "tracking_error_rms_m": float(np.sqrt(np.mean(np.square(errors)))) if errors else 0.0, "path_jaggedness_rad": _jaggedness(path), "control_smoothness": float(np.mean(ang_accels)) if ang_accels else 0.0, "initial_plan_latency_ms": init_lat_ms, "replan_count": len(replan_latencies_ms), "mean_replan_latency_ms": float(np.mean(replan_latencies_ms)) if replan_latencies_ms else 0.0, "mean_controller_ms": float(np.mean(ctrl_times_ms)) if ctrl_times_ms else 0.0, "mean_brier_score": float(np.mean(brier_scores)) if brier_scores else 0.0}, "trace": trace}

# 05. SINGLE-TRIAL SIMULATION RUNNER - - - -

# 05.1 EXECUTE ONE BENCHMARK TRIAL - - -
def run_single_trial(planner_name, ctrl_name, grid, sc, scripts, rrt_seed, obs_rng, max_time=120.0, dt=0.1, w_risk=25.0, replan_time_budget_s=2.0, gz_world=None, record_trace=False, visualizer=None, trial_index=None, trial_mode=None):
    """
    WHY : Simulates a single navigation trial from start to goal or failure under a planner/controller pair

    HOW : Plans initial path, publishes the live trial frame, steps unicycle dynamics with periodic stall/blockage replanning and local control, and logs metrics

    RETURNS : Packaged dictionary containing trial "metrics" and optional trajectory "trace"
    """
    # Step 1. Instantiate global planner, local controller, and LiDAR tracker
    planner = RRTPlanner(grid, RES, ORIGIN, ORIGIN, robot_radius=PLAN_RADIUS) if planner_name == "RRT" else AStarPlanner(grid, RES, ORIGIN, ORIGIN, robot_radius=PLAN_RADIUS)

    if ctrl_name == "MDWB":
        controller = MDWBLocalPlanner(grid, RES, ORIGIN, ORIGIN, robot_radius=0.20, max_vel_x=max(0.5, CRUISE), goal_tolerance=0.25, cruise_speed_mps=CRUISE, w_risk=w_risk)
    else:
        controller = DWBLocalPlanner(grid, RES, ORIGIN, ORIGIN, robot_radius=0.20, max_vel_x=max(0.5, CRUISE), goal_tolerance=0.25, cruise_speed_mps=CRUISE, w_risk=0.0)

    tracker = LidarPedestrianTracker(grid, RES, ORIGIN, ORIGIN, static_inflated=_inflated_static_mask(grid))

    # Step 2. Compute initial global path within budget
    raw_path, init_lat_ms = plan_with_budget(planner_name, planner, sc["start"], sc["goal"], rrt_seed=rrt_seed, time_budget_s=replan_time_budget_s)
    replan_latencies_ms = []
    empty_trace = {"start": list(sc["start"]), "goal": list(sc["goal"]), "obstacles": sc["obstacles"], "global_path": raw_path or [], "steps": []}

    # WATCH : Return planning_failed immediately if initial planning fails or exceeds budget
    if not raw_path or len(raw_path) < 2:
        return _pack_result(False, "planning_failed", max_time, np.zeros((0, 2)), [], 0.0, [], [], init_lat_ms, [], [], [], empty_trace)

    # Step 3. Resample path and initialize robot pose, velocity, and metric accumulators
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

    # Step 5. Step simulation loop up to max_time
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

        # Compute minimum clearance across static obstacles and pedestrians
        clear = clearance(x, y, sc["obstacles"])
        for ped in gt_peds:
            d_ped = math.hypot(x - ped["x"], y - ped["y"]) - RADIUS - float(ped.get("radius", 0.25))
            clear = min(clear, d_ped)
        min_clear = min(min_clear, clear)

        if record_trace:
            trace_steps.append({"t": elapsed, "x": x, "y": y, "th": th, "peds": [{"id": p["id"], "x": p["x"], "y": p["y"]} for p in gt_peds]})

        trace_obj = {"start": list(sc["start"]), "goal": list(sc["goal"]), "obstacles": sc["obstacles"], "global_path": path, "steps": trace_steps}

        # WATCH : Terminate immediately on physical collision (clear <= 0.0)
        if clear <= 0.0:
            return _pack_result(False, "collision", elapsed, path_arr, path, min_clear, errors, ang_accels, init_lat_ms, replan_latencies_ms, ctrl_times_ms, brier_scores, trace_obj)

        # WATCH : Terminate with success once within controller goal_tolerance
        if math.dist((x, y), sc["goal"]) <= controller.goal_tolerance:
            return _pack_result(True, "", elapsed, path_arr, path, min_clear, errors, ang_accels, init_lat_ms, replan_latencies_ms, ctrl_times_ms, brier_scores, trace_obj)

        # Step 6. Trigger throttled global replanning if stalled over 5s or blocked ahead
        progress_history.append((elapsed, x, y))
        while stall_ref_idx < len(progress_history) and elapsed - progress_history[stall_ref_idx][0] >= 5.0:
            stall_ref_idx += 1
        stalled = False
        if stall_ref_idx > 0:
            ref_t, ref_x, ref_y = progress_history[stall_ref_idx - 1]
            if math.hypot(x - ref_x, y - ref_y) < 0.10:
                stalled = True

        blocked_ahead = path_is_blocked(path, wp_idx, sc["obstacles"])
        if (stalled or blocked_ahead) and (elapsed - last_replan_t >= 2.0):
            last_replan_t = elapsed
            seed_step = None if rrt_seed is None else rrt_seed + (len(replan_latencies_ms) + 1) * 101
            new_raw, rep_ms = plan_with_budget(planner_name, planner, (x, y), sc["goal"], rrt_seed=seed_step, time_budget_s=replan_time_budget_s)
            replan_latencies_ms.append(rep_ms)

            # WATCH : Abort trial as replan_failed if replanning returns no valid path
            if not new_raw or len(new_raw) < 2:
                return _pack_result(False, "replan_failed", elapsed, path_arr, path, min_clear, errors, ang_accels, init_lat_ms, replan_latencies_ms, ctrl_times_ms, brier_scores, trace_obj)

            path = resampler(new_raw, 0.1)
            path_arr = np.asarray(path, dtype=float)
            wp_idx = 0

        errors.append(float(np.min(np.hypot(path_arr[:, 0] - x, path_arr[:, 1] - y))))

        # Step 7. Compute local control command (and Brier score for MDWB)
        t_ctrl0 = time.perf_counter()
        if ctrl_name == "MDWB":
            obs = noisy_observations_from_gt(gt_peds, obs_rng)
            cmd_v, cmd_w, info = controller.compute_velocity_commands(pose, vel, path, dt=dt, last_waypoint_idx=wp_idx, pedestrian_observations=obs)
            future_slice = [evaluate_pedestrians(elapsed + (k + 1) * 0.5, scripts=scripts) for k in range(5)]
            bs = compute_brier_score(controller, pose, future_slice, horizon_steps=5, step_dt=0.5)
            if bs is not None:
                brier_scores.append(bs)
        else:
            cmd_v, cmd_w, info = controller.compute_velocity_commands(pose, vel, path, dt=dt, last_waypoint_idx=wp_idx)
        ctrl_times_ms.append((time.perf_counter() - t_ctrl0) * 1000.0)

        # Step 8. Integrate unicycle pose and record angular acceleration
        wp_idx = info.get("waypoint_idx", wp_idx)
        ang_accels.append(abs(cmd_w - curr_w) / dt)
        new_th = th + cmd_w * dt
        new_x = x + cmd_v * math.cos(new_th) * dt
        new_y = y + cmd_v * math.sin(new_th) * dt
        pose = (new_x, new_y, new_th)
        vel = (cmd_v, cmd_w)

    # Step 9. Return timeout failure if max_time elapsed before reaching goal
    trace_obj = {"start": list(sc["start"]), "goal": list(sc["goal"]), "obstacles": sc["obstacles"], "global_path": path, "steps": trace_steps}
    return _pack_result(False, "timeout", max_time, path_arr, path, min_clear, errors, ang_accels, init_lat_ms, replan_latencies_ms, ctrl_times_ms, brier_scores, trace_obj)

# 05.2 WORKER ENTRYPOINT FOR TRIAL JOB - - -
def _run_trial_job(job):
    """
    WHY : Executes a single trial job tuple for sequential or multiprocessing execution

    HOW : Unpacks job arguments, seeds observation RNG, runs run_single_trial, and formats row + trace dicts

    RETURNS : Tuple (result_row_dict, trace_dict_or_None)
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

# 06. VISUALIZATION AND FILE EXPORT - - - -

# 06.1 DRAW SINGLE TRAJECTORY TRACE ON AXES - - -
def _draw_trace_on_ax(ax, trace, compact=True):
    """
    WHY : Renders obstacles, start/goal markers, robot path, and pedestrian trajectories onto an Axes

    HOW : Draws static obstacle patches, start/goal scatter points, robot/pedestrian paths, and collision markers

    RETURNS : None
    """
    # Step 1. Draw static obstacles as rectangles or circles
    for obs in trace.get("obstacles", []):
        if isinstance(obs, dict):
            ox, oy = float(obs["x"]), float(obs["y"])
            if "w" in obs and "h" in obs:
                ax.add_patch(Rectangle((ox - obs["w"] / 2, oy - obs["h"] / 2), obs["w"], obs["h"], facecolor="dimgray", edgecolor="none", alpha=0.85))
            else:
                ax.add_patch(Circle((ox, oy), float(obs.get("radius", 0.25)), color="dimgray", alpha=0.8))
        else:
            ax.add_patch(Circle((float(obs[0]), float(obs[1])), float(obs[2]), color="dimgray", alpha=0.8))

    # Step 2. Plot start and goal markers
    sx, sy = trace["start"]
    gx, gy = trace["goal"]
    ax.scatter([sx], [sy], c="green", s=24 if compact else 80, zorder=5)
    ax.scatter([gx], [gy], c="gold", edgecolors="black", s=30 if compact else 100, zorder=5)

    # Step 3. Plot robot trajectory and mark collision point if applicable
    steps = trace.get("steps", [])
    cfg_color = CONFIG_COLORS.get(trace.get("config", ""), "tab:blue")
    if steps:
        rx = [s["x"] for s in steps]
        ry = [s["y"] for s in steps]
        ax.plot(rx, ry, c=cfg_color, lw=1.2 if compact else 2.0)
        if trace.get("failure_reason") == "collision":
            ax.scatter([rx[-1]], [ry[-1]], c="red", marker="x", s=40 if compact else 110, zorder=6)

    # Step 4. Group and plot dashed pedestrian trajectories
    ped_tracks = {}
    for s in steps:
        for p in s.get("peds", []):
            ped_tracks.setdefault(p["id"], ([], []))
            ped_tracks[p["id"]][0].append(p["x"])
            ped_tracks[p["id"]][1].append(p["y"])
    for _, (px, py) in ped_tracks.items():
        ax.plot(px, py, "--", lw=1.0 if compact else 1.6, alpha=0.75)

    # Step 5. Apply limits, aspect ratio, grid, and compact/full labels
    ax.set_xlim(-HALF, HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)

    if compact:
        ok_tag = "OK" if trace.get("success") else "X"
        short_cfg = trace.get("config", "").replace("AStar", "A*").replace("+MDWB", "+M")
        ax.set_title(f"T{trace['trial']:02d} {short_cfg} [{ok_tag}]", fontsize=6.5)
        ax.tick_params(labelsize=5)
    else:
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"Scenario {trace['scenario'].upper()} | Trial {trace['trial']} | {trace['config']} (ok={trace['success']})")

# 06.2 GENERATE SCENARIO GRID PLOT - - -
def plot_scenario_grid(mode, traces, out_file, cols=8):
    """
    WHY : Arranges all recorded trial traces for one scenario into a multi-panel grid PNG

    HOW : Filters traces by scenario mode, builds a rows x cols subplot grid, and renders each trace

    RETURNS : Saved output file path, or None if no traces match mode
    """
    sc_traces = [t for t in traces if t.get("scenario") == mode]

    # WATCH : Return None when no traces exist for the requested scenario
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

# 06.3 WRITE ROWS TO CSV FILE - - -
def _write_csv(path, rows):
    """
    WHY : Exports a list of flat dictionaries to a UTF-8 CSV file

    HOW : Uses csv.DictWriter with keys from the first row as column headers

    RETURNS : None
    """
    # WATCH : Skip writing if rows is empty to avoid creating headerless files
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

# 07. STATISTICAL TESTS AND SUMMARIES - - - -

# 07.1 WILCOXON SIGNED-RANK TEST - - -
def _wilcoxon_two_sided(x, y):
    """
    WHY : Compares paired continuous measurements between two configurations using a two-sided Wilcoxon signed-rank test

    HOW : Filters finite pairs and non-zero differences, calling SciPy wilcoxon when installed or a NumPy/math fallback otherwise

    RETURNS : Two-sided p-value float, or None if fewer than 5 non-zero pairs exist
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[mask], y_arr[mask]
    diffs = x_arr - y_arr
    nonzero = diffs != 0.0

    # WATCH : Require at least 5 non-zero paired differences for valid rank testing
    if np.count_nonzero(nonzero) < 5:
        return None

    try:
        from scipy.stats import wilcoxon
        _, p_val = wilcoxon(x_arr[nonzero], y_arr[nonzero], alternative="two-sided")
        return float(p_val)
    except ImportError:
        d = diffs[nonzero]
        n = len(d)
        abs_d = np.abs(d)
        order = np.argsort(abs_d)
        ranks = np.empty(n, dtype=float)

        i = 0
        while i < n:
            j = i
            while j + 1 < n and abs_d[order[j + 1]] == abs_d[order[i]]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_rank
            i = j + 1

        w_stat = float(min(np.sum(ranks[d > 0]), np.sum(ranks[d < 0])))
        mu = n * (n + 1) / 4.0
        sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)

        # WATCH : Guard against zero standard deviation in normal approximation
        if sigma < 1e-12:
            return 1.0
        z = (w_stat - mu) / sigma
        return float(min(1.0, max(0.0, math.erfc(abs(z) / math.sqrt(2.0)))))

# 07.2 MCNEMAR PAIRED BINARY TEST - - -
def _mcnemar_p(succ_a, succ_b):
    """
    WHY : Tests paired binary success/failure differences between two configurations

    HOW : Counts discordant pairs (b, c) and runs SciPy exact binomtest or a continuity-corrected chi-square fallback

    RETURNS : Two-sided p-value float
    """
    b = sum(1 for a, b_val in zip(succ_a, succ_b) if bool(a) and not bool(b_val))
    c = sum(1 for a, b_val in zip(succ_a, succ_b) if not bool(a) and bool(b_val))
    n_disc = b + c

    # WATCH : Return p = 1.0 when there are no discordant paired outcomes
    if n_disc == 0:
        return 1.0

    try:
        from scipy.stats import binomtest
        return float(binomtest(min(b, c), n=n_disc, p=0.5).pvalue)
    except ImportError:
        chi2 = ((abs(b - c) - 1.0) ** 2) / float(n_disc)
        return float(min(1.0, max(0.0, math.erfc(math.sqrt(chi2) / math.sqrt(2.0)))))

# 07.3 BOOTSTRAP 95% CONFIDENCE INTERVAL - - -
def _bootstrap_ci_95(diffs, n_boot=2000, seed=12345):
    """
    WHY : Estimates a 95% bootstrap confidence interval for the mean of paired differences

    HOW : Resamples finite difference values with replacement n_boot times and takes 2.5th and 97.5th percentiles

    RETURNS : Two-element list [lower_95, upper_95]
    """
    arr = np.asarray(diffs, dtype=float)
    arr = arr[np.isfinite(arr)]

    # WATCH : Return [0.0, 0.0] if fewer than two finite differences exist
    if arr.size < 2:
        return [0.0, 0.0]

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]

# 07.4 HOLM STEP-DOWN P-VALUE ADJUSTMENT - - -
def _holm_adjust(p_values):
    """
    WHY : Controls family-wise error across multiple hypothesis tests using the Holm step-down procedure

    HOW : Ranks finite p-values ascending, scales by (m - rank), enforces monotonicity, and restores original order

    RETURNS : List of adjusted p-values (or None where input was None or non-finite)
    """
    m = len(p_values)
    adjusted = [None] * m
    indexed = [(idx, p) for idx, p in enumerate(p_values) if p is not None and math.isfinite(p)]
    indexed.sort(key=lambda item: item[1])
    running_max = 0.0

    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = m - rank
        running_max = max(running_max, min(1.0, p_val * factor))
        adjusted[orig_idx] = float(running_max)
    return adjusted

# 07.5 SUMMARIZE 2X2 BENCHMARK STATISTICS - - -
def summarize_2x2_stats(rows, alpha=0.05):
    """
    WHY : Summarizes per-configuration distributions and Holm-corrected pairwise comparisons across scenarios

    HOW : Computes medians/IQRs, McNemar tests on success, and Wilcoxon tests + bootstrap CIs on jointly successful pairs

    RETURNS : Nested summary dictionary keyed by scenario
    """
    metric_keys = ["completion_time_s", "path_length_m", "min_clearance_m", "tracking_error_rms_m", "path_jaggedness_rad", "control_smoothness", "initial_plan_latency_ms", "mean_controller_ms", "mean_brier_score"]
    pair_defs = [("AStar+DWB", "RRT+DWB"), ("AStar+MDWB", "RRT+MDWB"), ("AStar+DWB", "AStar+MDWB"), ("RRT+DWB", "RRT+MDWB")]

    scenarios = sorted({r["scenario"] for r in rows})
    summary = {"alpha": alpha, "by_scenario": {}}

    for sc_mode in scenarios:
        sc_rows = [r for r in rows if r["scenario"] == sc_mode]
        by_cfg = {f"{p}+{c}": {r["trial"]: r for r in sc_rows if r["config"] == f"{p}+{c}"} for p, c in CONFIGS}

        cfg_stats = {}
        for cfg_name, trial_map in by_cfg.items():
            t_list = list(trial_map.values())
            succ_list = [r for r in t_list if r.get("success")]
            failures = {}
            for r in t_list:
                if not r.get("success"):
                    reason = r.get("failure_reason") or "failed"
                    failures[reason] = failures.get(reason, 0) + 1

            m_dist = {}
            for mk in metric_keys:
                # WATCH : Use successful trials when available; fall back to all trials if none succeeded
                vals = np.asarray([r.get(mk, 0.0) for r in (succ_list or t_list)], dtype=float)
                m_dist[mk] = {"median": float(np.median(vals)) if vals.size else 0.0, "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)) if vals.size else 0.0}

            cfg_stats[cfg_name] = {"trials": len(t_list), "success_rate": float(np.mean([1.0 if r.get("success") else 0.0 for r in t_list])) if t_list else 0.0, "failure_counts": failures, "metrics": m_dist}

        mcnemar_raw = []
        mcnemar_entries = []
        for cfg_1, cfg_2 in pair_defs:
            map_1, map_2 = by_cfg[cfg_1], by_cfg[cfg_2]
            common_trials = sorted(set(map_1.keys()) & set(map_2.keys()))
            s1 = [map_1[t].get("success", False) for t in common_trials]
            s2 = [map_2[t].get("success", False) for t in common_trials]
            p_mc = _mcnemar_p(s1, s2)
            mcnemar_raw.append(p_mc)
            mcnemar_entries.append((f"{cfg_1}_vs_{cfg_2}", p_mc))

        mcnemar_holm = _holm_adjust(mcnemar_raw)
        mcnemar_out = {}
        for (label, p_raw), p_adj in zip(mcnemar_entries, mcnemar_holm):
            mcnemar_out[label] = {"p_raw": p_raw, "p_holm": p_adj, "significant": bool(p_adj is not None and p_adj < alpha)}

        wilcoxon_out = {}
        for mk in metric_keys:
            raw_p_list = []
            pair_records = []
            for idx_p, (cfg_1, cfg_2) in enumerate(pair_defs):
                map_1, map_2 = by_cfg[cfg_1], by_cfg[cfg_2]

                # WATCH : Restrict metric comparisons to paired trials where both configurations succeeded
                paired_trials = [t for t in sorted(set(map_1.keys()) & set(map_2.keys())) if map_1[t].get("success") and map_2[t].get("success")]
                v1 = [map_1[t].get(mk, 0.0) for t in paired_trials]
                v2 = [map_2[t].get(mk, 0.0) for t in paired_trials]
                diffs = [a - b for a, b in zip(v1, v2)]
                p_w = _wilcoxon_two_sided(v1, v2)
                ci = _bootstrap_ci_95(diffs, seed=12345 + idx_p * 17)
                raw_p_list.append(p_w)
                pair_records.append((f"{cfg_1}_vs_{cfg_2}", {"paired_n": len(paired_trials), "median_diff": float(np.median(diffs)) if diffs else 0.0, "ci_95": ci, "p_raw": p_w}))

            adj_p_list = _holm_adjust(raw_p_list)
            mk_dict = {}
            for (comp_key, rec), p_adj in zip(pair_records, adj_p_list):
                rec["p_holm"] = p_adj
                rec["significant"] = bool(p_adj is not None and p_adj < alpha)
                mk_dict[comp_key] = rec
            wilcoxon_out[mk] = mk_dict

        summary["by_scenario"][sc_mode] = {"configs": cfg_stats, "mcnemar": mcnemar_out, "wilcoxon": wilcoxon_out}

    return summary

# 07.6 SUMMARIZE W_RISK SWEEP RESULTS - - -
def summarize_w_risk_sweep(rows, w_values):
    """
    WHY : Summarizes MDWB performance across swept w_risk weights and selects the top-performing setting

    HOW : Groups rows by w_risk tolerance, computes success/failure/metric medians, and ranks candidates

    RETURNS : Dictionary with "rows" list and "best_w_risk" float or None
    """
    sweep_vals = sorted({float(w) for w in (w_values or [])} | {float(r.get("w_risk", 0.0)) for r in rows})
    out = []
    for w_val in sweep_vals:
        sub_rows = [r for r in rows if abs(float(r.get("w_risk", 0.0)) - w_val) < 1e-9]

        # WATCH : Skip sweep weights with zero matching trial rows
        if not sub_rows:
            continue

        succ = [r for r in sub_rows if r.get("success")]
        out.append({"w_risk": w_val, "trials": len(sub_rows), "success_rate": 100.0 * len(succ) / len(sub_rows), "collisions": sum(1 for r in sub_rows if r.get("failure_reason") == "collision"), "timeouts": sum(1 for r in sub_rows if r.get("failure_reason") == "timeout"), "median_time_s": float(np.median([r.get("completion_time_s", 0.0) for r in succ])) if succ else 0.0, "median_min_clearance_m": float(np.median([r.get("min_clearance_m", 0.0) for r in succ])) if succ else 0.0, "median_brier": float(np.median([r.get("mean_brier_score", 0.0) for r in succ])) if succ else 0.0, "median_controller_ms": float(np.median([r.get("mean_controller_ms", 0.0) for r in sub_rows]))})

    best = sorted(out, key=lambda r: (-r["success_rate"], r["timeouts"], r["collisions"], r["median_time_s"]))[0] if out else None
    return {"rows": out, "best_w_risk": (best["w_risk"] if best else None)}

# 07.7 PLOT W_RISK SWEEP RESULTS - - -
def plot_w_risk_sweep(sweep, out_file):
    """
    WHY : Plots MDWB success rate, failure counts, and minimum clearance across swept w_risk values

    HOW : Creates a 1x3 subplot figure with log-scaled w_risk axes and saves to out_file

    RETURNS : Saved plot path string, or None when sweep rows are empty
    """
    rows = sweep.get("rows", [])

    # WATCH : Return None when no sweep rows are available to plot
    if not rows:
        return None

    ws = [r["w_risk"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))

    axes[0].plot(ws, [r["success_rate"] for r in rows], "o-", c="tab:green")
    axes[0].set_ylabel("Success (%)")
    axes[1].plot(ws, [r["collisions"] for r in rows], "o-", c="tab:red")
    axes[1].plot(ws, [r["timeouts"] for r in rows], "s--", c="tab:orange")
    axes[1].set_ylabel("Failure count")
    axes[1].legend(["collision", "timeout"], fontsize=8)
    axes[2].plot(ws, [r["median_min_clearance_m"] for r in rows], "o-", c="tab:blue")
    axes[2].set_ylabel("Median min clearance (m)")

    for ax in axes:
        ax.set_xlabel("w_risk")
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"Level 3 | w_risk sweep (MDWB) | best = {sweep.get('best_w_risk')}", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file

# 07.8 SAVE AND PRINT LEVEL 3 STATISTICS - - -
def report_level3_stats(rows, out_dir):
    """
    WHY : Writes Level 3 2x2 statistical summary JSON and prints scenario/McNemar summaries

    HOW : Calls summarize_2x2_stats, serializes to level3_2x2_stats.json, and logs headline metrics

    RETURNS : Summary dictionary, or None when rows is empty
    """
    # WATCH : Skip report generation if there are no trial rows
    if not rows:
        return None

    summary = summarize_2x2_stats(rows)
    out_path = Path(out_dir) / "level3_2x2_stats.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    for sc_mode, block in summary["by_scenario"].items():
        for cfg_name, st in block["configs"].items():
            print(f"[STATS {sc_mode.upper()}] {cfg_name}: success={100.0 * st['success_rate']:.1f}% failures={st['failure_counts']}")
        for pair_name, rec in block["mcnemar"].items():
            print(f"[McNemar {sc_mode.upper()}] {pair_name}: p_raw={rec['p_raw']:.4g} p_holm={rec['p_holm']} significant={rec['significant']}")

    print(f"[SAVED] Stats: {out_path}")
    return summary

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

# 09.1 RUN BENCHMARK CLI - - -
def main():
    """
    WHY : Parses CLI options, executes Level 3 benchmark trials, saves artifacts, and prints summaries

    HOW : Builds paired trial jobs across scenarios/trials/configs (plus optional w_risk sweep), runs sequentially or via fork pool, and writes CSV/JSON/PNG outputs

    RETURNS : None
    """
    # Step 1. Parse command-line arguments and create output directory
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

    layout_rng = random.Random(args.seed)
    visualizer = create_level3_publisher() if args.ros2 else None
    if visualizer:
        print("[INFO] Live Level 3 updates are publishing. Start the Python map with "
              "ros2 launch vehicle_description level3_visualizer.launch.py")

    trial_kwargs = {"max_time": args.max_time, "w_risk": args.w_risk, "replan_time_budget_s": args.replan_budget_s, "gz_world": args.gz_world, "record_trace": record_traces, "visualizer": visualizer}

    # Step 2. Build paired scenario maps, pedestrian scripts, and trial jobs
    jobs = []
    for mode in args.scenarios:
        for t_idx in range(1, args.trials + 1):
            sc = sample_level2_scenario(layout_rng, "moderate")
            generate_level2_map_pgm(pgm_path, sc["obstacles"], resolution=RES)
            grid = load_grid(pgm_path)
            ped_rng = random.Random(args.seed + t_idx * 97 + ord(mode))
            scripts = make_scenario_scripts(mode, sc["start"], sc["goal"], ped_rng)
            rrt_seed = args.seed + t_idx * 7919

            for p_name, c_name in CONFIGS:
                obs_seed = args.seed + t_idx * 31 + zlib.crc32(f"{mode}|{p_name}|{c_name}".encode("utf-8")) % 10000
                jobs.append((mode, t_idx, p_name, c_name, sc, scripts, rrt_seed, obs_seed, grid, trial_kwargs))

            if args.w_risk_sweep:
                for w_val in args.w_risk_sweep:
                    sweep_kwargs = dict(trial_kwargs)
                    sweep_kwargs["w_risk"] = float(w_val)
                    for p_name, c_name in CONFIGS:
                        # WATCH : Only sweep w_risk for MDWB configurations
                        if c_name != "MDWB":
                            continue
                        obs_seed = args.seed + t_idx * 31 + zlib.crc32(f"{mode}|{p_name}|{c_name}|{w_val}".encode("utf-8")) % 10000
                        jobs.append((mode, t_idx, p_name, c_name, sc, scripts, rrt_seed, obs_seed, grid, sweep_kwargs))

    # Step 3. Run trial jobs sequentially or across worker processes
    if args.workers > 1:
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            results = list(pool.imap(_run_trial_job, jobs, chunksize=1))
    else:
        results = [_run_trial_job(job) for job in jobs]

    all_rows = [row for row, _ in results]
    all_traces = [trace for _, trace in results if trace]

    # Step 4. Deduplicate sweep rows if needed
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

    # Step 5. Export per-scenario CSVs, scenario trace grids, and console summaries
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

    # Step 6. Save combined CSV/JSON artifacts, traces, statistics report, and sweep outputs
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
