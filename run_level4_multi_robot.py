"""
RUN_LEVEL4_MULTI_ROBOT ::: MULTI-ROBOT WAREHOUSE BENCHMARK WITH BOTTLENECK COORDINATION

=================================

# WHY :
# Evaluates multi-robot A*/RRT + MDWB warehouse navigation with bottleneck token coordination, yielding/evasion, and trace/workbook export.

# HOW :
# 1. Samples non-overlapping multi-robot warehouse start/goal pairs and aisle pedestrian scripts
# 2. Arbitrates bottleneck zone access via MultiRobotCoordinator tokens with deadlock timeouts
# 3. Steps multi-robot simulations with replanning, evasion/yielding, and MDWB local control
# 4. Renders trajectory grids and signaling timelines, writes Excel/JSON summaries, and reports stats

# OUTPUT :
# Multi-robot XLSX/CSV and JSON results, trajectory grid PNGs, signaling timeline PNGs, and stats report
"""

# 01. LIBRARY IMPORTS - - - -

# WHY : Standard library utilities, plotting, array math, statistical reporting, and warehouse/planner modules

import argparse  # CLI option parsing
import csv  # CSV fallback export
import json  # JSON results serialization
import math  # Geometry and distance helpers
import multiprocessing  # Parallel worker execution for multi-robot trials
import random  # Reproducible scenario and sensor RNGs
import zlib  # Deterministic per-team/planner observation seed offsets
from pathlib import Path  # Output path construction

import matplotlib.pyplot as plt  # Trajectory grid and signaling timeline plots
import numpy as np  # Array math, aggregations, and numerical types

from astar import AStarPlanner  # Grid A* global planner
from rrt import RRTPlanner  # Sampling-based RRT global planner
from mdwb import MDWBLocalPlanner  # Markov prediction-aware DWB local controller
from lidar_tracker import noisy_observations_from_gt  # Noisy ground-truth observations for dynamic agents
from pedestrian_motion import evaluate_pedestrians, move_pedestrians  # Scripted pedestrian motion and Gazebo sync
from run_level2 import CRUISE, HALF, ORIGIN, PLAN_RADIUS, RADIUS, RES  # Shared arena constants and robot/cruise specs
from stats_utils import report_multi_robot_stats  # Multi-robot statistical summary reporter

try:
    from run_level3_updated_3 import (WAREHOUSE_RACKS, WAREHOUSE_STAGING_POINTS, _find_nearest_free_xy, _jaggedness, _resample_path, build_warehouse_grid, make_warehouse_scripts, path_is_blocked, plan_with_budget, _write_csv, _collect_ped_tracks, _draw_ped_tracks, _draw_static_layer, _setup_half_axes, scene_clearance)
except ImportError:
    from run_level3_updated import (WAREHOUSE_RACKS, WAREHOUSE_STAGING_POINTS, _find_nearest_free_xy, _jaggedness, _resample_path, build_warehouse_grid, make_warehouse_scripts, path_is_blocked, plan_with_budget, _write_csv, _collect_ped_tracks, _draw_ped_tracks, _draw_static_layer, _setup_half_axes, scene_clearance)

# 02. CONSTANTS AND ZONE DEFINITIONS - - - -

# WHY : Configures robot naming, pedestrian scenario, plot colors, and bottleneck corridor boxes
# HOW : Defines Kestrel naming prefix, pattern "b", robot color cycle, and (zone_id, x_min, y_min, x_max, y_max) tuples

ROBOT_PREFIX = "Kestrel"
PEDESTRIAN_PATTERN = "b"
ROBOT_COLORS = ["tab:blue", "tab:green", "tab:purple", "tab:cyan"]

BOTTLENECK_ZONES = [("aisle_west", -3.70, -4.5, -1.70, 4.5), ("aisle_mid", -1.00, -4.5, 1.00, 4.5), ("aisle_east", 1.70, -4.5, 3.70, 4.5), ("cross_aisle", -5.8, -1.00, 5.8, 1.00)]

# 03. ZONE AND SCENARIO SAMPLING HELPERS - - - -

# 03.1 GENERATE ROBOT IDENTIFIERS - - -
def make_robot_names(num_robots):
    """
    WHY : Builds sequential robot IDs using ROBOT_PREFIX

    HOW : Formats 1-based indices for max(1, int(num_robots)) robots

    RETURNS : List of robot ID strings
    """
    return [f"{ROBOT_PREFIX}-{i + 1}" for i in range(max(1, int(num_robots)))]

# 03.2 PARSE NUMERIC SORT KEY FOR ROBOT ID - - -
def _robot_sort_key(robot_id):
    """
    WHY : Extracts the trailing integer index from a robot ID for deterministic tie-breaking

    HOW : Splits on '-' and parses the final token as int, returning 999 on ValueError

    RETURNS : Integer sort key
    """
    try:
        return int(str(robot_id).split("-")[-1])
    except ValueError:
        return 999

# 03.3 CHECK POINT AGAINST BOTTLENECK ZONES - - -
def _point_in_zone(x, y, pad=0.0):
    """
    WHY : Identifies whether coordinate (x, y) lies inside any padded bottleneck zone

    HOW : Checks inclusive bounds [x0 - pad, x1 + pad] and [y0 - pad, y1 + pad] across BOTTLENECK_ZONES

    RETURNS : Matching zone_id string, or None if outside all zones
    """
    for zid, x0, y0, x1, y1 in BOTTLENECK_ZONES:
        if (x0 - pad) <= x <= (x1 + pad) and (y0 - pad) <= y <= (y1 + pad):
            return zid
    return None

# 03.4 COMPUTE DISTANCE FROM POINT TO ZONE - - -
def _zone_gap(x, y, zone_id):
    """
    WHY : Computes Euclidean distance from (x, y) to the boundary of a target bottleneck zone

    HOW : Clamps horizontal and vertical excursions outside [x0, x1] and [y0, y1] and takes math.hypot

    RETURNS : Distance in meters (0.0 if inside or zone_id not found)
    """
    for zid, x0, y0, x1, y1 in BOTTLENECK_ZONES:
        if zid == zone_id:
            dx = max(x0 - x, 0.0, x - x1)
            dy = max(y0 - y, 0.0, y - y1)
            return math.hypot(dx, dy)
    return 0.0

# 03.5 DETECT UPCOMING BOTTLENECK ZONE ON PATH - - -
def _upcoming_zone(path, wp_idx, lookahead_pts=14):
    """
    WHY : Determines the next bottleneck zone a robot will enter along its lookahead window

    HOW : Scans up to lookahead_pts waypoints starting at wp_idx using _point_in_zone with 0.15 m padding

    RETURNS : First matching zone_id string, or None if no bottleneck zone is upcoming
    """
    # WATCH : Return None if path is empty
    if not path:
        return None
    for px, py in path[wp_idx : min(len(path), wp_idx + lookahead_pts)]:
        zid = _point_in_zone(px, py, pad=0.15)
        if zid is not None:
            return zid
    return None

# 03.6 CHECK INITIAL CLEARANCE FROM PEDS AND PEERS - - -
def _is_clear_of_peds_and_peers(xy, scripts, peer_poses, min_margin=0.55):
    """
    WHY : Checks whether a candidate spawn/goal coordinate has enough clearance from initial pedestrians and peer spawns

    HOW : Evaluates t=0 pedestrian positions and accepted peer poses against min_margin

    RETURNS : True if clear of all pedestrians and peers; False otherwise
    """
    px, py = float(xy[0]), float(xy[1])
    for ped in evaluate_pedestrians(0.0, scripts=scripts):
        r_ped = float(ped.get("radius", 0.25))
        if math.hypot(px - float(ped["x"]), py - float(ped["y"])) < (r_ped + min_margin):
            return False
    for peer in peer_poses:
        if math.hypot(px - float(peer["x"]), py - float(peer["y"])) < (RADIUS + min_margin):
            return False
    return True

# 03.7 SAMPLE MULTI-ROBOT WAREHOUSE SCENARIO - - -
def sample_multi_robot_scenario(rng, grid, num_robots=2):
    """
    WHY : Samples feasible, well-separated start and goal pairs for num_robots in the warehouse

    HOW : Draws staging pairs >= 7.5 m apart, snaps jittered points to free space, checks rack/ped/peer clearance, and builds scripts

    RETURNS : Scenario bundle dict with "robots", "obstacles", and "scripts"
    """
    robot_ids = make_robot_names(num_robots)
    obstacles = [{"type": "box", "x": rx, "y": ry, "w": rw, "h": rh, "label": f"R{i + 1}"} for i, (rx, ry, rw, rh) in enumerate(WAREHOUSE_RACKS)]
    scripts = make_warehouse_scripts(PEDESTRIAN_PATTERN, rng)
    pair_pool = [(s, g) for s in WAREHOUSE_STAGING_POINTS for g in WAREHOUSE_STAGING_POINTS if math.hypot(g[0] - s[0], g[1] - s[1]) >= 7.5]

    for _ in range(300):
        chosen_starts = []
        chosen_goals = []
        accepted_peers = []
        ok = True

        for _ in robot_ids:
            raw_s, raw_g = rng.choice(pair_pool)
            s_xy = _find_nearest_free_xy((raw_s[0] + rng.uniform(-0.2, 0.2), raw_s[1] + rng.uniform(-0.2, 0.2)), grid, min_clearance_m=PLAN_RADIUS + 0.15)
            g_xy = _find_nearest_free_xy((raw_g[0] + rng.uniform(-0.2, 0.2), raw_g[1] + rng.uniform(-0.2, 0.2)), grid, min_clearance_m=PLAN_RADIUS + 0.15)

            if scene_clearance(s_xy[0], s_xy[1], obstacles, robot_radius=PLAN_RADIUS) <= 0.05:
                ok = False
                break
            if scene_clearance(g_xy[0], g_xy[1], obstacles, robot_radius=PLAN_RADIUS) <= 0.05:
                ok = False
                break
            if not _is_clear_of_peds_and_peers(s_xy, scripts, accepted_peers, min_margin=0.60):
                ok = False
                break
            if not _is_clear_of_peds_and_peers(g_xy, scripts, accepted_peers, min_margin=0.50):
                ok = False
                break
            if any(math.hypot(s_xy[0] - ps[0], s_xy[1] - ps[1]) < 1.1 for ps in chosen_starts):
                ok = False
                break
            if any(math.hypot(g_xy[0] - pg[0], g_xy[1] - pg[1]) < 1.1 for pg in chosen_goals):
                ok = False
                break

            chosen_starts.append(s_xy)
            chosen_goals.append(g_xy)
            accepted_peers.append({"x": s_xy[0], "y": s_xy[1]})

        if ok:
            return {"robots": {rid: {"start": s_xy, "goal": g_xy} for rid, s_xy, g_xy in zip(robot_ids, chosen_starts, chosen_goals)}, "obstacles": obstacles, "scripts": scripts}

    # WATCH : Raise RuntimeError when 300 attempts fail to sample valid multi-robot spawns
    raise RuntimeError("Could not sample non-overlapping multi-robot warehouse spawns.")

# 04. MULTI-ROBOT BOTTLENECK COORDINATOR - - - -

# 04.1 INITIALIZE AND STEP BOTTLENECK ARBITRATION - - -
class MultiRobotCoordinator:
    """
    WHY : Coordinates bottleneck zone requests and yielding among multiple robots to reduce deadlocks

    HOW : Assigns zone tokens by hold/wait/goal-distance/ID priority, gates yielding by distance, and releases yields after yield_timeout_s

    RETURNS : Per-robot decision dictionaries with "should_yield", "yielding_to", and "broadcast"
    """

    def __init__(self, robot_ids, yield_timeout_s=4.5):
        """
        WHY : Initializes per-robot token ownership, wait accumulators, and status broadcasts

        HOW : Sets yield_timeout_s and zone_gate_m and seeds default MOVING broadcast records

        RETURNS : None
        """
        self.robot_ids = list(robot_ids)
        self.yield_timeout_s = float(yield_timeout_s)
        self.tokens = {}
        self.zone_gate_m = 3.0
        self._wait_acc = {rid: 0.0 for rid in self.robot_ids}
        self._last_t = None
        self.broadcasts = {rid: {"robot_id": rid, "state": "MOVING", "target_zone": None, "yielding_to": None, "yield_since": None, "goal_dist": float("inf")} for rid in self.robot_ids}

    # 04.2 RELEASE TOKENS HELD BY ROBOT - - -
    def release_tokens_for(self, rid):
        """
        WHY : Frees any bottleneck zone tokens currently owned by rid

        HOW : Deletes all entries in self.tokens whose owner equals rid

        RETURNS : None
        """
        for z in [z for z, owner in self.tokens.items() if owner == rid]:
            del self.tokens[z]

    # 04.3 COMPUTE CONTENDER PRIORITY TUPLE - - -
    def _priority_tuple(self, rid, st):
        """
        WHY : Orders zone contenders deterministically favoring current owners, longer waiters, and closer goals

        HOW : Returns tuple (not_holding_token, -accumulated_wait, goal_dist, robot_sort_key)

        RETURNS : Comparable priority tuple
        """
        holds_token = 0 if st.get("target_zone") and self.tokens.get(st["target_zone"]) == rid else 1
        return (holds_token, -self._wait_acc.get(rid, 0.0), float(st.get("goal_dist", float("inf"))), _robot_sort_key(rid))

    # 04.4 UPDATE TOKENS, BROADCASTS, AND YIELD DECISIONS - - -
    def step_signals(self, elapsed, states_by_id):
        """
        WHY : Advances token ownership, wait timers, broadcast states, and yield commands at simulation time elapsed

        HOW : Prunes stale tokens, arbitrates zone contenders, applies distance gates and yield timeouts, and updates broadcasts

        RETURNS : Dictionary mapping each robot_id to {"should_yield", "yielding_to", "broadcast"}
        """
        # Step 1. Advance elapsed time delta and release tokens for finished or departed owners
        step_dt = 0.0 if self._last_t is None else max(0.0, float(elapsed) - self._last_t)
        self._last_t = float(elapsed)

        for zid, owner in list(self.tokens.items()):
            r_st = states_by_id.get(owner)
            if not r_st or r_st.get("arrived"):
                del self.tokens[zid]
                continue
            cur_z = _point_in_zone(r_st["x"], r_st["y"], pad=0.10)
            if cur_z != zid and r_st.get("intent_zone") != zid:
                del self.tokens[zid]

        # Step 2. Arbitrate zone ownership among active requesting robots
        contenders_by_zone = {}
        for rid in self.robot_ids:
            r_st = states_by_id.get(rid)
            if r_st and not r_st.get("arrived") and r_st.get("intent_zone"):
                contenders_by_zone.setdefault(r_st["intent_zone"], []).append(rid)

        for zid, contenders in contenders_by_zone.items():
            contenders.sort(key=lambda r: self._priority_tuple(r, states_by_id[r]))
            cur_owner = self.tokens.get(zid)
            if cur_owner in contenders:
                # Reassign token if another contender has waited > 1.5 s longer than current owner
                if cur_owner != contenders[0] and (self._wait_acc.get(contenders[0], 0.0) - self._wait_acc.get(cur_owner, 0.0)) > 1.5:
                    self.tokens[zid] = contenders[0]
            else:
                self.tokens[zid] = contenders[0]

        # Step 3. Compute yield state, timeout overrides, and broadcasts per robot
        decisions = {}
        for rid in self.robot_ids:
            r_st = states_by_id.get(rid)
            prev = self.broadcasts[rid]

            # WATCH : Mark completed or missing robots as ARRIVED and release their tokens
            if not r_st or r_st.get("arrived"):
                self.release_tokens_for(rid)
                b = {"robot_id": rid, "state": "ARRIVED", "target_zone": None, "yielding_to": None, "yield_since": None, "goal_dist": 0.0}
                self.broadcasts[rid] = b
                decisions[rid] = {"should_yield": False, "yielding_to": None, "broadcast": b}
                continue

            req_z = r_st.get("intent_zone")
            owner = self.tokens.get(req_z) if req_z else None
            must_yield = bool(req_z and owner is not None and owner != rid)

            if must_yield:
                o_st = states_by_id.get(owner)
                if o_st is None or o_st.get("arrived"):
                    must_yield = False
                elif _zone_gap(o_st["x"], o_st["y"], req_z) > self.zone_gate_m:
                    must_yield = False
                elif _point_in_zone(r_st["x"], r_st["y"], pad=0.10) == req_z and _point_in_zone(o_st["x"], o_st["y"], pad=0.10) == req_z:
                    must_yield = False

            if must_yield:
                y_since = prev["yield_since"] if prev["yielding_to"] == owner and prev["yield_since"] is not None else elapsed
                # WATCH : Override yield after yield_timeout_s to prevent indefinite deadlocks
                if (elapsed - y_since) > self.yield_timeout_s:
                    must_yield = False
                    y_since = None
            else:
                y_since = None

            if must_yield:
                self._wait_acc[rid] = self._wait_acc.get(rid, 0.0) + step_dt
            else:
                self._wait_acc[rid] = max(0.0, self._wait_acc.get(rid, 0.0) - step_dt)

            b = {"robot_id": rid, "state": "YIELDING" if must_yield else ("REQUESTING" if req_z else "MOVING"), "target_zone": req_z, "yielding_to": owner if must_yield else None, "yield_since": y_since, "goal_dist": float(r_st.get("goal_dist", float("inf")))}
            self.broadcasts[rid] = b
            decisions[rid] = {"should_yield": must_yield, "yielding_to": owner if must_yield else None, "broadcast": b}

        return decisions

# 05. DYNAMIC CLEARANCE AND REROUTING HELPERS - - - -

# 05.1 FIND CLOSEST DYNAMIC AGENT GAP - - -
def _nearest_dynamic_gap(x, y, gt_peds, robot_radius=RADIUS):
    """
    WHY : Computes the smallest surface-to-surface gap from (x, y) to any dynamic agent

    HOW : Iterates over pedestrians/ped_amrs and subtracts robot_radius and agent radius from center distance

    RETURNS : Tuple (min_gap_m, closest_agent_id_or_None)
    """
    best_gap = float("inf")
    best_id = None
    for ped in gt_peds:
        px = float(ped.get("x", 0.0))
        py = float(ped.get("y", 0.0))
        pr = float(ped.get("radius", 0.25))
        gap = math.hypot(x - px, y - py) - float(robot_radius) - pr
        if gap < best_gap:
            best_gap = gap
            best_id = ped.get("id")
    return best_gap, best_id

# 05.2 RANK ALTERNATE CORRIDOR VIA-POINTS - - -
def _pick_alternate_goal_or_waypoint(grid, cur_xy, goal_xy, obstacles, traffic, plan_radius=PLAN_RADIUS):
    """
    WHY : Suggests clear corridor via-points when a robot gets stuck requesting a congested bottleneck

    HOW : Evaluates candidate aisle/cross-aisle intersections snapped to free space and scores by goal proximity minus traffic penalty

    RETURNS : Top up to 4 candidate (wx, wy) via-point tuples
    """
    cx, cy = float(cur_xy[0]), float(cur_xy[1])
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    candidates = []

    for cand_x in (-4.95, -2.70, -0.35, 2.70, 4.95):
        for cand_y in (-4.95, -2.70, 0.0, 2.70, 4.95):
            if math.hypot(cand_x - cx, cand_y - cy) < 1.2:
                continue
            free_xy = _find_nearest_free_xy((cand_x, cand_y), grid, min_clearance_m=plan_radius + 0.15, max_search_m=1.2)
            if scene_clearance(free_xy[0], free_xy[1], obstacles, robot_radius=plan_radius) <= 0.12:
                continue

            dist_score = math.hypot(gx - free_xy[0], gy - free_xy[1]) + 0.35 * math.hypot(free_xy[0] - cx, free_xy[1] - cy)
            ped_pen = 0.0
            for tx, ty, tr, _ in traffic:
                d = math.hypot(free_xy[0] - tx, free_xy[1] - ty) - plan_radius - tr
                if d < 1.2:
                    ped_pen += (1.2 - d) * 4.0
            candidates.append((dist_score + ped_pen, free_xy))

    candidates.sort(key=lambda item: item[0])
    return [xy for _, xy in candidates[:4]]

# 06. MULTI-ROBOT SIMULATION LOOP AND WORKER - - - -

# 06.1 EXECUTE ONE MULTI-ROBOT TRIAL - - -
def run_multi_robot_trial(grid, scenario_bundle, num_robots=2, max_time=120.0, dt=0.1, w_risk=25.0, replan_time_budget_s=2.0, yield_timeout_s=4.5, request_timeout_s=None, evade_buffer_m=0.70, gz_world=None, record_trace=True, obs_seed=None, planner_name="AStar"):
    """
    WHY : Simulates multiple robots navigating warehouse aisles simultaneously with MDWB and bottleneck coordination

    HOW : Initializes per-robot planners/controllers, coordinates zone signals each step, handles replanning/yielding/evasion, and aggregates team & per-robot metrics

    RETURNS : Dictionary with "multi_robot_success", "makespan_s", "team_min_clearance_m", "obstacles", and "robots"
    """
    # Step 1. Unpack scenario definitions and initialize per-robot state containers
    robots_spec = scenario_bundle["robots"]
    obstacles = scenario_bundle["obstacles"]
    scripts = scenario_bundle["scripts"]
    robot_ids = list(robots_spec.keys())

    planners = {}
    controllers = {}
    paths = {}
    path_arrs = {}
    poses = {}
    vels = {}
    wp_idxs = {}
    arrived = {}
    failed_reason = {}
    completion_times = {}
    min_clears = {}
    errors_by_id = {rid: [] for rid in robot_ids}
    ang_accels_by_id = {rid: [] for rid in robot_ids}
    req_timeout = float(request_timeout_s) if request_timeout_s is not None else max(4.0, float(yield_timeout_s))
    replan_counts = {rid: 0 for rid in robot_ids}
    last_replan_t = {rid: -5.0 for rid in robot_ids}
    request_stuck_since = {rid: None for rid in robot_ids}
    reroute_cooldown_until = {rid: -1.0 for rid in robot_ids}
    progress_hist = {}
    stall_idx = {rid: 0 for rid in robot_ids}
    trace_by_id = {rid: [] for rid in robot_ids}

    # Step 2. Create planners, MDWB controllers, and initial global paths per robot
    for rid in robot_ids:
        planners[rid] = RRTPlanner(grid, RES, ORIGIN, ORIGIN, robot_radius=PLAN_RADIUS) if planner_name == "RRT" else AStarPlanner(grid, RES, ORIGIN, ORIGIN, robot_radius=PLAN_RADIUS)
        controllers[rid] = MDWBLocalPlanner(grid, RES, ORIGIN, ORIGIN, robot_radius=0.20, max_vel_x=max(0.5, CRUISE), goal_tolerance=0.25, cruise_speed_mps=CRUISE, w_risk=w_risk)

        s_xy = robots_spec[rid]["start"]
        g_xy = robots_spec[rid]["goal"]
        raw_p, _ = plan_with_budget(planner_name, planners[rid], s_xy, g_xy, time_budget_s=replan_time_budget_s)

        # WATCH : Mark robot planning_failed if initial global planning fails or exceeds budget
        if not raw_p or len(raw_p) < 2:
            arrived[rid] = False
            failed_reason[rid] = "planning_failed"
            completion_times[rid] = max_time
            paths[rid] = []
            path_arrs[rid] = np.zeros((0, 2))
            poses[rid] = (s_xy[0], s_xy[1], 0.0)
            vels[rid] = (0.0, 0.0)
            wp_idxs[rid] = 0
            min_clears[rid] = 0.0
            progress_hist[rid] = [(0.0, s_xy[0], s_xy[1])]
        else:
            res_p = _resample_path(raw_p, 0.1)
            paths[rid] = res_p
            path_arrs[rid] = np.asarray(res_p, dtype=float)
            th0 = math.atan2(res_p[1][1] - res_p[0][1], res_p[1][0] - res_p[0][0])
            poses[rid] = (s_xy[0], s_xy[1], th0)
            vels[rid] = (0.0, 0.0)
            wp_idxs[rid] = 0
            arrived[rid] = False
            failed_reason[rid] = ""
            completion_times[rid] = max_time
            min_clears[rid] = float("inf")
            progress_hist[rid] = [(0.0, s_xy[0], s_xy[1])]

    coordinator = MultiRobotCoordinator(robot_ids, yield_timeout_s=yield_timeout_s)
    obs_rng = random.Random(42 + num_robots if obs_seed is None else int(obs_seed))
    steps = int(round(max_time / dt))

    # Step 3. Advance multi-robot simulation loop
    for step in range(steps):
        elapsed = step * dt
        gt_peds = evaluate_pedestrians(elapsed, scripts=scripts)
        if gz_world:
            move_pedestrians([(p["id"], p["x"], p["y"]) for p in gt_peds], world=gz_world)

        states_snap = {}
        for rid in robot_ids:
            x, y, th = poses[rid]
            g_xy = robots_spec[rid]["goal"]
            done = arrived[rid] or bool(failed_reason[rid])
            z_req = _upcoming_zone(paths[rid], wp_idxs[rid]) if not done and paths[rid] else None
            states_snap[rid] = {"x": x, "y": y, "th": th, "arrived": done, "intent_zone": z_req, "goal_dist": math.dist((x, y), g_xy)}

        decisions = coordinator.step_signals(elapsed, states_snap)

        # Step 4. Check clearances, record traces, and detect collisions or goal arrivals
        for rid in robot_ids:
            if arrived[rid] or failed_reason[rid]:
                continue
            x, y, th = poses[rid]
            g_xy = robots_spec[rid]["goal"]

            clear = scene_clearance(x, y, obstacles, robot_radius=RADIUS)
            for ped in gt_peds:
                d_p = math.hypot(x - float(ped["x"]), y - float(ped["y"])) - RADIUS - float(ped.get("radius", 0.25))
                clear = min(clear, d_p)
            for other_id in robot_ids:
                if other_id == rid or failed_reason[other_id] == "planning_failed":
                    continue
                ox, oy, _ = poses[other_id]
                d_r = math.hypot(x - ox, y - oy) - 2.0 * RADIUS
                clear = min(clear, d_r)
            min_clears[rid] = min(min_clears[rid], clear)

            if record_trace:
                trace_by_id[rid].append({"t": elapsed, "x": x, "y": y, "th": th, "signal": decisions[rid]["broadcast"]["state"], "yielding_to": decisions[rid]["broadcast"]["yielding_to"], "peds": [{"id": p["id"], "x": p["x"], "y": p["y"]} for p in gt_peds]})

            # WATCH : Record collision and release tokens if robot clearance hits or drops below zero
            if clear <= 0.0:
                failed_reason[rid] = "collision"
                completion_times[rid] = elapsed
                coordinator.release_tokens_for(rid)
                continue

            # WATCH : Mark robot arrived once within goal_tolerance of goal
            if math.dist((x, y), g_xy) <= controllers[rid].goal_tolerance:
                arrived[rid] = True
                completion_times[rid] = elapsed
                coordinator.release_tokens_for(rid)

        if all(arrived[r] or bool(failed_reason[r]) for r in robot_ids):
            break

        # Step 5. Replan if stalled/blocked, execute yield/evasion, or step MDWB control
        for rid in robot_ids:
            if arrived[rid] or failed_reason[rid]:
                continue
            x, y, th = poses[rid]
            curr_v, curr_w = vels[rid]
            g_xy = robots_spec[rid]["goal"]

            progress_hist[rid].append((elapsed, x, y))
            while stall_idx[rid] < len(progress_hist[rid]) and elapsed - progress_hist[rid][stall_idx[rid]][0] >= 5.0:
                stall_idx[rid] += 1
            stalled = False
            if stall_idx[rid] > 0:
                ref_t, ref_x, ref_y = progress_hist[rid][stall_idx[rid] - 1]
                stalled = math.hypot(x - ref_x, y - ref_y) < 0.10

            traffic = [(p["x"], p["y"], float(p.get("radius", 0.25)), math.hypot(p.get("vx", 0.0), p.get("vy", 0.0))) for p in gt_peds]
            for oid in robot_ids:
                if oid == rid or arrived[oid] or failed_reason[oid] == "planning_failed":
                    continue
                ox, oy, _ = poses[oid]
                ovx, ovy = vels[oid]
                traffic.append((ox, oy, RADIUS, math.hypot(ovx, ovy)))

            blocked = path_is_blocked(paths[rid], wp_idxs[rid], obstacles, traffic)

            cur_sig = decisions[rid]["broadcast"]["state"]
            if cur_sig == "REQUESTING" and stalled:
                if request_stuck_since[rid] is None:
                    request_stuck_since[rid] = elapsed
            else:
                request_stuck_since[rid] = None

            stuck_in_request = cur_sig == "REQUESTING" and request_stuck_since[rid] is not None and (elapsed - request_stuck_since[rid]) >= req_timeout and elapsed >= reroute_cooldown_until[rid]

            if stuck_in_request:
                # Release token and try two-segment via-point rerouting before direct goal replanning
                coordinator.release_tokens_for(rid)
                last_replan_t[rid] = elapsed
                reroute_cooldown_until[rid] = elapsed + max(3.5, req_timeout)
                request_stuck_since[rid] = elapsed
                alt_wps = _pick_alternate_goal_or_waypoint(grid, (x, y), g_xy, obstacles, traffic, plan_radius=PLAN_RADIUS)
                planned_alt = False
                for via_xy in alt_wps:
                    seg1, _ = plan_with_budget(planner_name, planners[rid], (x, y), via_xy, time_budget_s=replan_time_budget_s)
                    seg2, _ = plan_with_budget(planner_name, planners[rid], via_xy, g_xy, time_budget_s=replan_time_budget_s)
                    if seg1 and len(seg1) >= 2 and seg2 and len(seg2) >= 2:
                        combined = seg1 + seg2[1:]
                        paths[rid] = _resample_path(combined, 0.1)
                        path_arrs[rid] = np.asarray(paths[rid], dtype=float)
                        wp_idxs[rid] = 0
                        replan_counts[rid] += 1
                        planned_alt = True
                        break
                if not planned_alt:
                    new_raw, _ = plan_with_budget(planner_name, planners[rid], (x, y), g_xy, time_budget_s=replan_time_budget_s)
                    if new_raw and len(new_raw) >= 2:
                        paths[rid] = _resample_path(new_raw, 0.1)
                        path_arrs[rid] = np.asarray(paths[rid], dtype=float)
                        wp_idxs[rid] = 0
                        replan_counts[rid] += 1
            elif (stalled or blocked) and (elapsed - last_replan_t[rid] >= 2.0) and elapsed >= reroute_cooldown_until[rid]:
                last_replan_t[rid] = elapsed
                new_raw, _ = plan_with_budget(planner_name, planners[rid], (x, y), g_xy, time_budget_s=replan_time_budget_s)
                if new_raw and len(new_raw) >= 2:
                    paths[rid] = _resample_path(new_raw, 0.1)
                    path_arrs[rid] = np.asarray(paths[rid], dtype=float)
                    wp_idxs[rid] = 0
                    replan_counts[rid] += 1

            if len(path_arrs[rid]) >= 2:
                errors_by_id[rid].append(float(np.min(np.hypot(path_arrs[rid][:, 0] - x, path_arrs[rid][:, 1] - y))))

            dyn_gap, _ = _nearest_dynamic_gap(x, y, gt_peds, robot_radius=RADIUS)
            if decisions[rid]["should_yield"]:
                if dyn_gap < evade_buffer_m:
                    # Step away from nearby dynamic threats while preserving rack clearance
                    away_x = 0.0
                    away_y = 0.0
                    for ped in gt_peds:
                        px, py = float(ped.get("x", 0.0)), float(ped.get("y", 0.0))
                        pr = float(ped.get("radius", 0.25))
                        dx, dy = x - px, y - py
                        dist_c = math.hypot(dx, dy)
                        if (dist_c - RADIUS - pr) < evade_buffer_m and dist_c > 1e-6:
                            w_push = (evade_buffer_m - (dist_c - RADIUS - pr)) / max(evade_buffer_m, 1e-3)
                            away_x += (dx / dist_c) * w_push
                            away_y += (dy / dist_c) * w_push
                    norm_a = math.hypot(away_x, away_y)
                    if norm_a > 1e-6:
                        ux, uy = away_x / norm_a, away_y / norm_a
                        step_dist = min(0.18, max(0.06, (evade_buffer_m - dyn_gap) * 0.45))
                        cand_x = x + ux * step_dist
                        cand_y = y + uy * step_dist
                        if scene_clearance(cand_x, cand_y, obstacles, robot_radius=RADIUS) > 0.06:
                            target_yaw = math.atan2(uy, ux)
                            yaw_err = math.atan2(math.sin(target_yaw - th), math.cos(target_yaw - th))
                            cmd_w = max(-1.5, min(1.5, yaw_err / max(dt, 1e-3)))
                            cmd_v = max(-0.25, min(0.35, step_dist / max(dt, 1e-3) * max(0.25, math.cos(yaw_err))))
                            new_th = th + cmd_w * dt
                            new_x = x + cmd_v * math.cos(new_th) * dt
                            new_y = y + cmd_v * math.sin(new_th) * dt
                            if scene_clearance(new_x, new_y, obstacles, robot_radius=RADIUS) > 0.04:
                                ang_accels_by_id[rid].append(abs(cmd_w - curr_w) / dt)
                                poses[rid] = (new_x, new_y, new_th)
                                vels[rid] = (cmd_v, cmd_w)
                                continue

                cmd_v, cmd_w = 0.0, 0.0
                ang_accels_by_id[rid].append(abs(cmd_w - curr_w) / dt)
                poses[rid] = (x, y, th)
                vels[rid] = (cmd_v, cmd_w)
                continue

            peer_obs = [{"id": oid, "x": poses[oid][0], "y": poses[oid][1], "radius": RADIUS} for oid in robot_ids if oid != rid and not arrived[oid] and failed_reason[oid] != "planning_failed"]
            noisy_obs = noisy_observations_from_gt(list(gt_peds), obs_rng)
            for po in peer_obs:
                ox, oy, _ = poses[po["id"]]
                ovx, ovy = vels[po["id"]]
                noisy_obs.append({"id": po["id"], "x": ox, "y": oy, "vx": ovx, "vy": ovy, "radius": RADIUS, "is_robot": True})

            cmd_v, cmd_w, info = controllers[rid].compute_velocity_commands((x, y, th), (curr_v, curr_w), paths[rid], dt=dt, last_waypoint_idx=wp_idxs[rid], pedestrian_observations=noisy_obs)
            wp_idxs[rid] = info.get("waypoint_idx", wp_idxs[rid])
            ang_accels_by_id[rid].append(abs(cmd_w - curr_w) / dt)
            new_th = th + cmd_w * dt
            new_x = x + cmd_v * math.cos(new_th) * dt
            new_y = y + cmd_v * math.sin(new_th) * dt
            poses[rid] = (new_x, new_y, new_th)
            vels[rid] = (cmd_v, cmd_w)

    # Step 6. Label unfinished active robots as timed out and assemble per-robot & team results
    for rid in robot_ids:
        if not arrived[rid] and not failed_reason[rid]:
            failed_reason[rid] = "timeout"
            completion_times[rid] = max_time

    per_robot = {}
    for rid in robot_ids:
        pa = path_arrs[rid]
        per_robot[rid] = {"success": bool(arrived[rid]), "failure_reason": failed_reason[rid], "completion_time_s": float(completion_times[rid]), "path_length_m": float(np.linalg.norm(np.diff(pa, axis=0), axis=1).sum()) if len(pa) >= 2 else 0.0, "min_clearance_m": max(0.0, float(min_clears[rid])) if min_clears[rid] != float("inf") else 0.0, "tracking_error_rms_m": float(np.sqrt(np.mean(np.square(errors_by_id[rid])))) if errors_by_id[rid] else 0.0, "path_jaggedness_rad": _jaggedness(paths[rid]), "control_smoothness": float(np.mean(ang_accels_by_id[rid])) if ang_accels_by_id[rid] else 0.0, "replan_count": replan_counts[rid], "start": list(robots_spec[rid]["start"]), "goal": list(robots_spec[rid]["goal"]), "trace": trace_by_id[rid] if record_trace else []}

    return {"multi_robot_success": all(per_robot[r]["success"] for r in robot_ids), "makespan_s": max(per_robot[r]["completion_time_s"] for r in robot_ids), "team_min_clearance_m": min(per_robot[r]["min_clearance_m"] for r in robot_ids), "obstacles": obstacles, "robots": per_robot}

# 06.2 WORKER ENTRYPOINT FOR TRIAL JOB - - -
def _run_trial_job(job):
    """
    WHY : Executes one multi-robot trial job and attaches team-size and trial identifiers

    HOW : Unpacks job tuple, calls run_multi_robot_trial, and returns trial summary record

    RETURNS : Dictionary containing team metrics, obstacles, and per-robot outputs
    """
    n_robots, t_idx, sc_bundle, grid, trial_kwargs = job
    out = run_multi_robot_trial(grid=grid, scenario_bundle=sc_bundle, **trial_kwargs)
    return {"num_robots": n_robots, "trial": t_idx, "multi_robot_success": out["multi_robot_success"], "makespan_s": out["makespan_s"], "team_min_clearance_m": out["team_min_clearance_m"], "obstacles": out["obstacles"], "robots": out["robots"]}

# 07. PLOTTING AND WORKBOOK EXPORT - - - -

# 07.1 DRAW SINGLE MULTI-ROBOT TRIAL - - -
def _draw_multi_robot_trial(ax, trial_data, compact=True):
    """
    WHY : Renders racks, robot paths, request/yield markers, collisions, and pedestrian trails for one trial

    HOW : Draws static obstacles, per-robot start/goal/trajectory/signal markers, and pedestrian trails onto ax

    RETURNS : None
    """
    # Step 1. Draw warehouse rack obstacles
    _draw_static_layer(ax, trial_data.get("obstacles", []), facecolor="#374151", edgecolor="#1f2937")

    # Step 2. Plot robot trajectories, request/yield points, and collision markers
    ped_tracks = {}
    for idx, (rid, rdata) in enumerate(trial_data.get("robots", {}).items()):
        col = ROBOT_COLORS[idx % len(ROBOT_COLORS)]
        sx, sy = rdata["start"]
        gx, gy = rdata["goal"]
        ax.scatter([sx], [sy], c=col, marker="o", s=22 if compact else 70, zorder=5)
        ax.scatter([gx], [gy], c=col, marker="*", s=36 if compact else 110, edgecolors="black", zorder=5)

        steps = rdata.get("trace", [])
        if steps:
            rx = [s["x"] for s in steps]
            ry = [s["y"] for s in steps]
            ax.plot(rx, ry, c=col, lw=1.2 if compact else 2.0, label=rid, zorder=4)

            req_x = [s["x"] for s in steps if s.get("signal") == "REQUESTING"]
            req_y = [s["y"] for s in steps if s.get("signal") == "REQUESTING"]
            if req_x:
                ax.scatter(req_x, req_y, c="#f59e0b", marker="s", s=7 if compact else 18, alpha=0.75, zorder=5)

            yld_x = [s["x"] for s in steps if s.get("signal") == "YIELDING"]
            yld_y = [s["y"] for s in steps if s.get("signal") == "YIELDING"]
            if yld_x:
                ax.scatter(yld_x, yld_y, c="#dc2626", marker="o", s=11 if compact else 28, alpha=0.9, zorder=6)

            if rdata.get("failure_reason") == "collision":
                ax.scatter([rx[-1]], [ry[-1]], c="red", marker="x", s=40 if compact else 100, zorder=6)
            _collect_ped_tracks(steps, ped_tracks)

    # Step 3. Draw pedestrian trails and apply axes bounds and labels
    _draw_ped_tracks(ax, ped_tracks, compact=compact, color="dimgray")
    _setup_half_axes(ax)

    if compact:
        tag = "OK" if trial_data.get("multi_robot_success") else "X"
        ax.set_title(f"T{trial_data['trial']:02d} [{tag}]", fontsize=6.5)
        ax.tick_params(labelsize=5)
    else:
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.legend(loc="best", fontsize=8)

# 07.2 PLOT MULTI-ROBOT TRIAL GRID - - -
def plot_multi_robot_grid(n_robots, trials_list, out_file, cols=6):
    """
    WHY : Arranges all multi-robot trial plots for a given team size into a grid PNG

    HOW : Filters trials_list by n_robots, creates rows x cols subplots, and draws each trial

    RETURNS : Saved output file path, or None if no trials match n_robots
    """
    sc_trials = [t for t in trials_list if int(t.get("num_robots", 0)) == int(n_robots)]

    # WATCH : Return None when no trials match n_robots
    if not sc_trials:
        return None

    n = len(sc_trials)
    rows = max(1, int(math.ceil(n / float(cols))))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    axes_arr = np.atleast_2d(axes)

    for idx in range(rows * cols):
        r_i, c_i = divmod(idx, cols)
        ax = axes_arr[r_i, c_i]
        if idx < n:
            _draw_multi_robot_trial(ax, sc_trials[idx], compact=True)
        else:
            ax.axis("off")

    fig.suptitle(f"Level 4 {ROBOT_PREFIX} Multi-Robot | {n_robots} robots | A*/RRT + MDWB + signaling", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file

# 07.3 PLOT SIGNALING TIMELINE GRID - - -
def plot_multi_robot_signal_timeline(n_robots, trials_list, out_file, cols=3):
    """
    WHY : Visualizes per-robot signaling states and yield targets over time across trials

    HOW : Plots horizontal state bars (MOVING, REQUESTING, YIELDING) and yield-target markers per robot in a subplot grid

    RETURNS : Saved output file path, or None if no trials match n_robots
    """
    sc_trials = [t for t in trials_list if int(t.get("num_robots", 0)) == int(n_robots)]

    # WATCH : Return None when no trials match n_robots
    if not sc_trials:
        return None

    sig_colors = {"MOVING": "#2b8cbe", "REQUESTING": "#feb24c", "YIELDING": "#de2d26"}
    n = len(sc_trials)
    rows = max(1, int(math.ceil(n / float(cols))))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.5, rows * 2.8))
    axes_arr = np.atleast_2d(axes)

    for idx in range(rows * cols):
        r_i, c_i = divmod(idx, cols)
        ax = axes_arr[r_i, c_i]
        if idx >= n:
            ax.axis("off")
            continue

        tr = sc_trials[idx]
        robots = list(tr.get("robots", {}).keys())
        for r_idx, rid in enumerate(robots):
            trace = tr["robots"][rid].get("trace", [])
            for i, pt in enumerate(trace):
                t0 = pt["t"]
                t1 = trace[i + 1]["t"] if i + 1 < len(trace) else t0 + 0.1
                sig = pt.get("signal", "MOVING")
                yld = pt.get("yielding_to")
                ax.barh(r_idx, max(t1 - t0, 0.02), left=t0, height=0.45, color=sig_colors.get(sig, "#999999"))
                if yld and (i == 0 or trace[i - 1].get("yielding_to") != yld or trace[i - 1].get("signal") != sig):
                    ax.plot(t0, r_idx + 0.28, marker="v", color="black", markersize=4)
                    ax.text(t0, r_idx + 0.34, f"->{yld.replace(ROBOT_PREFIX + '-', 'K')}", fontsize=6.5, ha="center", va="bottom")

        ax.set_yticks(range(len(robots)))
        ax.set_yticklabels([r.replace(ROBOT_PREFIX + "-", "K") for r in robots], fontsize=7.5)
        ax.set_ylim(-0.5, max(len(robots) - 0.2, 1.5))
        ax.set_xlabel("Time (s)", fontsize=7.5)
        ax.tick_params(labelsize=7)
        tag = "PASS" if tr.get("multi_robot_success") else "FAIL"
        ax.set_title(f"T{tr['trial']:02d} [{tag}]", fontsize=8.5)
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(f"Level 4 {ROBOT_PREFIX} Signaling Timeline | {n_robots} robots", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file

# 07.4 FORMAT CELL VALUES FOR EXCEL - - -
def _excel_value(v):
    """
    WHY : Converts Python sequences and NumPy scalars into Excel-compatible cell values

    HOW : Joins list/tuple elements with commas and casts NumPy ints/floats to native Python types

    RETURNS : Excel-safe scalar or string value
    """
    if isinstance(v, (list, tuple)):
        return ", ".join(f"{float(x):.3f}" for x in v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v

# 07.5 WRITE TABBED MULTI-ROBOT WORKBOOK - - -
def _write_multi_robot_workbook(xlsx_path, all_rows, rows_by_team):
    """
    WHY : Exports combined and per-team-size multi-robot rows to an Excel workbook with CSV fallback

    HOW : Uses openpyxl to create All_Trials and per-team tabs, or falls back to _write_csv if openpyxl is missing

    RETURNS : Path to written workbook or fallback CSV
    """
    try:
        import openpyxl
    except ImportError:
        # WATCH : Fall back to CSV output when openpyxl is not installed
        fallback_csv = xlsx_path.with_suffix(".csv")
        _write_csv(fallback_csv, all_rows)
        return fallback_csv

    wb = openpyxl.Workbook()
    default_ws = wb.active
    tabs = [("All_Trials", all_rows)] + [(f"Robots_{str(team_key).replace('robots', '')}", rows_by_team.get(team_key, [])) for team_key in rows_by_team]

    for idx, (sheet_name, s_rows) in enumerate(tabs):
        ws = default_ws if idx == 0 else wb.create_sheet(title=sheet_name[:31])
        ws.title = sheet_name[:31]
        if not s_rows:
            continue
        headers = list(s_rows[0].keys())
        ws.append(headers)
        for r in s_rows:
            ws.append([_excel_value(r.get(h)) for h in headers])

    wb.save(xlsx_path)
    return xlsx_path

# 08. CLI ENTRYPOINT - - - -

# 08.1 RUN MULTI-ROBOT BENCHMARK CLI - - -
def main():
    """
    WHY : Parses CLI arguments, executes Level 4 multi-robot trials across team sizes, and saves outputs

    HOW : Samples multi-robot scenarios, runs jobs sequentially or via fork pool, renders grids/timelines, writes XLSX/JSON, and reports stats

    RETURNS : None
    """
    # Step 1. Parse command-line arguments and initialize output directory and grid
    parser = argparse.ArgumentParser(description="Level 4 multi-robot A*/RRT + MDWB runner.")
    parser.add_argument("--num-robots", nargs="+", type=int, default=[2], help="Active robots per trial (several values sweep team size)")
    parser.add_argument("--planner", choices=["AStar", "RRT"], default="AStar", help="Global planner paired with MDWB")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--max-time", type=float, default=120.0)
    parser.add_argument("--w-risk", type=float, default=25.0)
    parser.add_argument("--replan-budget-s", type=float, default=2.0)
    parser.add_argument("--yield-timeout-s", type=float, default=4.5)
    parser.add_argument("--request-timeout-s", type=float, default=None)
    parser.add_argument("--evade-buffer-m", type=float, default=0.70)
    parser.add_argument("--gz-world", default=None)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--no-traces", action="store_true")
    parser.add_argument("--grid-cols", type=int, default=6)
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes (independent trials)")
    args = parser.parse_args()

    record_trace = not args.no_traces
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = build_warehouse_grid()

    # Step 2. Sample scenarios and queue trial jobs across team sizes and trials
    jobs = []
    for n_robots in args.num_robots:
        for t_idx in range(1, args.trials + 1):
            trial_rng = random.Random(args.seed * 7919 + t_idx * 104729 + int(n_robots))
            sc_bundle = sample_multi_robot_scenario(trial_rng, grid, num_robots=int(n_robots))
            trial_kwargs = {"num_robots": int(n_robots), "max_time": args.max_time, "w_risk": args.w_risk, "replan_time_budget_s": args.replan_budget_s, "yield_timeout_s": args.yield_timeout_s, "request_timeout_s": args.request_timeout_s, "evade_buffer_m": args.evade_buffer_m, "gz_world": args.gz_world, "record_trace": record_trace, "obs_seed": args.seed + t_idx * 31 + zlib.crc32(f"{n_robots}|{args.planner}".encode("utf-8")) % 10000, "planner_name": args.planner}
            jobs.append((int(n_robots), t_idx, sc_bundle, grid, trial_kwargs))

    # Step 3. Run multi-robot trial jobs sequentially or in parallel worker processes
    if args.workers > 1:
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(processes=args.workers) as pool:
            trial_results = list(pool.imap(_run_trial_job, jobs, chunksize=1))
    else:
        trial_results = [_run_trial_job(job) for job in jobs]

    # Step 4. Flatten per-robot rows, generate plots per team size, and log team metrics
    robot_rows = []
    rows_by_size = {}
    trial_summaries = []
    grid_files = []

    for n_robots in args.num_robots:
        n_robots = int(n_robots)
        size_trials = [t for t in trial_results if int(t["num_robots"]) == n_robots]
        size_rows = []

        for t_entry in size_trials:
            t_idx = t_entry["trial"]
            out = t_entry
            trial_summaries.append(t_entry)

            for rid, rdata in out["robots"].items():
                flat_r = {k: v for k, v in rdata.items() if k != "trace"}
                row = {"num_robots": n_robots, "trial": t_idx, "robot_id": rid, "planner": args.planner, "controller": "MDWB", "multi_robot_success": out["multi_robot_success"], "makespan_s": out["makespan_s"], **flat_r}
                robot_rows.append(row)
                size_rows.append(row)

        rows_by_size[f"{n_robots}robots"] = size_rows

        if record_trace:
            g_path = plot_multi_robot_grid(n_robots, size_trials, out_dir / f"level4_multi_robot_grid_{n_robots}robots.png", cols=args.grid_cols)
            if g_path:
                grid_files.append(Path(g_path))
            tl_path = plot_multi_robot_signal_timeline(n_robots, size_trials, out_dir / f"level4_multi_robot_signals_{n_robots}robots.png")
            if tl_path:
                grid_files.append(Path(tl_path))

        n_ok = sum(1 for t in size_trials if t["multi_robot_success"])
        rate = 100.0 * n_ok / max(len(size_trials), 1)
        makespan = float(np.mean([t["makespan_s"] for t in size_trials])) if size_trials else 0.0
        print(f"[LEVEL 4 MULTI-ROBOT | {n_robots} ROBOTS | {args.planner}+MDWB] success={rate:.1f}% ({len(size_trials)} trials) mean_makespan={makespan:.1f}s")

    # Step 5. Export workbook, JSON results, plot paths, and multi-robot statistics
    workbook_path = _write_multi_robot_workbook(out_dir / "level4_multi_robot_results.xlsx", robot_rows, rows_by_size)
    with open(out_dir / "level4_multi_robot_results.json", "w", encoding="utf-8") as f:
        json.dump({"metadata": vars(args), "trials": trial_summaries, "rows": robot_rows}, f, indent=2)

    print(f"[SAVED] Tabbed results: {workbook_path}")
    for gf in grid_files:
        print(f"[SAVED] Grid plot: {gf.resolve()}")

    report_multi_robot_stats(robot_rows, out_dir)

# 08.2 SCRIPT EXECUTION GUARD - - -
if __name__ == "__main__":
    main()