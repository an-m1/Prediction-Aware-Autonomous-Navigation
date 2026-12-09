"""
MDWB ::: MARKOV OCCUPANCY PREDICTION AND RISK-AWARE LOCAL PLANNER

=================================

# WHY :
# Predicts future pedestrian occupancy around the robot and extends DWB local control with risk and space-time yielding.

# HOW :
# 1. Builds a 9-mode Markov transition model over a robot-centered grid
# 2. Updates pedestrian beliefs from observations and propagates multi-step heatmaps
# 3. Dilates occupancy grids by collision margin and evaluates rollout risk/conflicts
# 4. Selects velocity commands with yield, squeeze, and escape fallback behavior

# OUTPUT :
# Multi-step occupancy heatmaps and (v, omega, info) local control commands
"""

# 01. LIBRARY IMPORTS - - - -

# WHY : Tools used for grid prediction, array math, and base DWB control

import math  # Geometric and rounding helpers
import numpy as np  # Array math and grid operations

try:
    from scipy.ndimage import grey_dilation  # Fast morphological max-filter
except ImportError:
    # WATCH : Fall back to NumPy dilation if SciPy is not installed
    grey_dilation = None

from dwb import DWBLocalPlanner  # Base reactive DWB local controller

# 02. MOTION MODES AND CONSTANTS - - - -

# WHY : Defines discrete pedestrian motion primitives for Markov belief propagation
# HOW : Eight compass movement directions plus one stationary stop state
MOTION_MODES = [(1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (-1.0, 1.0), (-1.0, 0.0), (-1.0, -1.0), (0.0, -1.0), (1.0, -1.0), (0.0, 0.0)]

# WHY : Normalized direction vectors for velocity-alignment likelihoods
# HOW : Divides each non-zero mode vector by its Euclidean norm
_MOTION_DIRS = np.array([[dx / math.hypot(dx, dy), dy / math.hypot(dx, dy)] if (dx or dy) else [0.0, 0.0] for dx, dy in MOTION_MODES], dtype=float)

# WHY : Unnormalized grid step offsets for per-mode belief advection
# HOW : Preserves raw (dx, dy) signs and diagonal magnitudes
_MODE_DELTA = np.array([[float(dx), float(dy)] for dx, dy in MOTION_MODES], dtype=float)

# 03. TRANSITION MATRIX BUILDER - - - -

# 03.1 BUILD DEFAULT MARKOV TRANSITION MATRIX - - -
def build_default_transition_matrix(p_continue=0.70, p_turn_each=0.10, p_stop=0.10):
    """
    WHY : Constructs the 9x9 Markov transition matrix across pedestrian motion modes

    HOW : Assigns continue, left/right turn, and stop probabilities for moving modes, plus stay/resume probabilities for stop

    RETURNS : Row-normalized 9x9 transition matrix T
    """
    # Step 1. Initialize mode indices and transition matrix
    n_modes = len(MOTION_MODES)
    move_indices = list(range(8))
    stop_idx = 8
    T = np.zeros((n_modes, n_modes), dtype=float)

    # Step 2. Populate transitions from active movement modes
    for m in move_indices:
        left_idx = move_indices[(m + 1) % 8]
        right_idx = move_indices[(m - 1) % 8]
        T[m, m] += p_continue
        T[m, left_idx] += p_turn_each
        T[m, right_idx] += p_turn_each
        T[m, stop_idx] += p_stop

    # Step 3. Populate transitions from the stationary stop mode
    T[stop_idx, stop_idx] = 0.60
    for m in move_indices:
        T[stop_idx, m] = 0.40 / len(move_indices)

    # Step 4. Normalize each row so transition probabilities sum to 1
    row_sums = T.sum(axis=1, keepdims=True)
    return T / np.maximum(row_sums, 1e-12)

# 04. MARKOV OCCUPANCY PREDICTOR - - - -

# 04.1 INITIALIZE AND CONFIGURE PREDICTOR - - -
class MarkovOccupancyPredictor:
    """
    WHY : Forecasts multi-step pedestrian collision probability over a robot-centered local grid

    HOW : Tracks pedestrian beliefs across 9 motion modes, propagates along T, and dilates heatmaps by occupancy_margin_m

    RETURNS : Heatmaps representing collision probability if the robot occupies a cell
    """

    def __init__(self, grid_res=0.25, window_size_m=8.0, dt=0.1, horizon_s=3.0, speed_mps=0.8, pos_sigma_m=0.35, transition_matrix=None, occupancy_margin_m=0.45, max_missed_steps=5):
        """
        WHY : Sets up grid dimensions, horizon length, transition model, and dilation footprint

        HOW : Precomputes disc dilation offsets and local grid coordinate offsets for fast updates

        RETURNS : None
        """
        # Step 1. Store grid resolution, local window, and prediction horizon settings
        self.grid_res = float(grid_res)
        self.window_size_m = float(window_size_m)
        self.half_window = 0.5 * self.window_size_m
        self.n_cells = int(round(self.window_size_m / self.grid_res))
        self.dt = float(dt)
        self.horizon_steps = max(1, int(round(horizon_s / self.dt)))
        self.speed_mps = float(speed_mps)
        self.pos_sigma_m = float(pos_sigma_m)
        self.T = (build_default_transition_matrix() if transition_matrix is None else np.asarray(transition_matrix, dtype=float))

        # Step 2. Build disc dilation mask to account for robot/pedestrian radius overlap
        self.occupancy_margin_m = float(occupancy_margin_m)
        self._dilate_radius = int(math.ceil(self.occupancy_margin_m / self.grid_res))
        self._dilate_offsets = self._build_disc_offsets(self._dilate_radius)
        self._dilate_footprint = np.zeros((2 * self._dilate_radius + 1, 2 * self._dilate_radius + 1), dtype=bool)
        for _dy, _dx in self._dilate_offsets:
            self._dilate_footprint[_dy + self._dilate_radius, _dx + self._dilate_radius] = True

        # Step 3. Precompute transposed transition block and cell center offsets
        self._T_block = np.ascontiguousarray(self.T.T)
        _yy, _xx = np.indices((self.n_cells, self.n_cells), dtype=float)
        self._cell_off_x = (_xx + 0.5) * self.grid_res
        self._cell_off_y = (_yy + 0.5) * self.grid_res

        # Step 4. Initialize track storage and fractional advection remainder buffer
        self.max_missed_steps = int(max_missed_steps)
        self._shift_buffer = None
        self.tracks = {}
        self._last_robot_xy = (0.0, 0.0)

    # 04.2 BUILD DISC OFFSETS - - -
    @staticmethod
    def _build_disc_offsets(radius_cells):
        """
        WHY : Generates integer grid offsets inside a circular disc for footprint dilation

        HOW : Collects (dy, dx) pairs within radius_cells squared

        RETURNS : List of (dy, dx) offset tuples
        """
        offsets = []
        for dy in range(-radius_cells, radius_cells + 1):
            for dx in range(-radius_cells, radius_cells + 1):
                if dx * dx + dy * dy <= radius_cells * radius_cells:
                    offsets.append((dy, dx))
        return offsets

    # 04.3 DILATE SINGLE OCCUPANCY GRID - - -
    def _dilate(self, occ):
        """
        WHY : Expands a single occupancy grid by the collision footprint radius

        HOW : Uses SciPy grey_dilation when available or delegates to _dilate_stack

        RETURNS : Dilated 2D occupancy array
        """
        # WATCH : Return unmodified grid if dilation radius produces no offsets
        if not self._dilate_offsets:
            return occ
        if grey_dilation is not None:
            return grey_dilation(occ, footprint=self._dilate_footprint, mode="constant", cval=-np.inf)
        return self._dilate_stack(occ[None, :, :])[0]

    # 04.4 DILATE STACK OF OCCUPANCY GRIDS - - -
    def _dilate_stack(self, occ):
        """
        WHY : Dilates occupancy grids across all tracked pedestrians in a single pass

        HOW : Applies 3D grey_dilation if available or shifts/takes elementwise max across disc offsets

        RETURNS : Dilated (track, y, x) occupancy stack
        """
        # WATCH : Return unmodified stack if no dilation offsets exist
        if not self._dilate_offsets:
            return occ

        stacked = np.ascontiguousarray(np.transpose(occ, (1, 2, 0)))
        if grey_dilation is not None:
            footprint = self._dilate_footprint[:, :, None]
            out = grey_dilation(stacked, footprint=footprint, mode="constant", cval=-np.inf)
            return np.ascontiguousarray(np.transpose(out, (2, 0, 1)))

        # Step 1. Manual max-filter fallback across all disc offsets
        n = occ.shape[1]
        out = np.full_like(occ, -np.inf)
        for dy, dx in self._dilate_offsets:
            ys0, ys1 = max(0, -dy), min(n, n - dy)
            xs0, xs1 = max(0, -dx), min(n, n - dx)
            if ys1 > ys0 and xs1 > xs0:
                out[:, ys0:ys1, xs0:xs1] = np.maximum(out[:, ys0:ys1, xs0:xs1], occ[:, ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx])
        return out

    # 04.5 WORLD TO LOCAL GRID INDICES - - -
    def _world_to_local_idx(self, x, y, robot_x, robot_y):
        """
        WHY : Maps world coordinates into integer cell indices of the robot-centered window

        HOW : Offsets world coordinates by the lower-left window bound and divides by grid_res

        RETURNS : Tuple (gx, gy) of local grid indices
        """
        gx = int(math.floor((x - (robot_x - self.half_window)) / self.grid_res))
        gy = int(math.floor((y - (robot_y - self.half_window)) / self.grid_res))
        return gx, gy

    # 04.6 INITIALIZE PEDESTRIAN BELIEF - - -
    def _init_belief(self, ped_x, ped_y, vx, vy, robot_x, robot_y):
        """
        WHY : Initializes a normalized mode-by-space belief distribution around a new detection

        HOW : Biases motion modes toward observed velocity and seeds a small Gaussian neighborhood

        RETURNS : Belief array of shape (n_modes, n_cells, n_cells)
        """
        # Step 1. Allocate belief grid and locate detection inside local window
        belief = np.zeros((len(MOTION_MODES), self.n_cells, self.n_cells), dtype=float)
        gx, gy = self._world_to_local_idx(ped_x, ped_y, robot_x, robot_y)

        # WATCH : Only populate belief if detection falls inside the local prediction window
        if 0 <= gx < self.n_cells and 0 <= gy < self.n_cells:
            speed = math.hypot(vx, vy)
            if speed > 1e-3:
                vel_dir = np.array([vx / speed, vy / speed])
                mode_scores = np.maximum(0.1, _MOTION_DIRS @ vel_dir)
            else:
                mode_scores = np.array([0.05] * 8 + [0.69])
            mode_probs = mode_scores / np.sum(mode_scores)

            # Step 2. Seed a 3x3 local neighborhood rather than a single spike cell
            sig = self.pos_sigma_m / self.grid_res
            for ddy in (-1, 0, 1):
                for ddx in (-1, 0, 1):
                    gy_i, gx_i = gy + ddy, gx + ddx
                    if 0 <= gy_i < self.n_cells and 0 <= gx_i < self.n_cells:
                        k = math.exp(-0.5 * (ddy * ddy + ddx * ddx) / max(sig * sig, 1e-9))
                        belief[:, gy_i, gx_i] += mode_probs * k

            total = np.sum(belief)
            if total > 0:
                belief /= total
        return belief

    # 04.7 BAYESIAN BELIEF UPDATE - - -
    def _bayes_update(self, belief, obs_x, obs_y, vx, vy, robot_x, robot_y):
        """
        WHY : Updates a pedestrian's belief state using position and velocity observations

        HOW : Multiplies prior belief by spatial Gaussian and directional mode likelihoods and normalizes

        RETURNS : Normalized posterior belief array
        """
        # Step 1. Compute Gaussian spatial likelihood across all grid cells
        cell_x = (robot_x - self.half_window) + self._cell_off_x
        cell_y = (robot_y - self.half_window) + self._cell_off_y
        dist2 = (cell_x - obs_x) ** 2 + (cell_y - obs_y) ** 2
        pos_like = np.exp(-0.5 * dist2 / (self.pos_sigma_m ** 2))

        # Step 2. Compute directional likelihood from observed pedestrian velocity
        speed = math.hypot(vx, vy)
        if speed > 0.05:
            vel_dir = np.array([vx / speed, vy / speed])
            mode_like = np.exp(2.0 * (_MOTION_DIRS @ vel_dir))
        else:
            mode_like = np.array([0.2] * 8 + [2.0])

        # Step 3. Combine prior with likelihoods; re-seed if posterior mass vanishes
        posterior = belief * pos_like[None, :, :] * mode_like[:, None, None]
        total = np.sum(posterior)
        if total <= 1e-12:
            return self._init_belief(obs_x, obs_y, vx, vy, robot_x, robot_y)
        return posterior / total

    # 04.8 PROPAGATE BELIEF STACK ONE STEP - - -
    def _propagate_stack(self, beliefs, rem_xy):
        """
        WHY : Advances a stack of pedestrian beliefs by one prediction step

        HOW : Accumulates fractional cell shifts, advects each mode plane, and applies Markov matrix T

        RETURNS : Tuple (propagated_beliefs, updated_rem_xy)
        """
        # Step 1. Accumulate sub-cell displacement and round to integer grid shifts
        n = self.n_cells
        n_tracks = beliefs.shape[0]
        n_modes = len(MOTION_MODES)
        shifted = np.zeros_like(beliefs)

        step_cells = (self.speed_mps * self.dt) / self.grid_res
        rem_xy += _MODE_DELTA * step_cells
        shifts = np.rint(rem_xy).astype(np.int64)
        rem_xy -= shifts

        # Step 2. Shift mode probability planes (fast path when shifts match across tracks)
        if np.all(shifts == shifts[0:1]):
            for m in range(n_modes):
                shift_x = int(shifts[0, m, 0])
                shift_y = int(shifts[0, m, 1])
                if shift_x == 0 and shift_y == 0:
                    shifted[:, m] = beliefs[:, m]
                    continue
                src_x0 = max(0, -shift_x)
                src_x1 = min(n, n - shift_x)
                dst_x0 = max(0, shift_x)
                dst_x1 = min(n, n + shift_x)
                src_y0 = max(0, -shift_y)
                src_y1 = min(n, n - shift_y)
                dst_y0 = max(0, shift_y)
                dst_y1 = min(n, n + shift_y)
                if src_x1 > src_x0 and src_y1 > src_y0:
                    shifted[:, m, dst_y0:dst_y1, dst_x0:dst_x1] = beliefs[:, m, src_y0:src_y1, src_x0:src_x1]
        else:
            for t in range(n_tracks):
                for m in range(n_modes):
                    shift_x = int(shifts[t, m, 0])
                    shift_y = int(shifts[t, m, 1])
                    if shift_x == 0 and shift_y == 0:
                        shifted[t, m] = beliefs[t, m]
                        continue
                    src_x0 = max(0, -shift_x)
                    src_x1 = min(n, n - shift_x)
                    dst_x0 = max(0, shift_x)
                    dst_x1 = min(n, n + shift_x)
                    src_y0 = max(0, -shift_y)
                    src_y1 = min(n, n - shift_y)
                    dst_y0 = max(0, shift_y)
                    dst_y1 = min(n, n + shift_y)
                    if src_x1 > src_x0 and src_y1 > src_y0:
                        shifted[t, m, dst_y0:dst_y1, dst_x0:dst_x1] = beliefs[t, m, src_y0:src_y1, src_x0:src_x1]

        # Step 3. Mix motion modes with transition matrix T and re-normalize
        n_modes = shifted.shape[1]
        flat = shifted.reshape(n_tracks, n_modes, n * n)
        propagated = np.matmul(self.T[None, :, :], flat).reshape(n_tracks, n_modes, n, n)
        totals = np.sum(propagated, axis=(1, 2, 3), keepdims=True)
        ok = totals > 1e-12
        if ok.all():
            propagated /= totals
        else:
            # WATCH : Preserve prior beliefs for any track whose mass dropped near zero
            propagated = np.where(ok, propagated / np.where(ok, totals, 1.0), beliefs)
        return propagated, rem_xy

    # 04.9 PROPAGATE SINGLE TRACK ONE STEP - - -
    def _propagate_one_step(self, belief, rem_xy=None):
        """
        WHY : Advances a single pedestrian belief by one step using the batched stack logic

        HOW : Wraps belief and rem_xy to length-1 batches and writes back updated remainder

        RETURNS : Propagated single-track belief array
        """
        if rem_xy is None:
            rem_xy = np.zeros((len(MOTION_MODES), 2), dtype=float)
        propagated, shifted_rem = self._propagate_stack(belief[None, :, :, :], rem_xy[None, :, :])
        rem_xy[...] = shifted_rem[0]
        return propagated[0]

    # 04.10 UPDATE TRACKS AND PREDICT HEATMAPS - - -
    def update_and_predict(self, observations, robot_pose, dt=None):
        """
        WHY : Updates active pedestrian tracks and generates multi-step collision probability heatmaps

        HOW : Runs Bayesian updates on observed tracks, open-loop propagation on missed tracks, and horizon rollouts

        RETURNS : List of combined occupancy heatmaps over horizon_steps
        """
        # Step 1. Record robot frame origin and normalize observation list
        step_dt = self.dt if dt is None else float(dt)
        robot_x, robot_y = float(robot_pose[0]), float(robot_pose[1])
        self._last_robot_xy = (robot_x, robot_y)
        obs_list = list(observations or [])

        # Step 2. Update existing tracks or initialize new tracks from current observations
        matched_ids = set()
        for idx, obs in enumerate(obs_list):
            ox, oy = float(obs["x"]), float(obs["y"])
            ped_id = obs.get("id", f"ped_{idx}")

            if ped_id in self.tracks:
                prev = self.tracks[ped_id]
                vx = float(obs.get("vx", (ox - prev["pos"][0]) / max(step_dt, 1e-3)))
                vy = float(obs.get("vy", (oy - prev["pos"][1]) / max(step_dt, 1e-3)))
                prior = self._propagate_one_step(prev["belief"], prev["rem_xy"])
                belief = self._bayes_update(prior, ox, oy, vx, vy, robot_x, robot_y)
                self.tracks[ped_id] = {"pos": np.array([ox, oy]), "vel": np.array([vx, vy]), "belief": belief, "rem_xy": prev["rem_xy"], "missed": 0}
            else:
                vx = float(obs.get("vx", 0.0))
                vy = float(obs.get("vy", 0.0))
                belief = self._init_belief(ox, oy, vx, vy, robot_x, robot_y)
                self.tracks[ped_id] = {"pos": np.array([ox, oy]), "vel": np.array([vx, vy]), "belief": belief, "rem_xy": np.zeros((len(MOTION_MODES), 2), dtype=float), "missed": 0}

            matched_ids.add(ped_id)

        # Step 3. Advance unmatched tracks open-loop and prune stale tracks past max_missed_steps
        for ped_id, track in list(self.tracks.items()):
            if ped_id not in matched_ids:
                track["missed"] = track.get("missed", 0) + 1
                # WATCH : Drop tracks that exceed max_missed_steps without observations
                if track["missed"] > self.max_missed_steps:
                    del self.tracks[ped_id]
                    continue
                track["belief"] = self._propagate_one_step(track["belief"], track["rem_xy"])

        # Step 4. Roll out multi-step heatmaps and combine probabilities across tracks
        heatmaps = []
        if not self.tracks:
            return heatmaps

        pids = list(self.tracks.keys())
        beliefs = np.stack([self.tracks[pid]["belief"] for pid in pids])
        rem_stack = np.stack([np.asarray(self.tracks[pid]["rem_xy"], dtype=float) for pid in pids])

        for _ in range(self.horizon_steps):
            beliefs, rem_stack = self._propagate_stack(beliefs, rem_stack)
            occ = np.clip(np.sum(beliefs, axis=1), 0.0, 1.0)
            occ = self._dilate_stack(occ)
            combined_occ = np.zeros((self.n_cells, self.n_cells), dtype=float)
            for t in range(occ.shape[0]):
                combined_occ = 1.0 - (1.0 - combined_occ) * (1.0 - occ[t])
            heatmaps.append(combined_occ)

        return heatmaps

    # 04.11 QUERY MAXIMUM OCCUPANCY AT COORDINATES - - -
    def query_max_occupancy(self, xs, ys, horizon_idx, heatmaps):
        """
        WHY : Looks up predicted collision probabilities at world query points for a horizon step

        HOW : Converts (xs, ys) into local grid indices and samples the clamped horizon heatmap

        RETURNS : Array of occupancy probabilities matching xs shape
        """
        # WATCH : Return zeros if no heatmaps are available
        if not heatmaps:
            return np.zeros_like(xs, dtype=float)

        safe_l = min(max(0, int(horizon_idx)), len(heatmaps) - 1)
        occ_grid = heatmaps[safe_l]
        robot_x, robot_y = self._last_robot_xy

        gx = np.floor((xs - (robot_x - self.half_window)) / self.grid_res).astype(np.int32)
        gy = np.floor((ys - (robot_y - self.half_window)) / self.grid_res).astype(np.int32)
        in_bounds = (gx >= 0) & (gx < self.n_cells) & (gy >= 0) & (gy < self.n_cells)

        sampled = np.zeros_like(xs, dtype=float)
        valid = np.where(in_bounds)
        sampled[valid] = occ_grid[gy[valid], gx[valid]]
        return sampled

# 05. MARKOV-AWARE DWB LOCAL PLANNER - - - -

# 05.1 INITIALIZE AND CONFIGURE MDWB PLANNER - - -
class MDWBLocalPlanner(DWBLocalPlanner):
    """
    WHY : Extends DWB with Markov risk penalties, space-time conflict checks, and active yielding

    HOW : Evaluates candidate rollouts against static obstacles, predicted occupancy, and future pedestrian paths

    RETURNS : Velocity commands (v, omega) and diagnostic metadata dictionary
    """

    def __init__(self, grid, resolution, origin_x, origin_y, predictor=None, discount_gamma=0.95, w_risk=25.0, max_occ_cutoff=0.35, min_ped_dist=0.20, w_yield=100.0, conflict_horizon_s=1.6, hard_clearance_m=0.06, retreat_speed=0.22, max_hold_steps=25, **kwargs):
        """
        WHY : Initializes base DWB parameters alongside Markov risk, conflict, and yield thresholds

        HOW : Injects w_risk into base kwargs, calls super().__init__, and sets up yield/hold state

        RETURNS : None
        """
        # Step 1. Pass w_risk to base DWB and initialize Markov predictor and thresholds
        kwargs["w_risk"] = float(w_risk)
        super().__init__(grid, resolution, origin_x, origin_y, **kwargs)
        self.predictor = MarkovOccupancyPredictor(occupancy_margin_m=0.5) if predictor is None else predictor
        self.discount_gamma = float(discount_gamma)
        self.max_occ_cutoff = float(max_occ_cutoff)
        self.min_ped_dist = float(min_ped_dist)
        self.w_yield = float(w_yield)
        self.conflict_horizon_s = float(conflict_horizon_s)
        self.hard_clearance_m = float(hard_clearance_m)
        self.retreat_speed = float(retreat_speed)
        self.max_hold_steps = int(max_hold_steps)

        # Step 2. Initialize cached predictions and yield/hold tracking flags
        self._latest_heatmaps = []
        self._latest_ped_obs = []
        self._last_robot_xy = (0.0, 0.0)
        self._hold_steps = 0
        self._yield_active = False

    # 05.2 FORMAT PEDESTRIAN OBSERVATION TABLE - - -
    @staticmethod
    def _ped_table(ped_obs):
        """
        WHY : Converts raw pedestrian observation dictionaries into a uniform numeric table

        HOW : Extracts [x, y, vx, vy, radius] with defaults for optional velocity and radius fields

        RETURNS : Float array of shape (N, 5)
        """
        rows = []
        for obs in ped_obs or []:
            rows.append([float(obs["x"]), float(obs["y"]), float(obs.get("vx", 0.0)), float(obs.get("vy", 0.0)), float(obs.get("radius", 0.25))])
        return np.asarray(rows, dtype=float).reshape(-1, 5)

    # 05.3 COMPUTE THREAT-GATED PEDESTRIAN MARGINS - - -
    def _ped_margins(self, peds, pose):
        """
        WHY : Sets per-pedestrian clearance buffers based on whether the pedestrian is approaching

        HOW : Applies full min_ped_dist margin to closing pedestrians and hard_clearance_m otherwise

        RETURNS : Tuple (margins, threatened) arrays of length N
        """
        n = len(peds)
        margins = np.zeros(n, dtype=float)
        threatened = np.zeros(n, dtype=bool)

        # WATCH : Return empty arrays if no pedestrians are present
        if n == 0:
            return margins, threatened

        rx, ry = float(pose[0]), float(pose[1])
        for i in range(n):
            px, py, pvx, pvy, pr = peds[i]
            ux, uy = rx - px, ry - py
            d = math.hypot(ux, uy)
            if d > 1e-6:
                ux, uy = ux / d, uy / d
            closing = pvx * ux + pvy * uy
            speed = math.hypot(pvx, pvy)
            approaching = (speed >= 0.12) and (closing > 0.05)
            threatened[i] = approaching
            margins[i] = (self.robot_radius + pr + self.min_ped_dist) if approaching else (self.robot_radius + pr + self.hard_clearance_m)
        return margins, threatened

    # 05.4 EVALUATE SPACE-TIME ROLLOUT CONFLICTS - - -
    def _conflict(self, xs, ys, peds, dt, margins=None):
        """
        WHY : Checks candidate trajectories against predicted future pedestrian positions over time

        HOW : Computes candidate-to-pedestrian distances at each rollout step and scores discounted margin violations

        RETURNS : Tuple (hard_conflict, conflict_cost, min_distance) per candidate trajectory
        """
        n_cand, n_steps = xs.shape
        hard = np.zeros(n_cand, dtype=bool)
        cost = np.zeros(n_cand, dtype=float)
        min_d = np.full(n_cand, np.inf, dtype=float)

        # WATCH : Skip conflict evaluation when rollouts or pedestrians are empty
        if n_cand == 0 or n_steps == 0 or len(peds) == 0:
            return hard, cost, min_d

        if margins is None:
            margins = np.array([self.robot_radius + p[4] + self.min_ped_dist for p in peds])
        margins = np.asarray(margins, dtype=float)

        t = (np.arange(n_steps, dtype=float) + 1.0) * dt
        px = peds[:, 0][:, None] + peds[:, 2][:, None] * t[None, :]
        py = peds[:, 1][:, None] + peds[:, 3][:, None] * t[None, :]
        d = np.hypot(xs[:, None, :] - px[None, :, :], ys[:, None, :] - py[None, :, :])

        min_d = np.minimum(min_d, np.min(d, axis=(1, 2)))
        hard |= np.any(d < margins[None, :, None], axis=(1, 2))
        urgency = (self.discount_gamma ** np.arange(1, n_steps + 1)).astype(float)
        ratio = np.clip((margins[None, :, None] - d) / np.maximum(margins[None, :, None], 1e-6), 0.0, 1.0)
        cost += np.sum(ratio * urgency[None, None, :], axis=(1, 2))
        return hard, cost, min_d

    # 05.5 CHECK IF ROBOT POSE LIES IN PEDESTRIAN PATH - - -
    def _robot_in_ped_path(self, pose, peds, horizon_s=2.5, dt=0.15):
        """
        WHY : Detects whether staying at the current pose puts the robot in a pedestrian's future path

        HOW : Projects each pedestrian forward and checks clearance against the robot's current position

        RETURNS : Tuple (is_in_path, earliest_hit_time)
        """
        # WATCH : Current position cannot be in a pedestrian path if there are no pedestrians
        if len(peds) == 0:
            return False, float("inf")

        x, y = float(pose[0]), float(pose[1])
        steps = max(1, int(round(horizon_s / dt)))
        worst_t = float("inf")
        inside = False

        for ped in peds:
            px, py, pvx, pvy, pr = ped
            need = self.robot_radius + pr + 0.20
            for i in range(1, steps + 1):
                t = i * dt
                d = math.hypot((px + pvx * t) - x, (py + pvy * t) - y)
                if d < need:
                    inside = True
                    worst_t = min(worst_t, t)
                    break
        return inside, worst_t

    # 05.6 COMPUTE MARKOV RISK AND OCCUPANCY CUTOFF - - -
    def _compute_markov_risk_and_cutoff(self, xs, ys, heatmaps):
        """
        WHY : Computes discounted Markov risk and flags rollouts exceeding max_occ_cutoff

        HOW : Samples center and cardinal footprint points across horizon heatmaps along each trajectory

        RETURNS : Tuple (risk_cost, unsafe_mask) per candidate trajectory
        """
        num_cand, n_steps = xs.shape
        risk = np.zeros(num_cand, dtype=float)
        unsafe = np.zeros(num_cand, dtype=bool)

        # WATCH : Return zero risk and safe mask if trajectories or heatmaps are empty
        if num_cand == 0 or n_steps == 0 or not heatmaps:
            return risk, unsafe

        robot_x, robot_y = self._last_robot_xy
        half_w = self.predictor.half_window
        g_res = self.predictor.grid_res
        n_cells = self.predictor.n_cells
        pred_dt = max(self.predictor.dt, 1e-6)
        n_hm = len(heatmaps)

        r_fp = self.robot_radius
        fp_offsets = np.array([(0.0, 0.0), (r_fp, 0.0), (-r_fp, 0.0), (0.0, r_fp), (0.0, -r_fp)], dtype=float)
        x0 = robot_x - half_w
        y0 = robot_y - half_w

        for i in range(n_steps):
            t_i = (i + 1) * self.sim_granularity
            l_i = min(max(0, int(round(t_i / pred_dt)) - 1), n_hm - 1)
            occ_grid = heatmaps[l_i]

            px = xs[:, i][:, None] + fp_offsets[None, :, 0]
            py = ys[:, i][:, None] + fp_offsets[None, :, 1]
            gx = np.floor((px - x0) / g_res).astype(np.int32)
            gy = np.floor((py - y0) / g_res).astype(np.int32)
            valid = (gx >= 0) & (gx < n_cells) & (gy >= 0) & (gy < n_cells)
            vals = np.where(valid, occ_grid[np.clip(gy, 0, n_cells - 1), np.clip(gx, 0, n_cells - 1)], 0.0)
            cell_max_occ = np.max(vals, axis=1)

            if self.max_occ_cutoff < 1.0:
                unsafe |= (cell_max_occ > self.max_occ_cutoff)

            if self.w_risk > 0.0:
                risk += (self.discount_gamma ** (i + 1)) * cell_max_occ

        return risk, unsafe

    # 05.7 COMPUTE VELOCITY COMMANDS - - -
    def compute_velocity_commands(self, current_pose, current_vel, global_path, dt=0.1, last_waypoint_idx=0, pedestrian_observations=None):
        """
        WHY : Selects safe, low-cost velocity commands in dynamic environments with pedestrians

        HOW : Rolls out candidate (v, w) pairs, filters static/space-time/occupancy conflicts, handles holds/escapes, and scores valid rollouts

        RETURNS : Tuple (v, omega, info_dict)
        """
        # Step 1. Unpack current pose/velocity and refresh pedestrian predictions when new observations arrive
        x, y, th = current_pose
        curr_v, curr_w = current_vel
        self._last_robot_xy = (float(x), float(y))

        if pedestrian_observations is not None:
            self._latest_ped_obs = list(pedestrian_observations)
            walkers = [o for o in self._latest_ped_obs if not o.get("is_robot")]
            self._latest_heatmaps = self.predictor.update_and_predict(walkers, current_pose, dt=dt)

        peds = self._ped_table(self._latest_ped_obs)

        # Step 2. Delegate to base DWB when Markov risk, cutoffs, yield cost, or pedestrians are absent
        has_cutoffs = (self.max_occ_cutoff < 1.0) or (self.min_ped_dist > 0.0)
        if (self.w_risk <= 0.0 and not has_cutoffs and self.w_yield <= 0.0) or (not self._latest_heatmaps and len(peds) == 0):
            return super().compute_velocity_commands(current_pose, current_vel, global_path, dt=dt, last_waypoint_idx=last_waypoint_idx)

        # Step 3. Check goal arrival and pick local lookahead waypoint along global_path
        goal_x, goal_y = global_path[-1]
        dist_to_goal = math.hypot(goal_x - x, goal_y - y)

        # WATCH : Stop and report goal reached once within goal_tolerance
        if dist_to_goal <= self.goal_tolerance:
            return 0.0, 0.0, {"reached": True, "dist_to_goal": dist_to_goal, "waypoint_idx": len(global_path) - 1}

        v_min, v_max, w_min, w_max = self._compute_dynamic_window(curr_v, curr_w, dt)

        search_start = max(0, last_waypoint_idx - 12)
        search_end = min(len(global_path), search_start + 40)
        path_arr = np.array(global_path[search_start:search_end])
        dists = np.hypot(path_arr[:, 0] - x, path_arr[:, 1] - y)
        closest_idx = search_start + int(np.argmin(dists))

        lookahead_idx = min(len(global_path) - 1, closest_idx + 4)
        target_pt = global_path[lookahead_idx]
        target_heading = math.atan2(target_pt[1] - y, target_pt[0] - x)
        heading_err = abs(math.atan2(math.sin(target_heading - th), math.cos(target_heading - th)))

        # Step 4. Sample candidate velocities (including slow yield speeds) and roll out trajectories
        if self.cruise_speed_mps is not None:
            if heading_err <= 0.35:
                v_cand = np.unique(np.array([0.0, 0.35 * self.cruise_speed_mps, 0.6 * self.cruise_speed_mps, 0.8 * self.cruise_speed_mps, self.cruise_speed_mps]))
            else:
                v_cand = np.array([0.0])
        else:
            effective_v_max = v_max * max(0.1, math.cos(min(heading_err, math.pi / 2)))
            v_cand = np.linspace(v_min, effective_v_max, self.vx_samples)

        w_cand = np.linspace(w_min, w_max, self.vtheta_samples)
        V_grid, W_grid = np.meshgrid(v_cand, w_cand)
        V = V_grid.flatten()
        W = W_grid.flatten()

        def rollout(vs, ws, horizon_s):
            n = max(2, int(round(horizon_s / self.sim_granularity)))
            t_arr = np.arange(1, n + 1) * self.sim_granularity
            ths = th + ws[:, None] * t_arr[None, :]
            xs = x + np.cumsum(vs[:, None] * np.cos(ths) * self.sim_granularity, axis=1)
            ys = y + np.cumsum(vs[:, None] * np.sin(ths) * self.sim_granularity, axis=1)
            return xs, ys, ths

        xs, ys, ths = rollout(V, W, self.sim_time)

        # Step 5. Prune trajectories that exit map bounds or collide with static obstacles
        gxs = ((xs - self.origin_x) / self.res).astype(np.int32)
        gys = ((ys - self.origin_y) / self.res).astype(np.int32)
        out_of_bounds = (gxs < 0) | (gxs >= self.map_w) | (gys < 0) | (gys >= self.map_h)
        safe_gx = np.clip(gxs, 0, self.map_w - 1)
        safe_gy = np.clip(gys, 0, self.map_h - 1)
        collided = np.any(out_of_bounds | self.blocked[safe_gy, safe_gx], axis=1)

        # Step 6. Evaluate Markov occupancy risk and threat-gated space-time conflicts
        all_risk_cost = np.zeros(len(V), dtype=float)
        occ_unsafe = np.zeros(len(V), dtype=bool)
        if self._latest_heatmaps and (self.w_risk > 0.0 or self.max_occ_cutoff < 1.0):
            all_risk_cost, occ_unsafe = self._compute_markov_risk_and_cutoff(xs, ys, self._latest_heatmaps)

        xs_c, ys_c, _ = rollout(V, W, max(self.conflict_horizon_s, self.sim_time))
        margins, threatened = self._ped_margins(peds, current_pose)
        ped_hard, ped_cost, ped_min_d = self._conflict(xs_c, ys_c, peds, self.sim_granularity, margins)

        # Step 7. Select valid rollouts, relaxing occupancy cutoff or tightening clearance if needed
        valid_idx = np.where(~(collided | occ_unsafe | ped_hard))[0]
        if len(valid_idx) == 0 and np.any(occ_unsafe) and np.any(~(collided | ped_hard)):
            valid_idx = np.where(~(collided | ped_hard))[0]
        squeeze = False

        if len(valid_idx) == 0 and len(peds) > 0:
            hard_margins = np.array([self.robot_radius + p[4] + self.hard_clearance_m for p in peds])
            ped_hard2, ped_cost, ped_min_d = self._conflict(xs_c, ys_c, peds, self.sim_granularity, hard_margins)
            valid_idx = np.where(~(collided | occ_unsafe | ped_hard2))[0]
            squeeze = len(valid_idx) > 0

        self._yield_active = bool(len(valid_idx) < len(V))

        # Step 8. Handle fallback hold/escape behavior when no forward rollout passes
        if len(valid_idx) == 0:
            in_path, t_hit = self._robot_in_ped_path(current_pose, peds)
            # WATCH : Rotate in place toward target if every rollout hits static obstacles
            if not np.any(~collided):
                err = math.atan2(target_pt[1] - y, target_pt[0] - x) - th
                err = math.atan2(math.sin(err), math.cos(err))
                cmd_w = float(np.clip(err * 1.5, self.min_vel_theta, self.max_vel_theta))
                return 0.0, cmd_w, {"reached": False, "dist_to_goal": dist_to_goal, "waypoint_idx": closest_idx}

            must_escape = (not bool(np.any(threatened))) or in_path or self._hold_steps >= self.max_hold_steps
            if must_escape:
                esc_v = np.array([0.0, -self.retreat_speed, 0.5 * self.cruise_speed_mps if self.cruise_speed_mps else 0.25])
                esc_w = np.linspace(-self.max_vel_theta, self.max_vel_theta, 11)
                EV, EW = np.meshgrid(esc_v, esc_w)
                EV, EW = EV.flatten(), EW.flatten()
                exs, eys, _ = rollout(EV, EW, max(self.conflict_horizon_s, self.sim_time))
                egx = ((exs - self.origin_x) / self.res).astype(np.int32)
                egy = ((eys - self.origin_y) / self.res).astype(np.int32)
                e_ok = ~np.any((egx < 0) | (egx >= self.map_w) | (egy < 0) | (egy >= self.map_h) | self.blocked[np.clip(egy, 0, self.map_h - 1), np.clip(egx, 0, self.map_w - 1)], axis=1)
                _, e_cost, e_min_d = self._conflict(exs, eys, peds, self.sim_granularity)
                self._hold_steps += 1
                if np.any(e_ok):
                    k = np.where(e_ok)[0]
                    score = e_min_d[k] - 0.3 * e_cost[k]
                    best = int(k[int(np.argmax(score))])
                    return float(EV[best]), float(EW[best]), {"reached": False, "dist_to_goal": dist_to_goal, "waypoint_idx": closest_idx, "yield_escape": True, "ped_cutoff_hold": False, "markov_risk": float(np.min(all_risk_cost))}
                return 0.0, 0.0, {"reached": False, "dist_to_goal": dist_to_goal, "waypoint_idx": closest_idx, "yield_escape": True, "ped_cutoff_hold": False}

            self._hold_steps += 1
            return 0.0, 0.0, {"reached": False, "dist_to_goal": dist_to_goal, "waypoint_idx": closest_idx, "ped_cutoff_hold": True, "yield_hold": True, "robot_in_ped_path": bool(in_path), "markov_risk": float(np.min(all_risk_cost))}

        # Step 9. Reset hold counter and score valid rollouts with combined DWB + risk + yield costs
        self._hold_steps = 0

        end_x = xs[valid_idx, -1]
        end_y = ys[valid_idx, -1]
        end_th = ths[valid_idx, -1]
        cand_v = V[valid_idx]

        path_dist = np.hypot(target_pt[0] - end_x, target_pt[1] - end_y)
        goal_dist = np.hypot(goal_x - end_x, goal_y - end_y)
        angle_diff = np.abs(np.arctan2(np.sin(end_th - target_heading), np.cos(end_th - target_heading)))
        speed_cost = (self.max_vel_x - cand_v) / max(self.max_vel_x, 1e-3)
        risk_cost = all_risk_cost[valid_idx]
        yield_cost = ped_cost[valid_idx]

        costs = (self.w_path * path_dist + self.w_goal * goal_dist + self.w_align * angle_diff + self.w_speed * speed_cost + self.w_risk * risk_cost + self.w_yield * yield_cost + self.w_clearance * self._clearance_cost(xs[valid_idx], ys[valid_idx]))

        # Step 10. Return lowest-cost command and diagnostic telemetry
        best_local = int(np.argmin(costs))
        best_i = valid_idx[best_local]
        return float(V[best_i]), float(W[best_i]), {"reached": False, "dist_to_goal": dist_to_goal, "waypoint_idx": closest_idx, "markov_risk": float(risk_cost[best_local]), "yield_cost": float(yield_cost[best_local]), "min_ped_dist": float(ped_min_d[best_i]), "yielding": bool(self._yield_active), "squeeze": bool(squeeze), "ped_cutoff_hold": False}