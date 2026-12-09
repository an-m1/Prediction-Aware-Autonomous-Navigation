"""
STAT_UTILS ::: BENCHMARK STATISTICS AND REPORTING

=================================

# WHY :
# Processes benchmark results from different robot navigation configurations and summarizes their performance.

# HOW :
# 1. Collects and organizes benchmark results
# 2. Calculates performance statistics
# 3. Compares configurations using statistical tests
# 4. Evaluates multi-robot performance and risk settings
# 5. Saves results and generates plots

# OUTPUT :
# Statistical summaries, JSON reports, and benchmark plots
"""

# 01. LIBRARY IMPORTS - - - -

# WHY : Tools used throughout the code

import json  # Save statistics as JSON files
import math  # Math calculations
from pathlib import Path  # Handle file and folder paths

import matplotlib.pyplot as plt  # Create benchmark plots
import numpy as np  # Numerical and statistical calculations

# 02. SHARED SETTINGS - - - -

# WHY : Defines the planner/controller combinations being tested
# HOW : Each tuple contains one global planner and one local controller
CONFIGS = [("AStar", "DWB"), ("RRT", "DWB"), ("AStar", "MDWB"), ("RRT", "MDWB")]

# WHY : Names of the performance measurements collected
# HOW : These keys get used when extracting metrics from benchmark results
METRIC_KEYS = ["completion_time_s", "path_length_m", "min_clearance_m", "tracking_error_rms_m", "path_jaggedness_rad", "control_smoothness", "initial_plan_latency_ms", "mean_controller_ms", "mean_brier_score"]

# 03. STATISTICAL HELPER FUNCTIONS - - - -

# 03.1 WILCOXON SIGNED-RANK TEST - - -
def _wilcoxon_two_sided(x, y):
    """
    WHY : Compares two sets of paired benchmark results to check whether their differences are statistically significant

    HOW : Uses SciPy if available; otherwise performs a manual calculation using NumPy and Python math

    RETURNS : A p-value or None if there are too few valid comparisons
    """
    # Step 1. Convert both inputs into numerical arrays
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    # Step 2. Remove pairs containing invalid values
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[mask], y_arr[mask]

    # Step 3. Calculate the difference between each pair
    diffs = x_arr - y_arr

    # Ignore pairs where both values are identical
    nonzero = diffs != 0.0

    # WATCH : At least 5 non-zero pairs required
    if np.count_nonzero(nonzero) < 5:
        return None

    # Step 4. Try using SciPy's built-in Wilcoxon test
    try:
        from scipy.stats import wilcoxon
        _, p_val = wilcoxon(x_arr[nonzero], y_arr[nonzero], alternative="two-sided")
        return float(p_val)

    # Step 5. If SciPy is unavailable, calculate the test manually
    except ImportError:
        # Keep only the non-zero differences
        d = diffs[nonzero]
        n = len(d)

        # Rank differences by their absolute size
        abs_d = np.abs(d)
        order = np.argsort(abs_d)
        ranks = np.empty(n, dtype=float)

        # Step 6. Assign ranks, handling equal-sized differences
        i = 0
        while i < n:
            j = i

            # Find other differences with the same absolute value
            while j + 1 < n and abs_d[order[j + 1]] == abs_d[order[i]]:
                j += 1

            # Give tied differences their average rank
            avg_rank = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_rank
            i = j + 1

        # Step 7. Calculate the Wilcoxon test statistic
        w_stat = float(min(np.sum(ranks[d > 0]), np.sum(ranks[d < 0])))

        # Calculate the expected value and standard deviation
        mu = n * (n + 1) / 4.0
        sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)

        # WATCH : Avoid division by zero when calculating z-score
        if sigma < 1e-12:
            return 1.0

        # Step 8. Convert the test statistic into a z-score
        z = (w_stat - mu) / sigma

        # Convert the z-score into a two-sided p-value
        return float(min(1.0, max(0.0, math.erfc(abs(z) / math.sqrt(2.0)))))

# 03.2 MCNEMAR STATISTICAL TEST - - -
def _mcnemar_p(succ_a, succ_b):
    """
    WHY : Compares the success and failure outcomes of two configurations using paired benchmark trials

    HOW : Counts trials where the configurations disagree; uses SciPy when available or a continuity-corrected approximation otherwise

    RETURNS : A p-value representing difference in success outcomes
    """
    # Step 1. Count trials where A succeeds but B fails
    b = sum(1 for a, b_val in zip(succ_a, succ_b) if bool(a) and not bool(b_val))

    # Count trials where B succeeds but A fails
    c = sum(1 for a, b_val in zip(succ_a, succ_b) if not bool(a) and bool(b_val))

    # Total number of trials where outcomes disagree
    n_disc = b + c

    # WATCH : If both configurations always agree there isn't a difference to test
    if n_disc == 0:
        return 1.0

    # Step 2. Try SciPy's exact binomial test
    try:
        from scipy.stats import binomtest
        return float(binomtest(min(b, c), n=n_disc, p=0.5).pvalue)

    # Step 3. Use a manual approximation if SciPy is unavailable
    except ImportError:
        # Calculate the continuity-corrected chi-square statistic
        chi2 = ((abs(b - c) - 1.0) ** 2) / float(n_disc)

        # Convert the statistic into a two-sided p-value
        return float(min(1.0, max(0.0, math.erfc(math.sqrt(chi2) / math.sqrt(2.0)))))

# 03.3 BOOTSTRAP CONFIDENCE INTERVAL - - -
def _bootstrap_ci_95(diffs, n_boot=2000, seed=12345):
    """
    WHY : Estimates a 95% confidence interval for the mean difference between two sets of paired benchmark results

    HOW : Repeatedly resamples the differences with replacement and computes the 2.5th and 97.5th percentiles of sample means

    RETURNS : Two values representing the lower and upper 95% confidence limits
    """
    # Step 1. Convert differences into a numerical array
    arr = np.asarray(diffs, dtype=float)

    # Remove invalid values
    arr = arr[np.isfinite(arr)]

    # WATCH : At least 2 valid values are needed
    if arr.size < 2:
        return [0.0, 0.0]

    # Step 2. Create a random number generator (seed keeps sampling reproducible)
    rng = np.random.default_rng(seed)

    # Step 3. Generate bootstrap samples and compute each sample mean
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)

    # Step 4. Find the lower and upper 95% confidence limits
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]

# 03.4 HOLM MULTIPLE-COMPARISON ADJUSTMENT - - -
def _holm_adjust(p_values):
    """
    WHY : Adjusts p-values when multiple statistical comparisons are performed

    HOW : Uses the Holm step-down method to control the family-wise error rate

    RETURNS : Adjusted p-values in the same positions as the original list; invalid or missing p-values remain None
    """
    # Step 1. Count the total number of comparisons and prepare output list
    m = len(p_values)
    adjusted = [None] * m

    # Keep only valid, finite p-values with their original indices, sorted ascending
    indexed = [(idx, p) for idx, p in enumerate(p_values) if p is not None and math.isfinite(p)]
    indexed.sort(key=lambda item: item[1])

    # Tracks largest adjusted p-value enforced so far for monotonicity
    running_max = 0.0

    # Step 2. Calculate the step-down adjusted p-value for each comparison
    for rank, (orig_idx, p_val) in enumerate(indexed):
        # Earlier (smaller) p-values get a larger multiplier
        factor = m - rank

        # Clamp adjusted value to [0, 1] and enforce non-decreasing order
        running_max = max(running_max, min(1.0, p_val * factor))
        adjusted[orig_idx] = float(running_max)

    return adjusted

# 04. 2X2 CONFIGURATION STATISTICS - - - -

# 04.1 SUMMARIZE CONFIGURATION PERFORMANCE - - -
def summarize_2x2_stats(rows, alpha=0.05, configs=None):
    """
    WHY : Compares the performance of the four planner/controller combinations across different benchmark scenarios

    HOW :
    1. Groups trials by scenario and configuration
    2. Calculates success rates and performance metrics
    3. Compares success outcomes using McNemar's test
    4. Compares numerical metrics using Wilcoxon tests
    5. Calculates confidence intervals and adjusts p-values

    RETURNS : A dictionary containing configuration statistics and pairwise statistical comparisons
    """
    # Step 1. Select configurations to evaluate and define planned pairwise comparisons
    config_list = CONFIGS if configs is None else list(configs)
    pair_defs = [("AStar+DWB", "RRT+DWB"), ("AStar+MDWB", "RRT+MDWB"), ("AStar+DWB", "AStar+MDWB"), ("RRT+DWB", "RRT+MDWB")]

    # Step 2. Find all benchmark scenarios in the results and initialize summary structure
    scenarios = sorted({r["scenario"] for r in rows})
    summary = {"alpha": alpha, "by_scenario": {}}

    # Step 3. Process each scenario separately
    for sc_mode in scenarios:
        # Keep only trials belonging to the current scenario
        sc_rows = [r for r in rows if r["scenario"] == sc_mode]

        # Organize results by planner+controller key, mapping trial ID -> trial record
        by_cfg = {f"{p}+{c}": {r["trial"]: r for r in sc_rows if r["config"] == f"{p}+{c}"} for p, c in config_list}

        # Step 4. Calculate individual configuration statistics
        cfg_stats = {}
        for cfg_name, trial_map in by_cfg.items():
            t_list = list(trial_map.values())
            succ_list = [r for r in t_list if r.get("success")]

            # Count failure reasons across unsuccessful trials
            failures = {}
            for r in t_list:
                if not r.get("success"):
                    reason = r.get("failure_reason") or "failed"
                    failures[reason] = failures.get(reason, 0) + 1

            # Calculate median and IQR for each metric
            m_dist = {}
            for mk in METRIC_KEYS:
                # WATCH : Use successful trials when available; fall back to all trials if none succeeded
                vals = np.asarray([r.get(mk, 0.0) for r in (succ_list or t_list)], dtype=float)
                m_dist[mk] = {"median": float(np.median(vals)) if vals.size else 0.0, "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)) if vals.size else 0.0}

            cfg_stats[cfg_name] = {"trials": len(t_list), "success_rate": float(np.mean([1.0 if r.get("success") else 0.0 for r in t_list])) if t_list else 0.0, "failure_counts": failures, "metrics": m_dist}

        # Step 5. Compare paired configuration success outcomes with McNemar's test
        mcnemar_raw = []
        mcnemar_entries = []
        for cfg_1, cfg_2 in pair_defs:
            map_1, map_2 = by_cfg[cfg_1], by_cfg[cfg_2]

            # Only compare trials present in both configurations
            common_trials = sorted(set(map_1.keys()) & set(map_2.keys()))
            s1 = [map_1[t].get("success", False) for t in common_trials]
            s2 = [map_2[t].get("success", False) for t in common_trials]

            p_mc = _mcnemar_p(s1, s2)
            mcnemar_raw.append(p_mc)
            mcnemar_entries.append((f"{cfg_1}_vs_{cfg_2}", p_mc))

        # Holm-adjust McNemar p-values across the scenario's comparison family
        mcnemar_holm = _holm_adjust(mcnemar_raw)
        mcnemar_out = {}
        for (label, p_raw), p_adj in zip(mcnemar_entries, mcnemar_holm):
            mcnemar_out[label] = {"p_raw": p_raw, "p_holm": p_adj, "significant": bool(p_adj is not None and p_adj < alpha)}

        # Step 6. Compare numerical performance metrics on jointly successful paired trials
        wilcoxon_out = {}
        for mk in METRIC_KEYS:
            raw_p_list = []
            pair_records = []
            for idx_p, (cfg_1, cfg_2) in enumerate(pair_defs):
                map_1, map_2 = by_cfg[cfg_1], by_cfg[cfg_2]

                # WATCH : Only compare matching trials where BOTH configurations succeeded
                paired_trials = [t for t in sorted(set(map_1.keys()) & set(map_2.keys())) if map_1[t].get("success") and map_2[t].get("success")]
                v1 = [map_1[t].get(mk, 0.0) for t in paired_trials]
                v2 = [map_2[t].get(mk, 0.0) for t in paired_trials]
                diffs = [a - b for a, b in zip(v1, v2)]

                p_w = _wilcoxon_two_sided(v1, v2)
                ci = _bootstrap_ci_95(diffs, seed=12345 + idx_p * 17)
                raw_p_list.append(p_w)
                pair_records.append((f"{cfg_1}_vs_{cfg_2}", {"paired_n": len(paired_trials), "median_diff": float(np.median(diffs)) if diffs else 0.0, "ci_95": ci, "p_raw": p_w}))

            # Holm-adjust Wilcoxon p-values per metric across the 4 pairs
            adj_p_list = _holm_adjust(raw_p_list)
            mk_dict = {}
            for (comp_key, rec), p_adj in zip(pair_records, adj_p_list):
                rec["p_holm"] = p_adj
                rec["significant"] = bool(p_adj is not None and p_adj < alpha)
                mk_dict[comp_key] = rec
            wilcoxon_out[mk] = mk_dict

        # Step 7. Save results for the current scenario
        summary["by_scenario"][sc_mode] = {"configs": cfg_stats, "mcnemar": mcnemar_out, "wilcoxon": wilcoxon_out}

    return summary

# 05. RISK-WEIGHT SWEEP - - - -

# 05.1 SUMMARIZE RISK-WEIGHT RESULTS - - -
def summarize_w_risk_sweep(rows, w_values):
    """
    WHY : Evaluates how different w_risk settings affect MDWB navigation performance

    HOW : Groups trials by risk-weight value and calculates success rates, failures, and performance metrics

    RETURNS : A dictionary containing the results for each risk setting and the best-performing w_risk value
    """
    # Step 1. Collect all tested risk-weight values from arguments and trial rows
    sweep_vals = sorted({float(w) for w in (w_values or [])} | {float(r.get("w_risk", 0.0)) for r in rows})
    out = []

    # Step 2. Process each risk-weight setting
    for w_val in sweep_vals:
        # Use a small float tolerance to match w_risk values reliably
        sub_rows = [r for r in rows if abs(float(r.get("w_risk", 0.0)) - w_val) < 1e-9]

        # WATCH : Skip settings that have no matching trials
        if not sub_rows:
            continue

        succ = [r for r in sub_rows if r.get("success")]

        # Step 3. Compute success/failure counts and metric medians (controller time spans all trials)
        out.append({"w_risk": w_val, "trials": len(sub_rows), "success_rate": 100.0 * len(succ) / len(sub_rows), "collisions": sum(1 for r in sub_rows if r.get("failure_reason") == "collision"), "timeouts": sum(1 for r in sub_rows if r.get("failure_reason") == "timeout"), "median_time_s": float(np.median([r.get("completion_time_s", 0.0) for r in succ])) if succ else 0.0, "median_min_clearance_m": float(np.median([r.get("min_clearance_m", 0.0) for r in succ])) if succ else 0.0, "median_brier": float(np.median([r.get("mean_brier_score", 0.0) for r in succ])) if succ else 0.0, "median_controller_ms": float(np.median([r.get("mean_controller_ms", 0.0) for r in sub_rows]))})

    # Step 4. Select best w_risk by highest success, fewest timeouts/collisions, then fastest completion
    best = sorted(out, key=lambda r: (-r["success_rate"], r["timeouts"], r["collisions"], r["median_time_s"]))[0] if out else None

    return {"rows": out, "best_w_risk": (best["w_risk"] if best else None)}

# 06. RISK WEIGHT SWEEP PLOT - - - -

# 06.1 GENERATE RISK-WEIGHT PERFORMANCE PLOT - - -
def plot_w_risk_sweep(sweep, out_file):
    """
    WHY : Creates a visual comparison of different w_risk settings

    HOW : Generates three plots showing success rate, failure counts, and minimum clearance

    RETURNS : The saved plot file path, or None if there are no results
    """
    # Step 1. Extract sweep rows and check for empty input
    rows = sweep.get("rows", [])

    # WATCH : Nothing to plot if no sweep rows exist
    if not rows:
        return None

    ws = [r["w_risk"] for r in rows]

    # Step 2. Create three side-by-side subplots
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))

    # Plot 1. Success rate
    axes[0].plot(ws, [r["success_rate"] for r in rows], "o-", c="tab:green")
    axes[0].set_ylabel("Success (%)")

    # Plot 2. Failure counts (collisions vs. timeouts)
    axes[1].plot(ws, [r["collisions"] for r in rows], "o-", c="tab:red")
    axes[1].plot(ws, [r["timeouts"] for r in rows], "s--", c="tab:orange")
    axes[1].set_ylabel("Failure count")
    axes[1].legend(["collision", "timeout"], fontsize=8)

    # Plot 3. Median minimum clearance
    axes[2].plot(ws, [r["median_min_clearance_m"] for r in rows], "o-", c="tab:blue")
    axes[2].set_ylabel("Median min clearance (m)")

    # Step 3. Apply shared axis formatting and log scale on w_risk
    for ax in axes:
        ax.set_xlabel("w_risk")
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3)

    # Step 4. Add overall title and adjust layout
    fig.suptitle(f"Level 3 | w_risk sweep (MDWB) | best = {sweep.get('best_w_risk')}", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    # Step 5. Save and close figure
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file

# 07. LEVEL 3 STATISTIC REPORT - - - -

# 07.1 SAVE AND DISPLAY LEVEL 3 STATISTICS - - -
def report_level3_stats(rows, out_dir, configs=None):
    """
    WHY : Produces a statistical report for the Level 3 benchmark

    HOW : Calculates configuration statistics, saves them as JSON, and prints key results to the console

    RETURNS : The completed statistical summary, or None if there are no benchmark results
    """
    # WATCH : Skip report generation if there are no results
    if not rows:
        return None

    # Step 1. Calculate the Level 3 2x2 benchmark statistics
    summary = summarize_2x2_stats(rows, configs=configs)

    # Step 2. Save statistical summary as formatted JSON
    out_path = Path(out_dir) / "level3_2x2_stats.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Step 3. Print configuration performance and Holm-adjusted McNemar results
    for sc_mode, block in summary["by_scenario"].items():
        for cfg_name, st in block["configs"].items():
            print(f"[STATS {sc_mode.upper()}] {cfg_name}: success={100.0 * st['success_rate']:.1f}% failures={st['failure_counts']}")
        for pair_name, rec in block["mcnemar"].items():
            print(f"[McNemar {sc_mode.upper()}] {pair_name}: p_raw={rec['p_raw']:.4g} p_holm={rec['p_holm']} significant={rec['significant']}")

    # Step 4. Confirm where the report was saved
    print(f"[SAVED] Stats: {out_path}")
    return summary

# 08. MULTI-ROBOT STATISTICS - - - -

# 08.1 SUMMARIZE MULTI-ROBOT PERFORMANCE - - -
def summarize_multi_robot(rows, alpha=0.05):
    """
    WHY : Evaluates benchmark performance as the number of robots increases

    HOW :
    1. Groups trials by planner and team size
    2. Calculates team and individual robot success rates
    3. Measures performance and completion time
    4. Compares consecutive team sizes using statistical tests

    RETURNS : A dictionary containing team statistics and scaling comparisons
    """
    # WATCH : Return an empty summary if there are no results
    if not rows:
        return {"alpha": alpha, "by_team": {}, "scaling": {}}

    # Step 1. Organize results by (planner, num_robots) across trials and individual robot rows
    trials = {}
    robot_rows = {}
    for r in rows:
        key = (str(r.get("planner", "AStar")), int(r.get("num_robots", 0)))
        trial_id = int(r.get("trial", 0))

        # Create a trial slot if needed and aggregate team success across rows in that trial
        slot = trials.setdefault(key, {}).setdefault(trial_id, {"multi_robot_success": False, "makespan_s": float(r.get("makespan_s", 0.0))})
        slot["multi_robot_success"] = slot["multi_robot_success"] or bool(r.get("multi_robot_success"))
        robot_rows.setdefault(key, []).append(r)

    # Step 2. Calculate team-level and robot-level statistics for each team size
    by_team = {}
    for key, trial_map in trials.items():
        planner_name, n_robots = key
        label = f"{planner_name}+MDWB | {n_robots} robots"
        t_list = list(trial_map.values())
        team_robot_rows = robot_rows.get(key, [])

        # Count individual robot failures by reason
        failures = {}
        for row in team_robot_rows:
            if not row.get("success"):
                reason = row.get("failure_reason") or "failed"
                failures[reason] = failures.get(reason, 0) + 1

        # Calculate median and IQR for individual robot metrics
        metrics = {}
        for mk in ("completion_time_s", "path_length_m", "min_clearance_m", "tracking_error_rms_m"):
            vals = np.asarray([float(row.get(mk, 0.0)) for row in team_robot_rows], dtype=float)
            metrics[mk] = {"median": float(np.median(vals)) if vals.size else 0.0, "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)) if vals.size else 0.0}

        makespans = [t["makespan_s"] for t in t_list]
        by_team[label] = {"planner": planner_name, "num_robots": n_robots, "trials": len(t_list), "team_success_rate": float(np.mean([1.0 if t["multi_robot_success"] else 0.0 for t in t_list])) if t_list else 0.0, "robot_success_rate": float(np.mean([1.0 if row.get("success") else 0.0 for row in team_robot_rows])) if team_robot_rows else 0.0, "failure_counts": failures, "makespan_median_s": float(np.median(makespans)) if makespans else 0.0, "makespan_iqr_s": float(np.percentile(makespans, 75) - np.percentile(makespans, 25)) if makespans else 0.0, "metrics": metrics}

    # Step 3. Compare consecutive team sizes within each planner
    scaling = {}
    for planner_name in sorted({k[0] for k in trials}):
        sizes = sorted(k[1] for k in trials if k[0] == planner_name)
        raw_p = []
        entries = []

        for n_a, n_b in zip(sizes, sizes[1:]):
            map_a = trials.get((planner_name, n_a), {})
            map_b = trials.get((planner_name, n_b), {})

            # Only compare trials present at both team sizes
            common = sorted(set(map_a) & set(map_b))
            s_a = [map_a[t]["multi_robot_success"] for t in common]
            s_b = [map_b[t]["multi_robot_success"] for t in common]
            p_mc = _mcnemar_p(s_a, s_b)
            raw_p.append(p_mc)

            m_a = [map_a[t]["makespan_s"] for t in common]
            m_b = [map_b[t]["makespan_s"] for t in common]
            diff = [a - b for a, b in zip(m_a, m_b)]

            entries.append((f"{n_a}robots_vs_{n_b}robots", {"paired_n": len(common), "p_mcnemar_raw": p_mc, "makespan_median_diff_s": float(np.median(diff)) if diff else 0.0, "makespan_ci_95": _bootstrap_ci_95(diff, seed=12345 + n_a * 13 + n_b), "p_wilcoxon_raw": _wilcoxon_two_sided(m_a, m_b)}))

        # Step 4. Adjust McNemar p-values across consecutive team-size comparisons
        adj = _holm_adjust(raw_p) if raw_p else []
        block = {}
        for (label, rec), p_adj in zip(entries, adj):
            rec["p_holm"] = p_adj
            rec["significant"] = bool(p_adj is not None and p_adj < alpha)
            block[label] = rec
        scaling[planner_name] = block

    return {"alpha": alpha, "by_team": by_team, "scaling": scaling}

# 09. MULTI-ROBOT STATISTICS REPORT - - - -

# 09.1 SAVE AND DISPLAY MULTI-ROBOT STATISTICS - - -
def report_multi_robot_stats(rows, out_dir, alpha=0.05):
    """
    WHY : Produces a statistical report for the multi-robot benchmark

    HOW : Calculates team performance, saves the results as JSON, and prints key statistics to the console

    RETURNS : The completed statistical summary, or None if there are no benchmark results
    """
    # WATCH : Skip report generation if there are no results
    if not rows:
        return None

    # Step 1. Calculate multi-robot statistics
    summary = summarize_multi_robot(rows, alpha=alpha)

    # Step 2. Save statistical summary as formatted JSON
    out_path = Path(out_dir) / "level4_multi_robot_stats.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Step 3. Print team performance and scaling comparison results
    for label, st in summary["by_team"].items():
        print(f"[STATS {label}] team_success={100.0 * st['team_success_rate']:.1f}% robot_success={100.0 * st['robot_success_rate']:.1f}% makespan_med={st['makespan_median_s']:.1f}s failures={st['failure_counts']}")
    for planner_name, block in summary["scaling"].items():
        for pair_name, rec in block.items():
            print(f"[Scaling {planner_name}] {pair_name}: p_mcnemar_raw={rec['p_mcnemar_raw']:.4g} p_holm={rec['p_holm']} significant={rec['significant']} makespan_diff={rec['makespan_median_diff_s']:.1f}s ci95={rec['makespan_ci_95']}")

    # Step 4. Confirm where the report was saved
    print(f"[SAVED] Stats: {out_path}")
    return summary
