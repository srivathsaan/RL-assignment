"""Task 2 - Policy iteration (Figure 2 and Table 1).

Start from a feasible deterministic policy, alternate exact policy evaluation
(linear solve (I - gamma P_pi) v = R_pi under the known law) and greedy
improvement, keeping the current portfolio in a tie, until the policy is unchanged.

Outputs
    figures/policy_iteration.pdf     v_{pi_j}(x0) against policy round j
    results/task2_table1.csv         portfolios at selected rounds and wealth levels
    results/task2.json               converged values (benchmark v*), policy, rounds,
                                     agreement with Task 1 and tie states

Run:  python src/task2_policy_iteration.py     (self-contained; recomputes Task 1 for the comparison)
"""

import numpy as np

from market import Market
from task1_value_iteration import value_iteration
from utils import RESULTS, new_figure, save_figure, save_json

INITIAL_POLICY = "defensive"     # feasible everywhere since b(a) = L for every a
TIE_TOL = 1e-10                  # keep the current portfolio if within this of the max
WEALTH_LEVELS = [80, 90, 100, 110, 119]   # rows of Table 1
AGREE_TOL = 1e-6                 # stated numerical accuracy for the Task 1 comparison


def improve(mk: Market, v: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Greedy improvement; keep the current action unless another is strictly better."""
    q = mk.q_from_v(v)
    best = np.nanargmax(q, axis=1)
    q_cur = q[np.arange(mk.m), current]
    keep = q_cur >= np.nanmax(q, axis=1) - TIE_TOL
    return np.where(keep, current, best)


def policy_iteration(mk: Market):
    """Returns (v*, final policy, policies per round, v_{pi_j}(x0) per round)."""
    policy = np.full(mk.m, mk.names.index(INITIAL_POLICY))
    policies, values = [policy], []
    while True:
        v = mk.evaluate(mk.deterministic(policy))      # exact evaluation
        values.append(v[mk.x0_idx])
        new = improve(mk, v, policy)
        if np.array_equal(new, policy):
            return v, policy, policies, values
        policy = new
        policies.append(policy)


def main():
    mk = Market()
    v, policy, policies, values = policy_iteration(mk)
    J = len(values) - 1

    # ---- Figure 2 ----------------------------------------------------------
    fig, ax = new_figure(height=1.9)
    ax.plot(range(J + 1), values, "o-", lw=1.6, ms=4)
    ax.set_xticks(range(J + 1))
    ax.set_xlabel("policy round $j$")
    ax.set_ylabel(r"$v_{\pi_j}(x_0)$")
    save_figure(fig, "policy_iteration.pdf")

    # ---- Table 1: portfolios at selected rounds and wealth levels -----------
    rows = ["wealth," + ",".join(f"round {j}" for j in range(len(policies)))]
    for w in WEALTH_LEVELS:
        x = int(np.searchsorted(mk.grid, w))
        rows.append(f"{w}," + ",".join(mk.names[p[x]] for p in policies))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "task2_table1.csv").write_text("\n".join(rows) + "\n")

    # ---- Agreement with Task 1 ----------------------------------------------
    # Task 1 is recomputed here (about 1 s) so this script runs on its own.
    v_vi, policy_vi, _ = value_iteration(mk)
    max_diff = float(np.abs(v - v_vi).max())
    q = mk.q_from_v(v)
    diffs = []
    for x in range(mk.m):
        a_pi, a_vi = policy[x], policy_vi[x]
        if a_pi != a_vi:
            diffs.append({"wealth": float(mk.grid[x]), "PI": mk.names[a_pi],
                          "VI": mk.names[a_vi], "q_gap": float(q[x, a_pi] - q[x, a_vi])})
    # near-ties in the converged q (state, best two portfolios, gap)
    q_sorted = np.sort(np.nan_to_num(q, nan=-np.inf), axis=1)
    near_ties = [float(mk.grid[x]) for x in range(mk.m)
                 if q_sorted[x, -1] - q_sorted[x, -2] < AGREE_TOL]

    save_json({
        "initial_policy": INITIAL_POLICY,
        "evaluation": "exact linear solve (I - gamma P_pi) v = R_pi",
        "tie_tol": TIE_TOL,
        "rounds": J,
        "values_x0": values,
        "v_star_x0": float(v[mk.x0_idx]),
        "policy_x0": mk.names[policy[mk.x0_idx]],
        "grid": mk.grid.tolist(),
        "v_star": v.tolist(),
        "policy": [mk.names[a] for a in policy],
        "policies_by_round": [[mk.names[a] for a in p] for p in policies],
        "max_abs_diff_vs_task1": max_diff,
        "agree_tol": AGREE_TOL,
        "policy_differences_vs_task1": diffs,
        "near_tie_states": near_ties,
    }, "task2.json")

    print(f"Policy iteration: {J} improvement rounds, stable at round {J}")
    for j, val in enumerate(values):
        changed = 0 if j == 0 else int((policies[j] != policies[j - 1]).sum())
        print(f"  round {j}: v(x0) = {val:.6f}   states changed = {changed}")
    print(f"v*(x0) = {v[mk.x0_idx]:.6f}, optimal portfolio at x0 = {mk.names[policy[mk.x0_idx]]}")
    print("\nTable 1 (results/task2_table1.csv):")
    for r in rows:
        print("  " + r.replace(",", "  |  "))
    print(f"\nmax |v_PI - v_VI| = {max_diff:.2e}  (agree within {AGREE_TOL:g}: "
          f"{max_diff <= AGREE_TOL})")
    print(f"policy differences vs Task 1: {diffs if diffs else 'none'}")
    print(f"near-tie states (top-2 q gap < {AGREE_TOL:g}): {near_ties if near_ties else 'none'}")


if __name__ == "__main__":
    main()
