"""Task 1 - Value iteration (Figure 1).

v_{k+1}(x) = max_{a in A(x)} E_Z[ U(y) + gamma * v_k(Phi_G(y)) ],  y = x + a.Z
Start from v_0 = 0, keep terminal values at 0, stop when max_x |v_{k+1} - v_k| <= ETA.
Expectations are exact: all 2^d return outcomes are enumerated in market.py.

Outputs
    figures/value_iteration.pdf      v_k(x0) against sweep k
    results/task1.json               final values, greedy policy, sweep count

Run:  python src/task1_value_iteration.py
"""

import numpy as np

from market import Market
from utils import new_figure, save_figure, save_json

ETA = 1e-8   # stopping tolerance on max_x |v_{k+1}(x) - v_k(x)|


def greedy(q: np.ndarray) -> np.ndarray:
    """Greedy action per state; ties go to the lowest action index (NaN = infeasible)."""
    return np.nanargmax(q, axis=1)


def value_iteration(mk: Market, eta: float = ETA):
    """Synchronous VI from v_0 = 0. Returns (v, greedy policy, [v_k(x0) for k = 0..K])."""
    v = np.zeros(mk.m)
    history = [v[mk.x0_idx]]
    while True:
        v_new = np.nanmax(mk.q_from_v(v), axis=1)   # (B* v)(x) for every x in G
        history.append(v_new[mk.x0_idx])
        delta = np.abs(v_new - v).max()
        v = v_new
        if delta <= eta:
            break
    return v, greedy(mk.q_from_v(v)), history


def main():
    mk = Market()
    v, policy, history = value_iteration(mk)
    K = len(history) - 1
    a0 = mk.names[policy[mk.x0_idx]]
    # a-posteriori error bound for VI: ||v_K - v*|| <= gamma/(1-gamma) * ||v_K - v_{K-1}||
    bound = mk.gamma / (1 - mk.gamma) * ETA

    fig, ax = new_figure(height=1.9)
    ax.plot(range(K + 1), history, lw=1.6)
    ax.axhline(v[mk.x0_idx], ls="--", lw=0.8, color="grey")
    ax.set_xlabel("sweep $k$")
    ax.set_ylabel(r"$v_k(x_0)$")
    save_figure(fig, "value_iteration.pdf")

    save_json({
        "eta": ETA,
        "sweeps": K,
        "error_bound": bound,
        "v_x0": v[mk.x0_idx],
        "greedy_x0": a0,
        "history_x0": history,
        "grid": mk.grid.tolist(),
        "v": v.tolist(),
        "policy": [mk.names[a] for a in policy],
    }, "task1.json")

    print(f"Value iteration converged in K = {K} sweeps (eta = {ETA:g}; "
          f"|v_K - v*| <= {bound:.1e})")
    print(f"v_K(x0) = {v[mk.x0_idx]:.6f}, greedy portfolio at x0 = {a0}")
    print("Greedy policy by wealth:")
    for x in range(0, mk.m, 5):
        print(f"  x = {mk.grid[x]:5.0f}: {mk.names[policy[x]]:<11} v = {v[x]:.4f}")


if __name__ == "__main__":
    main()
