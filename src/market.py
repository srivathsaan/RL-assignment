"""Shared binomial-market MDP used by all three tasks.

Everything that defines the problem lives here, so Tasks 1-3 use exactly the
same market, wealth grid, portfolio menu, utility and discount factor.

States
    0 .. m-1   grid wealth levels g_0 < ... < g_{m-1}   (G)
    LOW, HIGH  absorbing terminal states (value 0)

The known law is enumerated exactly: with d stocks there are 2^d joint
up/down outcomes, each with probability prod_i p_i^{u_i} (1-p_i)^{1-u_i}.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

# ---------------------------------------------------------------------------
# Problem parameters (fixed across all tasks)
# ---------------------------------------------------------------------------

# Stock i: (up probability p_i, up return r_i^+, down return r_i^-)
# Ordered from high-risk/high-reward to low-risk/low-reward; p_i pairwise distinct.
STOCKS = [
    (0.45, 0.100, -0.055),
    (0.47, 0.085, -0.050),
    (0.49, 0.070, -0.045),
    (0.51, 0.060, -0.040),
    (0.53, 0.050, -0.035),
    (0.55, 0.042, -0.030),
    (0.57, 0.035, -0.026),
    (0.59, 0.028, -0.022),
    (0.61, 0.022, -0.018),
    (0.63, 0.016, -0.013),
]

L, X0, H = 80.0, 100.0, 120.0   # lower exit, initial wealth, upper exit
GRID_STEP = 1.0                 # whole-dollar grid: G = {80, 81, ..., 119}
ALPHA = 0.02                    # CARA risk aversion in U(y) = 1 - exp(-alpha y)
GAMMA = 0.95                    # weekly discount factor


def _alloc(**amounts: float) -> np.ndarray:
    """Build a dollar-allocation vector from keyword args s1..s10."""
    a = np.zeros(len(STOCKS))
    for key, val in amounts.items():
        a[int(key[1:]) - 1] = val
    return a


# Finite portfolio menu D (dollar amounts per stock); name -> allocation.
MENU: dict[str, np.ndarray] = {
    # every portfolio costs b(a) = 80 = L, so A(x) = D for all x in G
    "defensive":  _alloc(s7=20, s8=20, s9=20, s10=20),   # four low-volatility stocks
    "equal":      np.full(len(STOCKS), 8.0),              # $8 in each of the 10 stocks
    "income":     _alloc(s5=20, s6=20, s7=20, s8=20),     # mid-volatility stocks
    "growth":     _alloc(s3=27, s4=27, s5=26),            # higher-volatility stocks
    "aggressive": _alloc(s1=40, s2=40),                   # two riskiest stocks
}

SEED = 6832  # base seed; tasks derive their own streams from it


# ---------------------------------------------------------------------------
# MDP construction
# ---------------------------------------------------------------------------

def utility(y: np.ndarray | float, alpha: float = ALPHA):
    """CARA utility U_alpha(y) = 1 - exp(-alpha * y)."""
    return 1.0 - np.exp(-alpha * np.asarray(y))


@dataclass
class Market:
    """Finite, time-homogeneous MDP with exact transition/reward tables."""

    p: np.ndarray = field(default_factory=lambda: np.array([s[0] for s in STOCKS]))
    r_up: np.ndarray = field(default_factory=lambda: np.array([s[1] for s in STOCKS]))
    r_down: np.ndarray = field(default_factory=lambda: np.array([s[2] for s in STOCKS]))
    L: float = L
    x0: float = X0
    H: float = H
    step: float = GRID_STEP
    alpha: float = ALPHA
    gamma: float = GAMMA
    menu: dict = field(default_factory=lambda: dict(MENU))

    def __post_init__(self):
        self.d = len(self.p)
        self.grid = np.arange(self.L, self.H, self.step)        # G
        self.m = len(self.grid)
        self.LOW, self.HIGH = self.m, self.m + 1                # terminal indices
        self.n_states = self.m + 2
        self.x0_idx = int(np.searchsorted(self.grid, self.x0))
        self.names = list(self.menu)
        self.D = np.array([self.menu[n] for n in self.names])   # (n_actions, d)
        self.n_actions = len(self.names)
        self.budget = self.D.sum(axis=1)                        # b(a)
        # feasible[x, a] = b(a) <= g_x
        self.feasible = self.budget[None, :] <= self.grid[:, None] + 1e-12
        self._enumerate_outcomes()
        self._build_tables()

    # -- known law -----------------------------------------------------------
    def _enumerate_outcomes(self):
        ups = np.array(list(product([1, 0], repeat=self.d)), dtype=bool)  # (2^d, d)
        self.Z = np.where(ups, self.r_up, self.r_down)                     # returns
        self.probs = np.prod(np.where(ups, self.p, 1 - self.p), axis=1)
        self.all_down = ~ups.any(axis=1)

    def project(self, y: np.ndarray) -> np.ndarray:
        """Phi_G: map pre-projection wealth to a state index (grid, LOW or HIGH)."""
        y = np.asarray(y, dtype=float)
        idx = np.floor((y - self.L) / self.step + 1e-9).astype(int)
        idx = np.clip(idx, 0, self.m - 1)
        idx = np.where(y < self.L, self.LOW, idx)
        idx = np.where(y >= self.H, self.HIGH, idx)
        return idx

    def _build_tables(self):
        """R[x, a] = E[U(Y)],  P[x, a, s'] = P(Phi_G(Y) = s'),  Y = g_x + a.Z."""
        gains = self.Z @ self.D.T                                   # (2^d, n_actions)
        self.R = np.full((self.m, self.n_actions), np.nan)
        self.P = np.zeros((self.m, self.n_actions, self.n_states))
        for x in range(self.m):
            for a in range(self.n_actions):
                if not self.feasible[x, a]:
                    continue
                y = self.grid[x] + gains[:, a]
                self.R[x, a] = self.probs @ utility(y, self.alpha)
                np.add.at(self.P[x, a], self.project(y), self.probs)

    # -- helpers used by the tasks --------------------------------------------
    def q_from_v(self, v: np.ndarray) -> np.ndarray:
        """q(x, a) = r(x, a) + gamma * sum_s' P(s'|x, a) v(s'); NaN if infeasible.
        `v` has length m (grid values); terminal values are 0."""
        v_full = np.concatenate([v, [0.0, 0.0]])
        return self.R + self.gamma * self.P @ v_full

    def evaluate(self, policy: np.ndarray) -> np.ndarray:
        """Exact value of a (possibly stochastic) policy pi[x, a] by a linear solve."""
        pi = np.nan_to_num(policy)
        R_pi = np.einsum("xa,xa->x", pi, np.nan_to_num(self.R))
        P_pi = np.einsum("xa,xas->xs", pi, self.P)[:, : self.m]   # drop terminals
        return np.linalg.solve(np.eye(self.m) - self.gamma * P_pi, R_pi)

    def exit_stats(self, policy: np.ndarray):
        """Exact E[tau], P(exit High) and P(exit Low) from every grid state under
        a (possibly stochastic) policy pi[x, a], via absorbing-chain linear solves."""
        pi = np.nan_to_num(policy)
        P_pi = np.einsum("xa,xas->xs", pi, self.P)
        A = np.eye(self.m) - P_pi[:, : self.m]
        tau = np.linalg.solve(A, np.ones(self.m))
        p_high = np.linalg.solve(A, P_pi[:, self.HIGH])
        return tau, p_high, 1.0 - p_high

    def max_expected_exit_time(self, tol: float = 1e-8) -> np.ndarray:
        """Worst case over deterministic policies of E[tau] (undiscounted VI with
        reward 1 per week). Bounds the episode length any MC policy can produce."""
        T = np.zeros(self.m)
        while True:
            q = 1.0 + self.P[:, :, : self.m] @ T
            q[~self.feasible] = -np.inf
            T_new = q.max(axis=1)
            if np.abs(T_new - T).max() < tol:
                return T_new
            T = T_new

    def deterministic(self, actions: np.ndarray) -> np.ndarray:
        """One-hot policy matrix pi[x, a] from an action index per grid state."""
        pi = np.zeros((self.m, self.n_actions))
        pi[np.arange(self.m), actions] = 1.0
        return pi

    def step_sample(self, x: int, a: int, rng: np.random.Generator):
        """Sample one week: returns (reward, next_state_index, y)."""
        ups = rng.random(self.d) < self.p
        z = np.where(ups, self.r_up, self.r_down)
        y = self.grid[x] + self.D[a] @ z
        return float(utility(y, self.alpha)), int(self.project(y)), float(y)

    def stats(self) -> list[tuple[str, float, float, float]]:
        """(name, budget, E[a.Z], Var(a.Z)) for every portfolio."""
        mean_z = self.p * self.r_up + (1 - self.p) * self.r_down
        var_z = self.p * (1 - self.p) * (self.r_up - self.r_down) ** 2
        return [(n, b, a @ mean_z, (a**2) @ var_z)
                for n, b, a in zip(self.names, self.budget, self.D)]


# ---------------------------------------------------------------------------
# Requirement checks from the assignment brief
# ---------------------------------------------------------------------------

def validate(mk: Market) -> list[str]:
    """Return a list of human-readable checks; raises AssertionError on failure."""
    out = []
    assert mk.d >= 10, "need d >= 10 stocks"
    assert np.all(mk.r_up > 0) and np.all((mk.r_down > -1) & (mk.r_down < 0))
    assert len(set(mk.p)) == mk.d and np.all((mk.p > 0) & (mk.p < 1)), "p_i distinct in (0,1)"
    out.append(f"d = {mk.d} stocks, r+ > 0, r- in (-1,0), distinct p_i")

    assert 0 < mk.L < mk.x0 < mk.H and mk.x0 in mk.grid
    assert mk.grid[0] == mk.L and mk.grid[-1] < mk.H
    out.append(f"grid G = {{{mk.grid[0]:g},...,{mk.grid[-1]:g}}}, m = {mk.m}, x0 = {mk.x0:g} in G")

    assert np.all(mk.D >= 0) and np.all(mk.D.sum(axis=1) > 0), "D subset [0,inf)^d minus {0}"
    assert mk.budget.min() <= mk.L, "min_a b(a) <= L"
    assert mk.feasible.any(axis=1).all(), "every grid state has a feasible action"
    out.append(f"min b(a) = {mk.budget.min():g} <= L, so A(x) is nonempty for all x in G")

    # nontrivial menu: a, b feasible at x0 with higher mean and higher variance
    st = mk.stats()
    feas0 = [s for s, f in zip(st, mk.feasible[mk.x0_idx]) if f]
    pair = next(((a, b) for a in feas0 for b in feas0
                 if a[2] > b[2] and a[3] > b[3]), None)
    assert pair is not None, "need a risk-return trade-off pair at x0"
    out.append(f"trade-off at x0: '{pair[0][0]}' (mean {pair[0][2]:.3f}, var {pair[0][3]:.2f}) "
               f"vs '{pair[1][0]}' (mean {pair[1][2]:.3f}, var {pair[1][3]:.2f})")

    # High reachable from x0 under some admissible policy: BFS over positive-prob moves
    reach, frontier = {mk.x0_idx}, [mk.x0_idx]
    while frontier:
        x = frontier.pop()
        for a in np.flatnonzero(mk.feasible[x]):
            for s in np.flatnonzero(mk.P[x, a] > 0):
                if s < mk.m and s not in reach:
                    reach.add(s); frontier.append(s)
                if s == mk.HIGH:
                    reach.add(s)
    assert mk.HIGH in reach, "High must be reachable from x0"
    out.append("High is reachable from x0 with positive probability")

    # m consecutive all-down weeks force exit: every all-down move lowers the grid index
    gains_down = mk.Z[mk.all_down][0] @ mk.D.T
    assert np.all(gains_down < 0)
    out.append("every portfolio loses money in an all-down week -> m all-down weeks force exit")

    # kernel rows sum to one
    rows = mk.P[mk.feasible].sum(axis=1)
    assert np.allclose(rows, 1.0)
    out.append(f"{2**mk.d} outcomes enumerated; all transition rows sum to 1")
    return out


if __name__ == "__main__":
    mk = Market()
    print("Requirement checks")
    for line in validate(mk):
        print("  [ok]", line)
    print(f"\nalpha = {mk.alpha}, gamma = {mk.gamma}, L = {mk.L:g}, x0 = {mk.x0:g}, H = {mk.H:g}")
    print("\nStocks: i  p_i   r+      r-      E[Z]     sd[Z]")
    for i, (p, u, dn) in enumerate(STOCKS, 1):
        mu = p * u + (1 - p) * dn
        sd = np.sqrt(p * (1 - p)) * (u - dn)
        print(f"        {i:2d} {p:.2f}  {u:+.3f}  {dn:+.3f}  {mu:+.4f}  {sd:.4f}")
    print("\nPortfolio    b(a)   E[a.Z]   Var(a.Z)  sd    | always-a from x0: E[tau]  P(Low)  P(High)")
    for j, (n, b, mu, var) in enumerate(mk.stats()):
        tau, ph, pl = mk.exit_stats(mk.deterministic(np.full(mk.m, j)))
        print(f"  {n:<11}{b:6.0f}  {mu:+.3f}   {var:8.3f}  {np.sqrt(var):.2f}  |"
              f"  {tau[mk.x0_idx]:7.1f}  {pl[mk.x0_idx]:.3f}  {ph[mk.x0_idx]:.3f}")
    worst = mk.max_expected_exit_time()
    print(f"\nEpisode-length pilot: worst-case E[tau] over all deterministic policies "
          f"= {worst[mk.x0_idx]:.1f} weeks from x0 ({worst.max():.1f} from any grid state)")
