"""Task 3 - First-visit Monte Carlo control (Figure 3 and Table 2).

Three runs, each with its own q_0 = 0 and the same fixed tie rule (lowest action
index, i.e. the first portfolio in market.MENU), so pi_0 = 'defensive' everywhere:
    * exploring starts (Sutton & Barto 5.3): (X0, A0) uniform over all feasible
      (x, a) pairs, then follow the current deterministic greedy policy
    * on-policy epsilon-greedy (5.4) for two fixed epsilons, starting at x0

Training samples weekly returns (independent up/down draws); the known law is
used only to evaluate frozen policies exactly at checkpoints. After each
episode: first-visit sample-mean update of q(x, a) for every visited pair, then
greedy improvement at visited states only (previous policy elsewhere).

Outputs
    figures/exploration_sensitivity.pdf   v*(x0) - v_{pi_n}(x0) at checkpoints
    results/task3.json                    checkpoint gaps, g_n(x0) per checkpoint
    results/task3_table2.csv              exit fractions and mean weeks to exit

Run:  python src/task3_monte_carlo.py      (self-contained; recomputes v* by policy iteration)
"""

import math

import numpy as np

from market import SEED, Market
from task2_policy_iteration import policy_iteration
from utils import RESULTS, new_figure, plt, save_figure, save_json

EPSILONS = (0.05, 0.2)                        # two distinct fixed exploration rates
N_EPISODES = 50_000                           # training budget per run
CHECKPOINTS = (10, 100, 1_000, 5_000, 20_000, 50_000)
N_TEST = 10_000                               # fresh test episodes per policy (Table 2)
TABLE2_EPS = 0.05                             # which epsilon-greedy policy goes in Table 2
SEEDS = {"es": SEED + 1, "eps0": SEED + 2, "eps1": SEED + 3, "test": SEED + 4}


class Simulator:
    """Fast sampler of the market: one joint up/down outcome per week."""

    def __init__(self, mk: Market, rng: np.random.Generator):
        self.mk, self.rng = mk, rng
        self.cdf = np.cumsum(mk.probs)
        self.cdf[-1] = 1.0
        self.gains = (mk.Z @ mk.D.T).tolist()          # gains[outcome][action]
        self.grid = mk.grid.tolist()
        self._buf, self._i = [], 0

    def _outcome(self) -> int:
        # Sampling an outcome index from the joint law is equivalent to drawing
        # each stock's up/down independently with probability p_i.
        if self._i == len(self._buf):
            u = self.rng.random(65_536)
            self._buf, self._i = np.searchsorted(self.cdf, u, side="right").tolist(), 0
        o = self._buf[self._i]
        self._i += 1
        return o

    def step(self, x: int, a: int):
        """One week from grid state x with portfolio a -> (reward, next state, y)."""
        mk = self.mk
        y = self.grid[x] + self.gains[self._outcome()][a]
        r = 1.0 - math.exp(-mk.alpha * y)
        if y < mk.L:
            nxt = mk.LOW
        elif y >= mk.H:
            nxt = mk.HIGH
        else:
            nxt = min(int((y - mk.L) / mk.step + 1e-9), mk.m - 1)
        return r, nxt, y


def epsilon_policy(mk: Market, greedy: np.ndarray, eps: float) -> np.ndarray:
    """pi(a|x) = (1 - eps) 1{a = g(x)} + eps / |A(x)| on feasible actions."""
    feas = mk.feasible.astype(float)
    pi = eps * feas / feas.sum(axis=1, keepdims=True)
    pi[np.arange(mk.m), greedy] += 1 - eps
    return pi


def run_episode(sim: Simulator, policy_fn, x, a=None):
    """Simulate to exit. Returns (states, actions, rewards, final y, weeks)."""
    xs, as_, rs = [], [], []
    y = None
    while x < sim.mk.m:
        if a is None:
            a = policy_fn(x)
        r, nxt, y = sim.step(x, a)
        xs.append(x); as_.append(a); rs.append(r)
        x, a = nxt, None
    return xs, as_, rs, y, len(rs)


def mc_control(mk: Market, rng, eps: float | None, n_episodes: int, checkpoints, v_star_x0):
    """First-visit MC control. eps=None -> exploring starts, else epsilon-greedy.
    Returns checkpoint records and the final greedy action per state."""
    sim = Simulator(mk, rng)
    q = np.zeros((mk.m, mk.n_actions))
    n = np.zeros((mk.m, mk.n_actions), dtype=np.int64)
    feas_lists = [np.flatnonzero(mk.feasible[x]).tolist() for x in range(mk.m)]
    pairs = [(x, a) for x in range(mk.m) for a in feas_lists[x]]
    greedy = np.zeros(mk.m, dtype=int)           # pi_0 = greedy w.r.t. q_0 = 0 (tie rule)
    g_list = greedy.tolist()
    records, ck = [], set(checkpoints)
    gamma = mk.gamma

    if eps is None:
        policy_fn = lambda x: g_list[x]
    else:
        def policy_fn(x):
            if rng.random() < eps:
                acts = feas_lists[x]
                return acts[int(rng.integers(len(acts)))]
            return g_list[x]

    for ep in range(1, n_episodes + 1):
        if eps is None:                          # exploring start
            x0, a0 = pairs[int(rng.integers(len(pairs)))]
            xs, as_, rs, _, _ = run_episode(sim, policy_fn, x0, a0)
        else:
            xs, as_, rs, _, _ = run_episode(sim, policy_fn, mk.x0_idx)

        # discounted returns G_t, then first-visit sample-mean updates
        G, returns = 0.0, [0.0] * len(rs)
        for t in range(len(rs) - 1, -1, -1):
            G = rs[t] + gamma * G
            returns[t] = G
        seen = set()
        for t, (x, a) in enumerate(zip(xs, as_)):
            if (x, a) in seen:
                continue
            seen.add((x, a))
            n[x, a] += 1
            q[x, a] += (returns[t] - q[x, a]) / n[x, a]
        for x in {x for x, _ in seen}:           # improve at visited states only
            acts = feas_lists[x]
            g_list[x] = acts[int(np.argmax(q[x, acts]))]   # lowest index wins ties

        if ep in ck:
            greedy = np.array(g_list)
            pi = mk.deterministic(greedy) if eps is None else epsilon_policy(mk, greedy, eps)
            v = mk.evaluate(pi)                  # exact, under the known law
            records.append({"episode": ep, "v_x0": float(v[mk.x0_idx]),
                            "gap": float(v_star_x0 - v[mk.x0_idx]),
                            "g_x0": mk.names[greedy[mk.x0_idx]]})
    return records, np.array(g_list)


def test_policy(mk: Market, policy_fn, n_test: int, rng):
    """Fresh episodes from x0: fractions of Y_tau < L and Y_tau >= H, mean tau."""
    sim = Simulator(mk, rng)
    low = high = 0
    weeks, rets = [], []
    for _ in range(n_test):
        _, _, rs, y, tau = run_episode(sim, policy_fn, mk.x0_idx)
        low += y < mk.L
        high += y >= mk.H
        weeks.append(tau)
        rets.append(sum(r * mk.gamma**t for t, r in enumerate(rs)))
    weeks, rets = np.array(weeks), np.array(rets)
    return {"frac_low": low / n_test, "frac_high": high / n_test,
            "mean_tau": float(weeks.mean()), "se_tau": float(weeks.std(ddof=1) / np.sqrt(n_test)),
            "mean_return": float(rets.mean()), "sd_return": float(rets.std(ddof=1))}


def main():
    mk = Market()
    # Benchmark v* from policy iteration (Task 2), recomputed here (about 1 s)
    # so this script runs on its own.
    v_star, pi_star, _, _ = policy_iteration(mk)
    v_star_x0 = float(v_star[mk.x0_idx])
    floors = {e: float(v_star_x0 - mk.evaluate(epsilon_policy(mk, pi_star, e))[mk.x0_idx])
              for e in EPSILONS}

    runs = {"Exploring starts (greedy)": (None, SEEDS["es"])}
    for k, e in enumerate(EPSILONS):
        runs[f"$\\varepsilon$-greedy, $\\varepsilon$ = {e}"] = (e, SEEDS[f"eps{k}"])

    results, finals = {}, {}
    for label, (eps, seed) in runs.items():
        recs, g = mc_control(mk, np.random.default_rng(seed), eps, N_EPISODES,
                             CHECKPOINTS, v_star_x0)
        results[label], finals[label] = recs, g
        print(f"{label:<32} " + "  ".join(f"n={r['episode']}: gap {r['gap']:.4f} ({r['g_x0']})"
                                          for r in recs))

    # ---- Figure 3 ------------------------------------------------------------
    fig, ax = new_figure(height=1.9)
    for (label, recs), mkr in zip(results.items(), "osD"):
        ns = [r["episode"] for r in recs]
        gaps = [max(r["gap"], 1e-6) for r in recs]
        g_first, g_last = recs[0]["g_x0"], recs[-1]["g_x0"]
        ax.plot(ns, gaps, marker=mkr, ms=4, lw=1.4,
                label=f"{label}: $g_n(x_0)$ {g_first} $\\to$ {g_last}")
    for e, c in zip(EPSILONS, ["C1", "C2"]):
        ax.axhline(floors[e], color=c, ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2])
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("training episodes $n$")
    ax.set_ylabel(r"$v^*(x_0) - v_{\pi_n}(x_0)$")
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, 0.1), hi * 3)          # headroom for the legend
    ax.legend(fontsize=6.8, frameon=False, loc="upper right")
    save_figure(fig, "exploration_sensitivity.pdf")

    # ---- Table 2 -------------------------------------------------------------
    rng_test = np.random.default_rng(SEEDS["test"])
    es_g = finals["Exploring starts (greedy)"].tolist()
    eps_label = f"$\\varepsilon$-greedy, $\\varepsilon$ = {TABLE2_EPS}"
    eps_g = finals[eps_label].tolist()
    feas_lists = [np.flatnonzero(mk.feasible[x]).tolist() for x in range(mk.m)]

    def eps_fn(x):
        if rng_test.random() < TABLE2_EPS:
            acts = feas_lists[x]
            return acts[int(rng_test.integers(len(acts)))]
        return eps_g[x]

    table = {
        "Greedy after exploring starts": test_policy(mk, lambda x: es_g[x], N_TEST, rng_test),
        f"epsilon-greedy (epsilon = {TABLE2_EPS})": test_policy(mk, eps_fn, N_TEST, rng_test),
    }
    # exact counterparts from the known law, as a sanity check on the simulation
    exact_pis = {"Greedy after exploring starts": mk.deterministic(np.array(es_g)),
                 f"epsilon-greedy (epsilon = {TABLE2_EPS})":
                     epsilon_policy(mk, np.array(eps_g), TABLE2_EPS)}
    for name, pi in exact_pis.items():
        tau, ph, pl = mk.exit_stats(pi)
        table[name]["exact"] = {"p_low": float(pl[mk.x0_idx]), "p_high": float(ph[mk.x0_idx]),
                                "mean_tau": float(tau[mk.x0_idx])}

    lines = ["policy,frac_low,frac_high,mean_tau,se_tau,exact_p_low,exact_p_high,exact_mean_tau"]
    for name, t in table.items():
        e = t["exact"]
        lines.append(f"{name},{t['frac_low']:.4f},{t['frac_high']:.4f},{t['mean_tau']:.2f},"
                     f"{t['se_tau']:.2f},{e['p_low']:.4f},{e['p_high']:.4f},{e['mean_tau']:.2f}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "task3_table2.csv").write_text("\n".join(lines) + "\n")

    save_json({
        "epsilons": EPSILONS, "n_episodes": N_EPISODES, "checkpoints": CHECKPOINTS,
        "n_test": N_TEST, "seeds": SEEDS, "v_star_x0": v_star_x0,
        "exploration_floor": {str(e): g for e, g in floors.items()},
        "tie_rule": "lowest action index (first portfolio in MENU); pi_0 = defensive",
        "exploring_start_distribution": "uniform over all feasible (x, a) pairs",
        "curves": {k.replace("$", "").replace("\\varepsilon", "epsilon"): v
                   for k, v in results.items()},
        "final_greedy_policies": {k.replace("$", "").replace("\\varepsilon", "epsilon"):
                                  [mk.names[a] for a in g] for k, g in finals.items()},
        "table2": table,
    }, "task3.json")

    print("\nExploration floor v* - v(eps-greedy around pi*): "
          + ", ".join(f"eps={e}: {g:.4f}" for e, g in floors.items()))
    print(f"\nTable 2 ({N_TEST} fresh episodes from x0 each; results/task3_table2.csv):")
    for name, t in table.items():
        e = t["exact"]
        print(f"  {name:<32} low {t['frac_low']:.4f}  high {t['frac_high']:.4f}  "
              f"mean tau {t['mean_tau']:.1f} (se {t['se_tau']:.1f})  sd(G) {t['sd_return']:.2f}  "
              f"[exact: low {e['p_low']:.4f}, high {e['p_high']:.4f}, tau {e['mean_tau']:.1f}]")


if __name__ == "__main__":
    main()
