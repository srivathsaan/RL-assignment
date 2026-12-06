# MH6832 Assignment 1 — Portfolio optimisation in a binomial market

Value iteration, policy iteration and first-visit Monte Carlo control on a finite,
time-homogeneous MDP: a 10-stock binomial market, a whole-dollar wealth grid with
absorbing `Low`/`High` exits, a finite portfolio menu and CARA weekly utility.

## Repository layout

```
src/
  market.py                  shared MDP: market, grid, menu, exact kernel, checks
  task1_value_iteration.py   Task 1 -> figures/value_iteration.pdf
  task2_policy_iteration.py  Task 2 -> figures/policy_iteration.pdf, Table 1
  task3_monte_carlo.py       Task 3 -> figures/exploration_sensitivity.pdf, Table 2
figures/                     generated plots (used by the report)
results/                     generated numbers (JSON / CSV) quoted in the report
report/report.tex            2-page report (LaTeX template)
```

## Setup

Requires Python 3.10+ (tested on macOS with Python 3.14, numpy 2.5, matplotlib 3.11).
No LaTeX is needed to run the code.

**macOS / Linux** (Terminal):

```bash
git clone https://github.com/srivathsaan/RL-assignment.git
cd RL-assignment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If `python3` is missing on macOS, install it from https://www.python.org/downloads/
or with Homebrew (`brew install python`).

**Windows** (PowerShell):

```powershell
git clone https://github.com/srivathsaan/RL-assignment.git
cd RL-assignment
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

After activation, `python` refers to the environment's interpreter on every platform,
so the commands below are the same everywhere.

## Reproduce the results

Run from the repository root (the `RL-assignment` folder). **Each task is
self-contained and can be run on its own, in any order.** Task 2 recomputes Task 1
for its comparison, and Task 3 recomputes the policy-iteration benchmark `v*`.

```bash
python src/task1_value_iteration.py   # Task 1 -> Figure 1
python src/task2_policy_iteration.py  # Task 2 -> Figure 2 and Table 1
python src/task3_monte_carlo.py       # Task 3 -> Figure 3 and Table 2
python src/market.py                  # optional: market summary and requirement checks
```

Each script prints its key numbers, overwrites its figure in `figures/` (PDF plus a
PNG preview) and writes its numbers to `results/`. All randomness uses fixed seeds
(`SEED = 6832` in `src/market.py`; Task 3 uses 6833-6836), so every run reproduces the
report exactly. Run times on a laptop: Task 1 about 1 s, Task 2 about 2 s, Task 3
about 25 s.

### What to check against the report

| Command | Figure / table produced | Printed output that must match the report |
|---|---|---|
| `python src/task1_value_iteration.py` | `figures/value_iteration.pdf` = **Figure 1** | `K = 280 sweeps`, `v_K(x0) = 16.862925`, `greedy portfolio at x0 = defensive` |
| `python src/task2_policy_iteration.py` | `figures/policy_iteration.pdf` = **Figure 2**; `results/task2_table1.csv` = **Table 1** | rounds `16.828412 -> 16.861218 -> 16.862925`, `max \|v_PI - v_VI\| = 1.23e-07`, `policy differences vs Task 1: none` |
| `python src/task3_monte_carlo.py` | `figures/exploration_sensitivity.pdf` = **Figure 3**; `results/task3_table2.csv` = **Table 2** | final gaps `0.1781` (exploring starts), `0.3226` (eps = 0.05), `0.5476` (eps = 0.2); Table 2 `low 0.0004 high 0.9996 mean tau 91.1` and `low 0.0036 high 0.9964 mean tau 87.8` |

To rebuild the report after running the tasks: `cd report && pdflatex report.tex`.

## The model

| Item | Choice |
|---|---|
| Stocks | d = 10; up probabilities 0.45, 0.47, ..., 0.63 (pairwise distinct) |
| Returns | r⁺ from +10.0% to +1.6%, r⁻ from −5.5% to −1.3% (riskier stocks first) |
| Grid | G = {80, 81, ..., 119}, L = 80, x0 = 100, H = 120 (m = 40 states) + `Low`, `High` |
| Menu | 5 portfolios, each investing $80 = L: defensive, equal, income, growth, aggressive |
| Utility | U(y) = 1 − exp(−0.02 y) |
| Discount | γ = 0.95 per week |

`python src/market.py` prints every requirement check from the brief, the per-stock
and per-portfolio mean/variance, and an exact episode-length pilot (worst-case
expected exit time over all deterministic policies: about 108 weeks from x0).

Expectations under the known law (Tasks 1–2 and the policy evaluations in Task 3)
enumerate all 2¹⁰ = 1024 joint up/down outcomes exactly.

## Tasks

- **Task 1 (value iteration).** Synchronous sweeps `v_{k+1} = B* v_k` from `v_0 = 0`
  with exact expectations, terminal values fixed at 0, stopping when
  `max_x |v_{k+1}(x) - v_k(x)| <= 1e-8`. Plots `v_k(x0)` per sweep and reports the
  final value and greedy portfolio at x0 (ties: lowest menu index).
  Result: 280 sweeps, `v(x0) = 16.862925`, greedy portfolio `defensive`.
- **Task 2 (policy iteration).** Starts from `defensive` in every state. Each round
  evaluates the policy exactly by solving `(I - γ P_π) v = R_π`, then improves
  greedily, keeping the current portfolio unless another is better by more than
  `1e-10`. Stops when the policy is unchanged. Compares with Task 1.
  Result: stable after 2 improvements, `v*(x0) = 16.862925`, max |v_PI − v_VI| = 1.2e-7,
  identical policies (no ties within 1e-6).
- **Task 3 (first-visit MC control).** Three runs of 50,000 training episodes on
  sampled returns, each from `q_0 = 0` with ties broken by the lowest menu index:
  exploring starts (`(X0, A0)` uniform over all 200 feasible pairs, then the greedy
  policy) and on-policy ε-greedy with ε = 0.05 and ε = 0.2 from x0. After each episode,
  first-visit sample means update `q` and the policy is improved at visited states.
  Frozen policies are evaluated exactly at n = 10, 100, 1000, 5000, 20000, 50000
  (Figure 3). Table 2 tests the final exploring-starts greedy policy and the final
  ε = 0.05 policy on 10,000 fresh episodes each from x0, and also prints the exact
  exit probabilities as a check on the simulator.

## Remark

- **Other students:** None. No other student's code or work was used.
- **AI assistance:** AI tools were used to assist with coding.
