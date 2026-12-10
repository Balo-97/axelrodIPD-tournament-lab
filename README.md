# Axelrod Tournament Lab

Recreate Axelrod's second Prisoner's Dilemma tournament in your browser, watch any match move
by move, and see how two reinforcement-learning agents trained against the field play it.

- **Play with it:** <https://balo-97.github.io/axelrodIPD-tournament-lab/>
- **How it works** (the game, the agents, their lookup tables, the z-transforms):
  <https://balo-97.github.io/axelrodIPD-tournament-lab/guide.html>
- **Learning Agents Report:** <https://balo-97.github.io/axelrodIPD-tournament-lab/report/>

The app is plain HTML and JavaScript with no build step and nothing to install. To run it
locally, open `index.html` in a browser.

## What you can do

- **Tournament.** Pick a roster (or a preset), choose a fixed match length or Axelrod's random
  end, repetitions, noise, seed and payoffs, and run the round robin. The results show the
  ranking with each strategy's spread and cooperation rate, every pairing as a heat map (click a
  cell to watch that match), and how closely the run reproduces Axelrod's reported order.
- **Match.** Pit any two strategies against each other and step through the moves, the running
  score, the score gap and each side's cooperation. "Across seeds" replays the pairing with 200
  seeds.
- **Strategies.** Notes on all 50 players, searchable by name, author or tournament code.
- **Learning agents.** A tabular Q-learning agent and a PPO agent, trained against all 48
  strategies, are in the roster under "Reinforcement learning" (off by default; the "All"
  preset includes them).

## Roster

The default roster has 40 strategies:

- **Axelrod's second tournament, top 20 by reported rank (1980b):** Tit For Tat (K92R),
  Champion (K61R), Borufsen (K42R), Cave (K49R), WmAdams (K44R), Graaskamp & Katzen (K60R),
  Weiner (K41R), Harrington (K75R), Tideman & Chieruzzi (K84R), Kluepfel (K32R),
  Getzler (K35R), Leyvraz (K68R), White (K72R), Eatherley (K46R), Black (K83R),
  Richard Hufford (K47R), Yamachi (K64R), Colbert (K51R), Mauk (K78R), Mikkelson (K66R).
- **More second-tournament entries (optional):** the other 10 of the 63 entries the library
  implements. Rowsam (K58R, 21st), Appold (K88R, 22nd), Grisell's Go By Majority (K31R, 23rd),
  Feathers' Tranquilizer (K67R, 27th), Grofman (K86R, 28th), Revised Downing (K59R, 40th) and
  Gladstein's TESTER (K76R, 46th) are off by default. Maynard Smith's Tit For 2 Tats (K90R,
  24th), Friedman's Grudger (K34R, 52nd) and RANDOM (K93R, 62nd) are on, because they are
  also Stewart & Plotkin strategies. The "Axelrod all 30" preset runs every implemented entry.
- **Gradual.** Original Gradual (Beaufils et al. 1997) is available but off by default.
- **Stewart & Plotkin 2012:** Cooperator, Defector, ZD-Extort-2, Hard Go By Majority,
  Joss, Hard Tit For Tat, Hard Tit For 2 Tats, Tit For Tat, Grudger, GTFT,
  Tit For 2 Tats, Win-Stay Lose-Shift, Random, ZD-GTFT-2, Calculator, Prober, Prober 2,
  Prober 3, Hard Prober, Naive Prober.
- **Reinforcement learning (optional):** the Q-learning agent and the PPO agent.

## Fidelity to the Python library

Every strategy except Mauk is a line-by-line port of the
[axelrod](https://github.com/Axelrod-Python/Axelrod) library (dev branch, 4.14.0). The
engine reuses the library's random number chain (numpy's MT19937 with legacy seeding), so
the same seed gives the same moves: `axl.Match(players, turns, noise=..., seed=s)` matches
the Match view, and `axl.Tournament(players, turns=200, repetitions=5, seed=s)` matches the
Tournament view, down to the normalised scores, wins and ranking, as long as the players are
listed in the same order and Mauk is left out (pairing seeds depend on the roster).

Two library behaviours are kept on purpose:

- GTFT takes its forgiveness probability from the standard payoffs (1/3) even when a
  tournament uses other payoffs.
- Ranking ties are broken the way the library breaks them, which needs pandas'
  compensated summation when averaging scores.

Mauk (K78R) is not in the library. His Fortran entry calls `GRASR`, Graaskamp's
first-tournament program, so `js/strategies.js` translates
[grasr.f](https://github.com/Axelrod-Python/TourExec/blob/master/src/strategies/grasr.f).

## Learning agents

Two agents were trained in Python against the axelrod library and all 48 strategies, with
Axelrod's random end (each move ends the match with chance p = 0.00346), and then frozen. The
app plays both move for move like Python: in a 49-player reference tournament every one of the
6,125 matches agrees. The [guide](https://balo-97.github.io/axelrodIPD-tournament-lab/guide.html)
explains how they learn and decide in plain language; the reports give every number.

| | Q-learning agent | PPO agent |
| --- | --- | --- |
| Keeps per state | two Q-values, Q(C) and Q(D) | a probability of cooperating and a value V |
| Plays | the move with the higher Q | C with its state's probability |
| Average score against the field | 2.896 per turn | 2.953 per turn |
| Tournaments won, seeds 1–30 / 101–130 | 13 / 8 of 30 | 30 / 30 of 30 |

Both read the same state before each move:

- **phase:** turn number in buckets 1–10, 11–40, 41–100, 101+;
- **trust:** the opponent's cooperation rate so far, high (≥ 0.9), mid (≥ 0.6) or low;
- **reciprocity:** R if P(opponent C after agent C) − P(opponent C after agent D) ≥ 0.5,
  otherwise U;
- **last two rounds:** both players' moves, e.g. `CC CD`.

The number of moves left is unknowable under a random end: the expected remainder is always
1/p ≈ 289. So it is not in the state; it enters as the discount γ = 1 − p. Values are in
points per turn. Each training episode is one full random-end match against an opponent drawn
at random from the 48; tournaments are only used to test the frozen agents.

### Q-learning agent

`rl/train.py` trains a tabular Q-learning agent. The app plays it as "Q-learning agent".

Set up, train (32 seeds, 16 at a time, keeping the best on held-out validation matches),
evaluate and build the reports:

```bash
python -m venv .venv
```

```bash
.venv\Scripts\python -m pip install -r requirements.txt
```

```bash
.venv\Scripts\python -m rl.train --seeds 1-32 --jobs 16
```

```bash
.venv\Scripts\python -m rl.evaluate --tournament --seed 1
```

```bash
node tests/agent_tournaments.js 30
```

```bash
node tests/agent_tournaments.js 30 101
```

```bash
.venv\Scripts\python -m rl.report
```

```bash
.venv\Scripts\python -m rl.paper
```

`rl.paper` writes the numbers, tables and figures of the LaTeX report. Compile it in
`report/tex` with any LaTeX engine, for example `latexmk -pdf agent_report.tex` or
`tectonic agent_report.tex`, or upload `report/agent_report_tex.zip` to Overleaf.

```bash
node tests/check_agent_parity.js
```

| Output | Contents |
| --- | --- |
| `rl/out/policy.json` | The chosen Q-table, visit counts, settings and every seed's validation score |
| `js/agent_policy.js` | The same policy as a script the app loads |
| `rl/out/evaluation.json` | Head-to-head scores and the full Python tournament, move by move |
| `rl/out/robustness.json` | The agent's rank in random-end tournaments over 30 seeds |
| `rl/out/robustness-101.json` | The same over fresh seeds 101–130 |
| `report/index.html` | Lookup table, payoff tables, z-transform, poles, s-plane and spectra |
| `report/lookup_table.csv` | Every state's Q-values, action and visit count |
| `report/tex/agent_report.tex` | LaTeX report: method, reward weights, lookup table, error measures |
| `report/tex/generated/`, `report/tex/figures/` | Its numbers, tables and figures (written by `rl.paper`) |

The individual training runs (`rl/out/runs/`, `rl/out/ppo/runs/`, `rl/out/ppo/pilot/`) are
not in the repository; the commands above recreate them.

### PPO agent

`rl/ppo.py` trains a second agent on the same state with proximal policy optimisation
(PPO). Instead of two Q-values it keeps, for each state, a probability of cooperating,
P(C | s) = σ(θ_s), and a value V(s). It learns them from batches of random-end matches with
PPO's clipped objective and generalised advantage estimates, then plays by sampling from the
probabilities, so it can mix C and D where different opponents look alike. The app plays it
as "PPO agent", move for move like Python. Runs save checkpoints: if a command is stopped,
running it again skips finished runs and resumes the rest.

Train (best of 32 runs on the same validation matches), evaluate and rank it:

```bash
.venv\Scripts\python -m rl.ppo --seeds 1-32 --jobs 32
```

```bash
.venv\Scripts\python -m rl.evaluate --agent ppo --tournament --seed 1
```

```bash
node tests/check_agent_parity.js rl/out/ppo/evaluation.json
```

```bash
node tests/agent_tournaments.js 30 1 ppoagent
```

```bash
node tests/agent_tournaments.js 30 101 ppoagent
```

`rl.report` and `rl.paper` then add the PPO agent and its comparison with the Q-learning
agent to both reports.

| Output | Contents |
| --- | --- |
| `rl/out/ppo/policy.json` | The chosen policy: P(C), logits, values and visits per state, settings, every run's score |
| `js/ppo_policy.js` | The same policy as a script the app loads |
| `rl/out/ppo/evaluation.json`, `robustness*.json` | Head-to-head scores, the Python tournament and multi-seed ranks |
| `rl/out/ppo/groups.json` | Every run's validation score per opponent, and the transplant test that explains why the runs fall into two groups (written by `rl.report`, reused until the runs change) |
| `report/ppo_table.csv` | Every state's P(C), value and visit count |

## Checking against the library

`tests/` replays four reference tournaments (default, noisy, random match length, custom
payoffs) and four single matches from the Python library and compares every move:

```bash
python tests/reference_tournament.py tests/reference.json
```

```bash
node tests/check_against_library.js tests/reference.json
```

The Python side can take more than ten minutes. The library's install pulls in PyTorch,
which only its attention-based strategy uses. On Windows, install `axelrod` with `--no-deps`
plus its other dependencies if PyTorch's long file paths fail to install.

## Files

| Path | Contents |
| --- | --- |
| `index.html` | The app: page markup and styles |
| `guide.html` | How it works: the game, the lab and the learning agents in plain language |
| `js/engine.js` | Random numbers, game, Match, Tournament and result summaries |
| `js/strategies.js` | The 48 strategies, the two agents' mirrors and their descriptions |
| `js/agent_policy.js`, `js/ppo_policy.js` | The trained agents' policies (generated) |
| `js/app.js` | Tournament runner, match viewer and strategy notes |
| `rl/` | Learning agents: field, Mauk port, Q-learning and PPO training, evaluation, transforms, reports |
| `report/` | HTML report on the agents, its CSV tables, and the LaTeX report in `report/tex/` |
| `RLIPD.pdf` | The LaTeX report compiled (an earlier version covering the Q-learning agent only) |
| `tests/` | Parity checks against the Python library and the trained agents |

The site is served by GitHub Pages straight from the repository root (`.nojekyll` turns off
Jekyll, so every file is served as is).

## Credits and license

The project is released under the [MIT license](LICENSE). The strategies are ported from the
[axelrod](https://github.com/Axelrod-Python/Axelrod) library and Mauk's entry from
[TourExec](https://github.com/Axelrod-Python/TourExec), both under the MIT license; their
notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

References: R. Axelrod, "More Effective Choice in the Prisoner's Dilemma", *Journal of Conflict
Resolution* 24(3), 1980. A. J. Stewart and J. B. Plotkin, "Extortion and cooperation in the
Prisoner's Dilemma", *PNAS* 109(26), 2012. B. Beaufils, J.-P. Delahaye and P. Mathieu, "Our
meeting with gradual", 1997.
