"""Train the agent with tabular Q-learning against the 48-strategy field.

    python -m rl.train --seeds 1-8 --jobs 8      # eight runs in parallel, keep the best
    python -m rl.train --seeds 3 --episodes 50000

Each episode is one match against a strategy drawn uniformly from the field,
with Axelrod's random end: the match stops after each move with chance P_END.
The agent explores epsilon-greedily (epsilon falls linearly over training)
and after every move updates

    Q(s, a) += alpha * ((1 - GAMMA) * r + GAMMA * max_a' Q(s', a') - Q(s, a))

with Q in points per turn. The random end is already priced in by GAMMA, so the
last move of a match still bootstraps from the next state rather than treating
the end as terminal. The learning rate falls with each state-action pair's
visits, alpha = n ** -power, so late updates average over many opponents.

Runs that start from different seeds can settle on different policies, so
several are trained and the one with the best mean score per turn on held-out
validation matches (seeds 1001-1020, never used for training or for the
reported tournaments) is kept. Writes rl/out/runs/seed-N/ for every run, then
rl/out/policy.json (with every run's validation score), rl/out/training_log.csv
and js/agent_policy.js for the chosen one.
"""

import argparse
import csv
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import axelrod as axl
import numpy as np
from axelrod.match import sample_length

from .agent import ACTIONS, GAMMA, P_END, POLICY_PATH, Features, export_js, load_policy, save_policy
from .field import FIELD

GAME = axl.Game()
PAYOFF = {(a, b): GAME.score((a, b))[0] for a in ACTIONS for b in ACTIONS}
Q_INIT = 3.0  # mutual cooperation, in points per turn
RUNS = POLICY_PATH.parent / "runs"
VALIDATION_SEEDS = range(1001, 1021)


class _Seat(axl.Player):
    """The agent's seat at the table: it only holds the history the opponent reads."""

    name = "Q-learning agent (training)"
    classifier = {
        "memory_depth": float("inf"),
        "stochastic": False,
        "long_run_time": False,
        "inspects_source": False,
        "manipulates_source": False,
        "manipulates_state": False,
    }

    def strategy(self, opponent):
        raise NotImplementedError("the training loop chooses the moves")


def train(episodes, seed, eps_start, eps_end, alpha_power, alpha_min=0.0, report_every=0):
    rng = np.random.RandomState(seed)
    q = {}
    visits = {}
    log = []
    started = time.time()
    for episode in range(episodes):
        eps = eps_start + (eps_end - eps_start) * episode / max(1, episodes - 1)
        opponent_id, factory = FIELD[rng.randint(len(FIELD))]
        opponent = factory()
        seat = _Seat()
        for player in (seat, opponent):
            player.set_match_attributes(length=float("inf"), game=GAME, noise=0)
        if axl.Classifiers["stochastic"](opponent):
            opponent.set_seed(int(rng.randint(0, 2**31 - 1)))
        turns = max(1, sample_length(P_END, rng.random_sample()))

        features = Features()
        key = features.key()
        total = 0
        for _ in range(turns):
            values = q.setdefault(key, [Q_INIT, Q_INIT])
            counts = visits.setdefault(key, [0, 0])
            if rng.random_sample() < eps:
                a = rng.randint(2)
            else:
                a = 0 if values[0] >= values[1] else 1
            move = ACTIONS[a]
            reply = opponent.strategy(seat)
            seat.update_history(move, reply)
            opponent.update_history(reply, move)
            reward = PAYOFF[(move, reply)]
            total += reward

            features.observe(move, reply)
            next_key = features.key()
            next_values = q.setdefault(next_key, [Q_INIT, Q_INIT])
            counts[a] += 1
            alpha = max(alpha_min, counts[a] ** -alpha_power)
            values[a] += alpha * ((1 - GAMMA) * reward + GAMMA * max(next_values) - values[a])
            key = next_key
        log.append((episode, opponent_id, turns, total / turns, eps))

        if report_every and (episode + 1) % report_every == 0:
            recent = [row[3] for row in log[-report_every:]]
            print(f"seed {seed}: episode {episode + 1:>7}  eps {eps:.3f}  reward/turn {np.mean(recent):.3f}"
                  f"  states {len(q)}  {time.time() - started:.0f} s", flush=True)
    return q, visits, log, time.time() - started


def validation_score(table):
    """Mean score per turn over the field on the validation seeds."""
    from .evaluate import head_to_head

    rows = head_to_head(table, VALIDATION_SEEDS)
    return float(np.mean([row["agent"] for row in rows])), rows


def run_one(args):
    seed, settings = args
    q, visits, log, elapsed = train(settings["episodes"], seed, *settings["epsilon"], settings["alphaPower"],
                                    settings["alphaMin"], report_every=settings["reportEvery"])
    run_dir = RUNS / f"seed-{seed}"
    run_settings = dict(settings, seed=seed, seconds=round(elapsed, 1))
    save_policy(q, visits, run_settings, run_dir / "policy.json")
    with open(run_dir / "training_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "opponent", "turns", "reward_per_turn", "epsilon"])
        writer.writerows(log)
    score, _ = validation_score(q)
    (run_dir / "validation.json").write_text(json.dumps({"seed": seed, "score": score, "states": len(q)}))
    return seed, score, len(q), elapsed


def all_runs():
    """Validation scores of every run trained so far, from rl/out/runs/seed-N/."""
    runs = []
    for path in RUNS.glob("seed-*/validation.json"):
        info = json.loads(path.read_text())
        runs.append((info["seed"], info["score"]))
    return sorted(runs)


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        seeds.extend(range(int(lo), int(hi or lo) + 1))
    return seeds


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--episodes", type=int, default=300000)
    parser.add_argument("--seeds", default="1", help="e.g. 1-8 or 1,3,5")
    parser.add_argument("--jobs", type=int, default=1, help="runs trained in parallel")
    parser.add_argument("--eps-start", type=float, default=0.2)
    parser.add_argument("--eps-end", type=float, default=0.01)
    parser.add_argument("--alpha-power", type=float, default=0.7)
    parser.add_argument("--alpha-min", type=float, default=0.0)
    parser.add_argument("--report-every", type=int, default=0)
    args = parser.parse_args()

    settings = {
        "algorithm": "tabular Q-learning, epsilon-greedy, frozen after training",
        "episodes": args.episodes,
        "epsilon": [args.eps_start, args.eps_end],
        "alphaPower": args.alpha_power,
        "alphaMin": args.alpha_min,
        "gamma": GAMMA,
        "pEnd": P_END,
        "qInit": Q_INIT,
        "field": [field_id for field_id, _ in FIELD],
        "axelrod": axl.__version__,
        "reportEvery": args.report_every,
    }
    seeds = parse_seeds(args.seeds)
    started = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(run_one, [(seed, settings) for seed in seeds]))
    for seed, score, states, elapsed in sorted(results):
        print(f"seed {seed}: validation score {score:.4f} per turn, {states} states, trained in {elapsed:.0f} s")

    # Choose among every run on disk, so batches trained separately compete.
    runs = all_runs()
    best_seed, best_score = max(runs, key=lambda r: r[1])
    best_dir = RUNS / f"seed-{best_seed}"
    shutil.copy(best_dir / "policy.json", POLICY_PATH)
    shutil.copy(best_dir / "training_log.csv", POLICY_PATH.parent / "training_log.csv")
    policy = load_policy()
    policy["settings"]["selection"] = {
        "validationSeeds": [VALIDATION_SEEDS.start, VALIDATION_SEEDS.stop - 1],
        "runs": {str(seed): round(score, 4) for seed, score in runs},
        "chosen": best_seed,
    }
    POLICY_PATH.write_text(json.dumps(policy, indent=1))
    export_js(policy)
    print(f"kept seed {best_seed} ({best_score:.4f} per turn); wrote {POLICY_PATH} and js/agent_policy.js "
          f"after {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
