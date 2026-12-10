"""Train a tabular PPO agent against the 48-strategy field.

    python -m rl.ppo --seeds 1-16 --jobs 16          # sixteen runs in parallel, keep the best
    python -m rl.ppo --seeds 1-2 --tag lr2 --lr 2    # a pilot: written apart and never selected

The policy is a table over the Q-learning agent's states (rl/agent.py): one
logit per state, P(C | s) = sigmoid(theta_s). The critic is a table V(s) in
points per turn. Each update plays a batch of random-end matches with the
current policy against strategies drawn uniformly from the field, computes
generalised advantage estimates

    delta_t = (1 - GAMMA) r_t + GAMMA V(s_t+1) - V(s_t)
    A_t     = delta_t + GAMMA LAMBDA A_t+1

and takes a few epochs of gradient steps on PPO's clipped objective

    mean( min(rho_t A_t, clip(rho_t, 1 - EPS, 1 + EPS) A_t) ) + c mean( H(pi(. | s_t)) )

with rho_t = pi(a_t | s_t) / pi_old(a_t | s_t) and A normalised over the batch.
Standard PPO averages the gradient over the whole minibatch, so a state's step
shrinks with how often it is visited and rare states hardly learn. By default
each state's gradient is instead averaged over its own samples, with a floor
(--state-floor) so a state seen only a few times takes a smaller step;
--state-floor 0 gives the standard average.
As for Q-learning, the random end is priced in by GAMMA, so the last move of a
match bootstraps from V of the next state. Each state's value then moves toward
the batch mean of its lambda-returns A_t + V(s_t), with weight 1 - (1 - step)^n
for n samples: what n steps of that size toward a fixed target would do. The
learning rate and the entropy bonus c fall linearly over training.

The frozen agent samples every move from its learned probabilities, so it is
stochastic. Several runs are trained and the one with the best validation score
(the Q-learning agent's validation matches, seeds 1001-1020) is kept. Writes
rl/out/ppo/runs/seed-N/ for every run, then rl/out/ppo/policy.json,
rl/out/ppo/training_log.csv and js/ppo_policy.js for the chosen one.

A run saves a checkpoint every few minutes. Running the same command again
skips finished runs and resumes the others where they stopped, with the same
random numbers, so the result is the one an uninterrupted run would give.
"""

import argparse
import csv
import importlib
import json
import math
import os
import pickle
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import axelrod as axl
import numpy as np
from axelrod.match import sample_length
from scipy.signal import lfilter
from scipy.special import entr, expit

from .agent import (ACTIONS, GAMMA, P_END, PHASE_LABELS, PPO_POLICY_PATH, RECIPROCITY_LABELS, TRUST_LABELS,
                    Features, PPOPlayer, export_ppo_js, load_policy, save_ppo_policy)
from .evaluate import head_to_head
from .field import FIELD
from .train import GAME, PAYOFF, VALIDATION_SEEDS, _Seat, parse_seeds

RUNS = PPO_POLICY_PATH.parent / "runs"
PILOTS = PPO_POLICY_PATH.parent / "pilot"
STATES = len(PHASE_LABELS) * len(TRUST_LABELS) * len(RECIPROCITY_LABELS) * 21  # 21 values of the last two rounds
LOGIT_LIMIT = 20.0  # keeps P(C) within 2e-9 of 0 and 1
CHECKPOINT_EVERY = 300  # updates, a few minutes of training


def _final_score(interactions, game=None):
    """The library's compute_final_score, counting outcomes instead of scoring
    every move. Tranquilizer calls it on every move, which made it half of the
    training time; the totals, and so its moves, are identical."""
    counts = Counter(interactions)
    if not counts:
        return None
    scores = (game or GAME).scores
    return tuple(sum(n * scores[pair][i] for pair, n in counts.items()) for i in (0, 1))


# axelrod.strategies is also the name of a list in axelrod's namespace, so the
# module is fetched by name.
importlib.import_module("axelrod.strategies.axelrod_second").compute_final_score = _final_score


class Table:
    """Policy logits, values and visit counts, with states numbered as they are met."""

    def __init__(self, theta0, v0):
        self.index = {}
        self.theta = np.full(STATES, float(theta0))
        self.value = np.full(STATES, float(v0))
        self.visits = np.zeros((STATES, 2), dtype=np.int64)

    def id(self, key):
        i = self.index.get(key)
        if i is None:
            i = self.index[key] = len(self.index)
        return i

    def frozen(self):
        """The visited states' P(C), logits, values and visits, keyed by state."""
        keys = [key for key, i in self.index.items() if self.visits[i].sum()]
        rows = {key: self.index[key] for key in keys}
        return (
            {key: float(expit(self.theta[i])) for key, i in rows.items()},
            {key: float(self.theta[i]) for key, i in rows.items()},
            {key: float(self.value[i]) for key, i in rows.items()},
            {key: [int(n) for n in self.visits[i]] for key, i in rows.items()},
        )


def play_episode(table, rng, factory):
    """One random-end match with the current policy: states (one more than
    moves, for the bootstrap), actions (0 = C) and rewards."""
    opponent = factory()
    seat = _Seat()
    for player in (seat, opponent):
        player.set_match_attributes(length=float("inf"), game=GAME, noise=0)
    if axl.Classifiers["stochastic"](opponent):
        opponent.set_seed(int(rng.randint(0, 2**31 - 1)))
    turns = max(1, sample_length(P_END, rng.random_sample()))

    states = np.empty(turns + 1, dtype=np.int64)
    actions = np.empty(turns, dtype=np.int64)
    rewards = np.empty(turns)
    theta = table.theta
    features = Features()
    s = table.id(features.key())
    for t in range(turns):
        states[t] = s
        a = 0 if rng.random_sample() < 1.0 / (1.0 + math.exp(-theta[s])) else 1
        move = ACTIONS[a]
        reply = opponent.strategy(seat)
        seat.update_history(move, reply)
        opponent.update_history(reply, move)
        actions[t] = a
        rewards[t] = PAYOFF[(move, reply)]
        features.observe(move, reply)
        s = table.id(features.key())
    states[turns] = s
    return states, actions, rewards


def ppo_update(table, episodes, settings, progress, rng):
    """One PPO update from a batch of episodes; returns its diagnostics."""
    discount = GAMMA * settings["lambda"]
    parts = []
    for states, actions, rewards in episodes:
        v = table.value[states]
        delta = (1 - GAMMA) * rewards + GAMMA * v[1:] - v[:-1]
        advantage = lfilter([1.0], [1.0, -discount], delta[::-1])[::-1]
        parts.append((states[:-1], actions, advantage, advantage + v[:-1]))
    s, a, adv, ret = (np.concatenate(column) for column in zip(*parts))
    cooperate = a == 0
    p_old = expit(table.theta[s])
    pi_old = np.where(cooperate, p_old, 1 - p_old)
    norm = (adv - adv.mean()) / (adv.std() + 1e-8)

    lr = settings["lr"] * (1 - (1 - settings["lrEnd"]) * progress)
    c_ent = settings["entropy"][0] + (settings["entropy"][1] - settings["entropy"][0]) * progress
    clip = settings["clip"]
    clipped = 0
    for _ in range(settings["epochs"]):
        for chunk in np.array_split(rng.permutation(len(s)), settings["minibatches"]):
            ss, coop, aa = s[chunk], cooperate[chunk], norm[chunk]
            theta = table.theta[ss]
            p = expit(theta)
            ratio = np.where(coop, p, 1 - p) / pi_old[chunk]
            # The clipped objective's gradient is zero once the ratio has moved
            # past 1 +- clip in the direction the advantage favours.
            live = ((aa > 0) & (ratio < 1 + clip)) | ((aa < 0) & (ratio > 1 - clip))
            clipped += len(chunk) - int(live.sum())
            grad = np.where(live, aa * ratio * np.where(coop, 1 - p, -p), 0.0) - c_ent * theta * p * (1 - p)
            sums = np.bincount(ss, weights=grad, minlength=STATES)
            if settings["stateFloor"]:
                table.theta += lr * sums / np.maximum(np.bincount(ss, minlength=STATES), settings["stateFloor"])
            else:
                table.theta += lr * sums / len(chunk)
            np.clip(table.theta, -LOGIT_LIMIT, LOGIT_LIMIT, out=table.theta)

    counts = np.bincount(s, minlength=STATES)
    seen = counts > 0
    means = np.bincount(s, weights=ret, minlength=STATES)[seen] / counts[seen]
    table.value[seen] += (1 - (1 - settings["criticStep"]) ** counts[seen]) * (means - table.value[seen])
    np.add.at(table.visits, (s, a), 1)

    p_new = expit(table.theta[s])
    pi_new = np.where(cooperate, p_new, 1 - p_new)
    return {
        "samples": len(s),
        "lr": lr,
        "entropyBonus": c_ent,
        "clipFraction": clipped / (len(s) * settings["epochs"]),
        "kl": float(np.mean(np.log(pi_old) - np.log(pi_new))),
        "advantageSd": float(adv.std()),
    }


def comparable(settings):
    return {k: v for k, v in settings.items() if k != "reportEvery"}


def save_checkpoint(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with open(partial, "wb") as f:
        pickle.dump(state, f)
    os.replace(partial, path)


def load_checkpoint(path, settings):
    """A saved run with the same settings, or None."""
    if not path.exists():
        return None
    with open(path, "rb") as f:
        state = pickle.load(f)
    return state if state["settings"] == comparable(settings) else None


def train(settings, seed, report_every=0, checkpoint=None):
    state = load_checkpoint(checkpoint, settings) if checkpoint else None
    if state:
        rng = np.random.RandomState()
        rng.set_state(state["rng"])
        table, log, updates, played, spent = state["table"], state["log"], state["updates"], state["played"], state["seconds"]
        print(f"seed {seed}: resuming at episode {played}", flush=True)
    else:
        rng = np.random.RandomState(seed)
        table = Table(settings["theta0"], settings["v0"])
        log, updates, played, spent = [], [], 0, 0.0
    started = time.time()
    total = settings["episodes"]
    while played < total:
        progress = played / total
        batch = []
        for _ in range(min(settings["batch"], total - played)):
            opponent_id, factory = FIELD[rng.randint(len(FIELD))]
            states, actions, rewards = play_episode(table, rng, factory)
            p = expit(table.theta[states[:-1]])
            log.append((played, opponent_id, len(rewards), float(rewards.mean()), float(np.mean(entr(p) + entr(1 - p)))))
            batch.append((states, actions, rewards))
            played += 1
        stats = ppo_update(table, batch, settings, progress, rng)
        updates.append(dict(stats, episodes=played))
        if report_every and len(updates) % report_every == 0:
            recent = [row[3] for row in log[-report_every * settings["batch"]:]]
            print(f"seed {seed}: episode {played:>7}  reward/turn {np.mean(recent):.3f}  entropy {log[-1][4]:.3f}"
                  f"  clip {stats['clipFraction']:.3f}  states {len(table.index)}  {spent + time.time() - started:.0f} s",
                  flush=True)
        if checkpoint and len(updates) % CHECKPOINT_EVERY == 0 and played < total:
            save_checkpoint(checkpoint, {"settings": comparable(settings), "rng": rng.get_state(), "table": table,
                                         "log": log, "updates": updates, "played": played,
                                         "seconds": spent + time.time() - started})
    return table, log, updates, spent + time.time() - started


def validation_score(probabilities):
    """Mean score per turn over the field on the validation seeds."""
    rows = head_to_head(probabilities, VALIDATION_SEEDS, PPOPlayer)
    return float(np.mean([row["agent"] for row in rows])), rows


def run_one(args):
    seed, settings, out = args
    run_dir = out / f"seed-{seed}"
    checkpoint = run_dir / "checkpoint.pkl"
    table, log, updates, elapsed = train(settings, seed, settings["reportEvery"], checkpoint)
    probabilities, logits, values, visits = table.frozen()
    save_ppo_policy(probabilities, logits, values, visits, dict(settings, seed=seed, seconds=round(elapsed, 1)),
                    run_dir / "policy.json")
    with open(run_dir / "training_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "opponent", "turns", "reward_per_turn", "entropy"])
        writer.writerows(log)
    with open(run_dir / "updates.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(updates[0]))
        writer.writeheader()
        writer.writerows(updates)
    score, _ = validation_score(probabilities)
    (run_dir / "validation.json").write_text(json.dumps({"seed": seed, "score": score, "states": len(probabilities)}))
    checkpoint.unlink(missing_ok=True)
    return seed, score, len(probabilities), elapsed


def all_runs(out=RUNS):
    """Validation scores of every run trained so far in `out`."""
    runs = []
    for path in out.glob("seed-*/validation.json"):
        info = json.loads(path.read_text())
        runs.append((info["seed"], info["score"]))
    return sorted(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--episodes", type=int, default=300000)
    parser.add_argument("--seeds", default="1", help="e.g. 1-8 or 1,3,5")
    parser.add_argument("--jobs", type=int, default=1, help="runs trained in parallel")
    parser.add_argument("--tag", default="", help="pilot name: runs go to rl/out/ppo/pilot/TAG and are not selected")
    parser.add_argument("--batch", type=int, default=32, help="matches per update")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--lam", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--lr", type=float, default=0.3, help="step size on the logits")
    parser.add_argument("--state-floor", type=int, default=25,
                        help="average each state's gradient over max(its samples, this); 0 = over the minibatch")
    parser.add_argument("--lr-end", type=float, default=0.0, help="final learning rate, as a fraction of --lr")
    parser.add_argument("--entropy-start", type=float, default=0.01)
    parser.add_argument("--entropy-end", type=float, default=0.0)
    parser.add_argument("--theta0", type=float, default=0.0, help="initial logit of every state")
    parser.add_argument("--v0", type=float, default=3.0, help="initial value of every state")
    parser.add_argument("--critic-step", type=float, default=1e-3)
    parser.add_argument("--report-every", type=int, default=0, help="print every N updates")
    args = parser.parse_args()

    settings = {
        "algorithm": "tabular PPO (clipped objective, GAE, tabular critic), sampling policy, frozen after training",
        "episodes": args.episodes,
        "batch": args.batch,
        "epochs": args.epochs,
        "minibatches": args.minibatches,
        "clip": args.clip,
        "lambda": args.lam,
        "lr": args.lr,
        "stateFloor": args.state_floor,
        "lrEnd": args.lr_end,
        "entropy": [args.entropy_start, args.entropy_end],
        "theta0": args.theta0,
        "v0": args.v0,
        "criticStep": args.critic_step,
        "gamma": GAMMA,
        "pEnd": P_END,
        "field": [field_id for field_id, _ in FIELD],
        "axelrod": axl.__version__,
        "reportEvery": args.report_every,
    }
    out = PILOTS / args.tag if args.tag else RUNS
    seeds = [seed for seed in parse_seeds(args.seeds) if not (out / f"seed-{seed}" / "validation.json").exists()]
    finished = sorted(set(parse_seeds(args.seeds)) - set(seeds))
    if finished:
        print(f"already trained, skipped: seeds {', '.join(map(str, finished))}", flush=True)
    started = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(run_one, [(seed, settings, out) for seed in seeds]))
    for seed, score, states, elapsed in sorted(results):
        print(f"seed {seed}: validation score {score:.4f} per turn, {states} states, trained in {elapsed:.0f} s")
    if args.tag:
        scores = [score for _, score in all_runs(out)]
        print(f"pilot {args.tag}: mean validation score {np.mean(scores):.4f}, best {max(scores):.4f}")
        return

    # Choose among every run on disk, so batches trained separately compete.
    runs = all_runs()
    best_seed, best_score = max(runs, key=lambda r: r[1])
    best_dir = RUNS / f"seed-{best_seed}"
    shutil.copy(best_dir / "policy.json", PPO_POLICY_PATH)
    shutil.copy(best_dir / "training_log.csv", PPO_POLICY_PATH.parent / "training_log.csv")
    shutil.copy(best_dir / "updates.csv", PPO_POLICY_PATH.parent / "updates.csv")
    policy = load_policy(PPO_POLICY_PATH)
    policy["settings"]["selection"] = {
        "validationSeeds": [VALIDATION_SEEDS.start, VALIDATION_SEEDS.stop - 1],
        "runs": {str(seed): round(score, 4) for seed, score in runs},
        "chosen": best_seed,
    }
    PPO_POLICY_PATH.write_text(json.dumps(policy, indent=1))
    export_ppo_js(policy)
    print(f"kept seed {best_seed} ({best_score:.4f} per turn); wrote {PPO_POLICY_PATH} and js/ppo_policy.js "
          f"after {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
