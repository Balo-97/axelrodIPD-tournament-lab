"""Measure a trained agent against the field.

    python -m rl.evaluate                       # head-to-head, 20 random-end matches per opponent
    python -m rl.evaluate --tournament --seed 1 # plus the full 49-player tournament (slow)
    python -m rl.evaluate --agent ppo --tournament --seed 1   # the same for the PPO agent

Head-to-head scores estimate the agent's tournament score: the library ranks
by the mean, over opponents, of score per turn. The tournament run is the real
thing: axelrod.Tournament with all 48 strategies plus the agent, random ends,
writing every move so the app's engine can be checked against it.
"""

import argparse
import csv
import json
import os
import tempfile

import axelrod as axl
import numpy as np

from .agent import P_END, POLICY_PATH, PPO_POLICY_PATH, PPOPlayer, QTablePlayer, load_policy
from .field import FIELD, FIELD_IDS

# --agent: where the policy is, which table the player reads, and the app's id.
AGENTS = {
    "q": (POLICY_PATH, "q", QTablePlayer, "rlagent"),
    "ppo": (PPO_POLICY_PATH, "p", PPOPlayer, "ppoagent"),
}


def head_to_head(table, seeds, player=QTablePlayer):
    """Mean score per turn of the agent and of each opponent over random-end matches."""
    rows = []
    for field_id, factory in FIELD:
        agent, other, agent_coop, other_coop, turns = [], [], [], [], []
        for seed in seeds:
            match = axl.Match((player(table), factory()), prob_end=P_END, seed=seed)
            match.play()
            per_turn = match.final_score_per_turn()
            coops = match.normalised_cooperation()
            agent.append(per_turn[0])
            other.append(per_turn[1])
            agent_coop.append(coops[0])
            other_coop.append(coops[1])
            turns.append(len(match.result))
        rows.append(
            {
                "opponent": field_id,
                "agent": float(np.mean(agent)),
                "opponent_score": float(np.mean(other)),
                "agent_coop": float(np.mean(agent_coop)),
                "opponent_coop": float(np.mean(other_coop)),
                "turns": float(np.mean(turns)),
            }
        )
    return rows


def tournament(table, seed, repetitions=5, player=QTablePlayer, agent_id="rlagent"):
    """The full random-end tournament: 48 strategies plus the agent."""
    players = [factory() for _, factory in FIELD] + [player(table)]
    ids = FIELD_IDS + [agent_id]
    tour = axl.Tournament(players, prob_end=P_END, repetitions=repetitions, seed=seed)
    handle, filename = tempfile.mkstemp(suffix=".csv")
    os.close(handle)
    try:
        results = tour.play(filename=filename, progress_bar=False)
        moves = {}
        with open(filename, newline="") as f:
            for row in csv.DictReader(f):
                key = f"{row['Player index']},{row['Opponent index']},{row['Repetition']}"
                moves.setdefault(key, []).append(row["Actions"])
    finally:
        os.remove(filename)
    return {
        "seed": seed,
        "repetitions": repetitions,
        "ids": ids,
        "ranking": [ids[i] for i in results.ranking],
        "median_scores": [float(np.median(s)) for s in results.normalised_scores],
        "normalised_scores": results.normalised_scores,
        "wins": results.wins,
        "moves": moves,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", type=int, default=20, help="head-to-head matches per opponent")
    parser.add_argument("--tournament", action="store_true", help="also run the full tournament")
    parser.add_argument("--seed", type=int, default=1, help="tournament seed")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--agent", choices=sorted(AGENTS), default="q")
    args = parser.parse_args()

    policy_path, table_key, player, agent_id = AGENTS[args.agent]
    table = load_policy(policy_path)[table_key]
    rows = head_to_head(table, range(1, args.seeds + 1), player)
    estimate = float(np.mean([row["agent"] for row in rows]))
    out = {"head_to_head": rows, "estimated_score": estimate}
    print(f"estimated tournament score {estimate:.3f} per turn (mean over {len(rows)} opponents)")
    for row in sorted(rows, key=lambda r: r["agent"])[:8]:
        print(f"  weakest: {row['opponent']:<18} agent {row['agent']:.3f}  opponent {row['opponent_score']:.3f}")

    if args.tournament:
        result = tournament(table, args.seed, args.repetitions, player, agent_id)
        rank = result["ranking"].index(agent_id) + 1
        score = result["median_scores"][result["ids"].index(agent_id)]
        print(f"tournament seed {args.seed}: agent ranked {rank} of {len(result['ids'])} with {score:.3f} per turn")
        print("top 5:", ", ".join(f"{i} {result['median_scores'][result['ids'].index(i)]:.3f}" for i in result["ranking"][:5]))
        out["tournament"] = result

    path = policy_path.parent / "evaluation.json"
    path.write_text(json.dumps(out, default=lambda value: value.item()))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
