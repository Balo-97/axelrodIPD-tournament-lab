"""Dump reference tournaments from the Python axelrod library.

check_against_library.js replays the same tournaments with the JavaScript
engine and compares every move. Usage:

    python tests/reference_tournament.py tests/reference.json
    node tests/check_against_library.js tests/reference.json

Mauk (K78R) is left out: the library does not implement it.
"""

import csv
import json
import os
import sys
import tempfile

import axelrod as axl

# Every strategy in the app except Mauk, in catalogue order.
ROSTER = [
    "TitForTat",
    "SecondByChampion",
    "SecondByBorufsen",
    "SecondByCave",
    "SecondByWmAdams",
    "SecondByGraaskampKatzen",
    "SecondByWeiner",
    "SecondByHarrington",
    "SecondByTidemanAndChieruzzi",
    "SecondByKluepfel",
    "SecondByGetzler",
    "SecondByLeyvraz",
    "SecondByWhite",
    "SecondByEatherley",
    "SecondByBlack",
    "SecondByRichardHufford",
    "SecondByYamachi",
    "SecondByColbert",
    "SecondByMikkelson",
    "SecondByRowsam",
    "SecondByAppold",
    "GoByMajority",
    "SecondByTranquilizer",
    "SecondByGrofman",
    "RevisedDowning",
    "SecondByGladstein",
    "Gradual",
    "OriginalGradual",
    "Cooperator",
    "Defector",
    "ZDExtort2",
    "HardGoByMajority",
    "FirstByJoss",
    "HardTitForTat",
    "HardTitFor2Tats",
    "Grudger",
    "GTFT",
    "TitFor2Tats",
    "WinStayLoseShift",
    "Random",
    "ZDGTFT2",
    "Calculator",
    "Prober",
    "Prober2",
    "Prober3",
    "HardProber",
    "NaiveProber",
]

CONFIGS = [
    {"name": "default", "turns": 200, "repetitions": 5, "seed": 1},
    {"name": "noise", "turns": 200, "repetitions": 3, "seed": 7, "noise": 0.05},
    {"name": "prob_end", "prob_end": 0.00346, "repetitions": 2, "seed": 3},
    {"name": "payoffs", "turns": 150, "repetitions": 2, "seed": 11, "game": [3, 0, 4, 1]},
]


def run(config):
    players = [getattr(axl, name)() for name in ROSTER]
    kwargs = {
        "turns": config.get("turns"),
        "prob_end": config.get("prob_end"),
        "repetitions": config["repetitions"],
        "noise": config.get("noise", 0),
        "seed": config["seed"],
    }
    if "game" in config:
        r, s, t, p = config["game"]
        kwargs["game"] = axl.Game(r=r, s=s, t=t, p=p)
    tournament = axl.Tournament(players, **kwargs)

    handle, filename = tempfile.mkstemp(suffix=".csv")
    os.close(handle)
    try:
        results = tournament.play(filename=filename, progress_bar=False)
        moves = {}
        with open(filename, newline="") as f:
            for row in csv.DictReader(f):
                i, j = int(row["Player index"]), int(row["Opponent index"])
                key = f"{i},{j},{row['Repetition']}"
                moves.setdefault(key, []).append(row["Actions"])
    finally:
        os.remove(filename)

    return {
        "config": config,
        "moves": moves,
        "normalised_scores": results.normalised_scores,
        "ranking": results.ranking,
        "payoff_matrix": results.payoff_matrix,
        "wins": results.wins,
        "cooperating_rating": results.cooperating_rating,
    }


def single_matches():
    """A few direct Match(...) calls, the way the app's Match view seeds them."""
    pairs = [
        ("SecondByHarrington", "Random", 200, 0, 5),
        ("SecondByChampion", "ZDExtort2", 200, 0, 1),
        ("Calculator", "TitForTat", 120, 0.1, 42),
        ("SecondByKluepfel", "SecondByTidemanAndChieruzzi", 300, 0.02, 2024),
        ("SecondByTranquilizer", "SecondByAppold", 300, 0.03, 99),
        ("RevisedDowning", "SecondByGladstein", 200, 0, 3),
        ("SecondByRowsam", "SecondByGrofman", 250, 0.05, 8),
    ]
    out = []
    for a, b, turns, noise, seed in pairs:
        match = axl.Match((getattr(axl, a)(), getattr(axl, b)()), turns=turns, noise=noise, seed=seed)
        interactions = match.play()
        out.append(
            {
                "players": [a, b],
                "turns": turns,
                "noise": noise,
                "seed": seed,
                "a": "".join(str(x) for x, _ in interactions),
                "b": "".join(str(y) for _, y in interactions),
            }
        )
    return out


def classifiers():
    info = {}
    for name in ROSTER:
        player = getattr(axl, name)()
        depth = player.classifier["memory_depth"]
        info[name] = {
            "stochastic": axl.Classifiers["stochastic"](player),
            "memory_depth": None if depth == float("inf") else depth,
            "name": str(player),
        }
    return info


if __name__ == "__main__":
    data = {
        "axelrod_version": axl.__version__,
        "roster": ROSTER,
        "classifiers": classifiers(),
        "tournaments": [run(config) for config in CONFIGS],
        "matches": single_matches(),
    }
    with open(sys.argv[1], "w") as f:
        # numpy scalars (e.g. win counts) are not JSON serialisable as-is.
        json.dump(data, f, default=lambda value: value.item())
    print("wrote", sys.argv[1])
