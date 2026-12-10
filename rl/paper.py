"""Generate the data behind the LaTeX report on the agent: report/tex/.

    python -m rl.paper

The main file report/tex/agent_report.tex is written by hand. This module
regenerates everything it includes from the training outputs, so the report
never quotes a number by copy and paste:

    report/tex/generated/numbers.tex  every quoted number, as a macro
    report/tex/generated/*.tex        tables: hyperparameters, runs, field,
                                      head-to-head, tournaments, error
                                      measures, key states, full lookup table
    report/tex/figures/*.pdf          vector figures

Compile in report/tex with any LaTeX engine, e.g.  latexmk -pdf agent_report.tex
or  tectonic agent_report.tex.

Error measures computed here, on long replays of the frozen agent against
every opponent (the agent never sees the length):

    Monte Carlo value error  Q(s, pi(s)) against the mean realised return
                             G_t = (1 - gamma) sum_k gamma^k r_(t+k) from s
    Bellman (TD) residual    delta_t = (1 - gamma) r_t + gamma max Q(s_(t+1)) - Q(s_t, a_t)
    overestimation           max Q(start) against the mean realised start value
    action gaps              |Q(s, C) - Q(s, D)| against the one-move reward scale
"""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import axelrod as axl
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import lfilter

from . import report as rp
from . import transforms as tf
from .agent import (ACTIONS, GAMMA, P_END, PHASE_LABELS, PHASES, POLICY_PATH, PPO_POLICY_PATH, ROOT, Features, PPOPlayer,
                    QTablePlayer, load_policy)
from .field import FIELD

TEX = ROOT / "report" / "tex"
GEN = TEX / "generated"
FIG = TEX / "figures"
OUT = POLICY_PATH.parent
PPO_OUT = PPO_POLICY_PATH.parent
GAME = axl.Game()
PAYOFF = np.array(rp.PAYOFF, dtype=float)  # agent's payoff in CC, CD, DC, DD
TAIL = 2000  # returns are only taken where gamma^TAIL bounds the cut-off tail

# id: (origin, code or label, author, rank reported in 1980, S&P label, S&P score rank)
FIELD_INFO = {
    "tft": ("Axelrod 1980, top 20", "K92R", "Anatol Rapoport", 1, "TFT", None),
    "champion": ("Axelrod 1980, top 20", "K61R", "Danny C Champion", 2, None, None),
    "borufsen": ("Axelrod 1980, top 20", "K42R", "Otto Borufsen", 3, None, None),
    "cave": ("Axelrod 1980, top 20", "K49R", "Rob Cave", 4, None, None),
    "wmadams": ("Axelrod 1980, top 20", "K44R", "William Adams", 5, None, None),
    "graaskampkatzen": ("Axelrod 1980, top 20", "K60R", "Jim Graaskamp, Ken Katzen", 6, None, None),
    "weiner": ("Axelrod 1980, top 20", "K41R", "Herb Weiner", 7, None, None),
    "harrington": ("Axelrod 1980, top 20", "K75R", "Paul D Harrington", 8, None, None),
    "tidemanchieruzzi": ("Axelrod 1980, top 20", "K84R", "T N Tideman, P Chieruzzi", 9, None, None),
    "kluepfel": ("Axelrod 1980, top 20", "K32R", "Charles Kluepfel", 10, None, None),
    "getzler": ("Axelrod 1980, top 20", "K35R", "Abraham Getzler", 11, None, None),
    "leyvraz": ("Axelrod 1980, top 20", "K68R", "Francois Leyvraz", 12, None, None),
    "white": ("Axelrod 1980, top 20", "K72R", "Edward C White Jr", 13, None, None),
    "eatherley": ("Axelrod 1980, top 20", "K46R", "Graham J Eatherley", 14, None, None),
    "black": ("Axelrod 1980, top 20", "K83R", "Paul E Black", 15, None, None),
    "richardhufford": ("Axelrod 1980, top 20", "K47R", "Richard Hufford", 16, None, None),
    "yamachi": ("Axelrod 1980, top 20", "K64R", "Brian Yamachi", 17, None, None),
    "colbert": ("Axelrod 1980, top 20", "K51R", "John William Colbert", 18, None, None),
    "mauk": ("Axelrod 1980, top 20", "K78R", "Fred Mauk", 19, None, None),
    "mikkelson": ("Axelrod 1980, top 20", "K66R", "Ray Mikkelson", 20, None, None),
    "rowsam": ("Axelrod 1980, other", "K58R", "Glen Rowsam", 21, None, None),
    "appold": ("Axelrod 1980, other", "K88R", "Scott Appold", 22, None, None),
    "gobymajority": ("Axelrod 1980, other", "K31R", "Gail Grisell", 23, None, None),
    "tranquilizer": ("Axelrod 1980, other", "K67R", "Craig Feathers", 27, None, None),
    "grofman": ("Axelrod 1980, other", "K86R", "Bernard Grofman", 28, None, None),
    "reviseddowning": ("Axelrod 1980, other", "K59R", "Leslie Downing", 40, None, None),
    "gladstein": ("Axelrod 1980, other", "K76R", "David Gladstein", 46, None, None),
    "gradual": ("Gradual", "", "Beaufils et al.", None, None, None),
    "originalgradual": ("Gradual", "", "Beaufils et al.", None, None, None),
    "cooperator": ("Stewart \\& Plotkin 2012", "", "", None, "ALLC", None),
    "defector": ("Stewart \\& Plotkin 2012", "", "", None, "ALLD", None),
    "zdextort2": ("Stewart \\& Plotkin 2012", "", "", None, "EXTORT-2", 18),
    "hardgobymajority": ("Stewart \\& Plotkin 2012", "", "", None, "HARD_MAJO", 13),
    "joss": ("Stewart \\& Plotkin 2012", "", "", None, "HARD_JOSS", 16),
    "hardtitfortat": ("Stewart \\& Plotkin 2012", "", "", None, "HARD_TFT", 12),
    "hardtitfor2tats": ("Stewart \\& Plotkin 2012", "", "", None, "HARD_TF2T", 6),
    "grudger": ("Stewart \\& Plotkin 2012", "K34R", "James W Friedman", 52, "GRIM", 10),
    "gtft": ("Stewart \\& Plotkin 2012", "", "", None, "GTFT", 2),
    "titfor2tats": ("Stewart \\& Plotkin 2012", "K90R", "John Maynard Smith", 24, "TF2T", 3),
    "wsls": ("Stewart \\& Plotkin 2012", "", "", None, "WSLS", 7),
    "random": ("Stewart \\& Plotkin 2012", "K93R", "", 62, "RANDOM", 8),
    "zdgtft2": ("Stewart \\& Plotkin 2012", "", "", None, "ZDGTFT-2", 1),
    "calculator": ("Stewart \\& Plotkin 2012", "", "", None, "CALCULATOR", None),
    "prober": ("Stewart \\& Plotkin 2012", "", "", None, "PROBE", 15),
    "prober2": ("Stewart \\& Plotkin 2012", "", "", None, "PROBE2", 9),
    "prober3": ("Stewart \\& Plotkin 2012", "", "", None, "PROBE3", 17),
    "hardprober": ("Stewart \\& Plotkin 2012", "", "", None, "HARD_PROBE", 5),
    "naiveprober": ("Stewart \\& Plotkin 2012", "", "", None, "NAIVE_PROBER", None),
}

TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
               "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex(text):
    return "".join(TEX_SPECIAL.get(ch, ch) for ch in str(text))


def num(value, digits=3):
    return f"{value:.{digits}f}"


def signed(value, digits):
    """A signed number in math mode, so its minus is a minus sign, not a hyphen."""
    return f"${value:+.{digits}f}$"


def thousands(value):
    return f"{int(value):,}".replace(",", "{,}")


def ordinal(n):
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def write(name, body):
    (GEN / name).write_text(body, encoding="utf-8")


def longtable(columns, head, rows, caption, label):
    lines = [
        f"\\begin{{longtable}}{{{columns}}}",
        f"\\caption{{{caption}}}\\label{{{label}}}\\\\",
        "\\toprule",
        " & ".join(head) + " \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        " & ".join(head) + " \\\\",
        "\\midrule",
        "\\endhead",
        "\\bottomrule",
        "\\endfoot",
    ]
    lines += [" & ".join(row) + " \\\\" for row in rows]
    lines.append("\\end{longtable}")
    return "\n".join(lines) + "\n"


def tabular(columns, head, rows):
    lines = [f"\\begin{{tabular}}{{{columns}}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    lines += [" & ".join(row) + " \\\\" for row in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Error measures
# ---------------------------------------------------------------------------


def replay_keys(a, b):
    """State keys before every move of a replay, plus the key after the last."""
    features = Features()
    keys = []
    for own, opp in zip(a, b):
        keys.append(features.key())
        features.observe(ACTIONS[own], ACTIONS[opp])
    keys.append(features.key())
    return keys


def error_measures(q, plays):
    returns = defaultdict(list)
    residuals = defaultdict(list)
    visitors = defaultdict(lambda: defaultdict(int))  # state -> opponent -> visits
    start_returns = []
    for opponent, runs in plays.items():
        for a, b in runs:
            keys = replay_keys(a, b)
            r = PAYOFF[tf.joint_codes(a, b)]
            n = len(r)
            g = np.zeros(n + 1)
            for t in range(n - 1, -1, -1):
                g[t] = (1 - GAMMA) * r[t] + GAMMA * g[t + 1]
            start_returns.append(g[0])
            for t in range(n - TAIL):
                if keys[t] in q:
                    returns[keys[t]].append(g[t])
                    visitors[keys[t]][opponent] += 1
            for t in range(n - 1):
                k, k_next = keys[t], keys[t + 1]
                if k in q and k_next in q:
                    target = (1 - GAMMA) * r[t] + GAMMA * max(q[k_next])
                    residuals[k].append(target - q[k][a[t]])

    rows = []
    for key, gs in returns.items():
        if len(gs) < 30:
            continue
        values = q[key]
        greedy = 0 if values[0] >= values[1] else 1
        rows.append((key, values[greedy], float(np.mean(gs)), len(gs)))
    weights = np.array([r[3] for r in rows], dtype=float)
    errors = np.array([r[1] - r[2] for r in rows])
    per_state_residual = {k: float(np.mean(v)) for k, v in residuals.items() if len(v) >= 30}
    all_residuals = np.concatenate([np.asarray(v) for v in residuals.values()])
    res_weights = np.array([len(residuals[k]) for k in per_state_residual], dtype=float)
    res_means = np.array(list(per_state_residual.values()))
    start_key = next(k for k in q if k.endswith("|-- --"))
    return {
        "rows": rows,
        "visitors": visitors,
        "states_compared": len(rows),
        "mc_rmse": float(np.sqrt(np.average(errors**2, weights=weights))),
        "mc_bias": float(np.average(errors, weights=weights)),
        "mc_max": float(np.max(np.abs(errors))),
        "td_abs": float(np.mean(np.abs(all_residuals))),
        "td_mean": float(np.mean(all_residuals)),
        "td_state_rms": float(np.sqrt(np.average(res_means**2, weights=res_weights))),
        "td_states": len(per_state_residual),
        "td_per_state": per_state_residual,
        "q_start": float(max(q[start_key])),
        "mc_start": float(np.mean(start_returns)),
        "samples": int(sum(len(v) for v in returns.values())),
    }


def critic_measures(v, plays):
    """The PPO critic's errors along replays of the policy it was trained for:
    V(s) against the mean realised return from s, and the TD residual
    (1 - gamma) r_t + gamma V(s_t+1) - V(s_t). No max is involved."""
    returns = defaultdict(list)
    residuals = defaultdict(list)
    start_returns = []
    for runs in plays.values():
        for a, b in runs:
            keys = replay_keys(a, b)
            r = PAYOFF[tf.joint_codes(a, b)]
            n = len(r)
            g = np.zeros(n + 1)
            for t in range(n - 1, -1, -1):
                g[t] = (1 - GAMMA) * r[t] + GAMMA * g[t + 1]
            start_returns.append(g[0])
            for t in range(n - TAIL):
                if keys[t] in v:
                    returns[keys[t]].append(g[t])
            for t in range(n - 1):
                if keys[t] in v and keys[t + 1] in v:
                    residuals[keys[t]].append((1 - GAMMA) * r[t] + GAMMA * v[keys[t + 1]] - v[keys[t]])
    rows = [(key, v[key], float(np.mean(gs)), len(gs)) for key, gs in returns.items() if len(gs) >= 30]
    weights = np.array([r[3] for r in rows], dtype=float)
    errors = np.array([r[1] - r[2] for r in rows])
    per_state = {k: float(np.mean(x)) for k, x in residuals.items() if len(x) >= 30}
    all_residuals = np.concatenate([np.asarray(x) for x in residuals.values()])
    res_weights = np.array([len(residuals[k]) for k in per_state], dtype=float)
    res_means = np.array(list(per_state.values()))
    start_key = next(k for k in v if k.endswith("|-- --"))
    return {
        "rows": rows,
        "states_compared": len(rows),
        "mc_rmse": float(np.sqrt(np.average(errors**2, weights=weights))),
        "mc_bias": float(np.average(errors, weights=weights)),
        "td_abs": float(np.mean(np.abs(all_residuals))),
        "td_state_rms": float(np.sqrt(np.average(res_means**2, weights=res_weights))),
        "td_per_state": per_state,
        "v_start": float(v[start_key]),
        "mc_start": float(np.mean(start_returns)),
    }


def td_solution(v, plays, lam):
    """The fixed point of the critic's update on the replays: every state's value
    equals the mean lambda-return from it, the last move bootstrapping from the
    state after it. Solved by damped sweeps from the learned values."""
    replays = [(replay_keys(a, b), PAYOFF[tf.joint_codes(a, b)]) for runs in plays.values() for a, b in runs]
    keys = sorted({k for ks, _ in replays for k in ks})
    index = {k: i for i, k in enumerate(keys)}
    data = [(np.array([index[k] for k in ks]), r) for ks, r in replays]
    counts = np.bincount(np.concatenate([s[:-1] for s, _ in data]), minlength=len(keys))
    solution = np.array([v.get(k, 3.0) for k in keys])
    for _ in range(1000):
        total = np.zeros(len(keys))
        for s, r in data:
            values = solution[s]
            delta = (1 - GAMMA) * r + GAMMA * values[1:] - values[:-1]
            advantage = lfilter([1.0], [1.0, -GAMMA * lam], delta[::-1])[::-1]
            total += np.bincount(s[:-1], weights=advantage + values[:-1], minlength=len(keys))
        target = np.where(counts > 0, total / np.maximum(counts, 1), solution)
        change = np.max(np.abs(target - solution))
        solution += 0.5 * (target - solution)
        if change < 1e-6:
            break
    return {k: float(solution[i]) for k, i in index.items()}


def error_figure(errors, value_label="learned Q(s, greedy action)", play="greedy play"):
    rows = errors["rows"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.6))
    q_values = np.array([r[1] for r in rows])
    mc_values = np.array([r[2] for r in rows])
    sizes = 6 + 60 * np.sqrt(np.array([r[3] for r in rows]) / max(r[3] for r in rows))
    left.scatter(mc_values, q_values, s=sizes, color=rp.AGENT, alpha=0.55, edgecolors="none")
    lo = min(q_values.min(), mc_values.min()) - 0.05
    hi = max(q_values.max(), mc_values.max()) + 0.05
    left.plot([lo, hi], [lo, hi], color=rp.INK_3, lw=1, ls="--")
    left.set_xlim(lo, hi)
    left.set_ylim(lo, hi)
    left.set_xlabel("realised return from the state (Monte Carlo)")
    left.set_ylabel(value_label)
    left.set_title("Value error per state (size: visits)")
    res = np.array(list(errors["td_per_state"].values()))
    right.hist(res, bins=40, color=rp.AGENT, alpha=0.8)
    right.axvline(0, color=rp.INK, lw=1)
    right.set_xlabel("mean Bellman residual of a state")
    right.set_ylabel("states")
    right.set_title(f"Bellman (TD) residuals under {play}")
    fig.tight_layout()
    return fig


def runs_figure(runs, chosen):
    scores = np.array([s for _, s in runs])
    fig, ax = plt.subplots(figsize=(8.2, 2.6))
    ax.scatter(scores, np.zeros_like(scores) + np.random.RandomState(0).uniform(-0.25, 0.25, len(scores)),
               s=36, color=rp.INK_3, alpha=0.8)
    best = dict(runs)[chosen]
    ax.scatter([best], [0], s=90, color=rp.AGENT, zorder=3)
    ax.annotate(f"kept: seed {chosen}", (best, 0), xytext=(-10, 24), textcoords="offset points", ha="right",
                color=rp.AGENT, fontsize=9)
    ax.set_yticks([])
    ax.set_ylim(-0.8, 0.8)
    ax.set_xlabel("validation score: mean points per turn over 48 opponents x 20 matches (seeds 1001-1020)")
    ax.grid(axis="y", visible=False)
    return fig


def ranks_figure(q_rob, ppo_rob, name):
    """Both agents' ranks, seed by seed, in their own 49-player tournaments."""
    fig, ax = plt.subplots(figsize=(8.4, 3.0))
    for rob, colour, marker, label in ((q_rob, rp.AGENT, "o", "Q-learning agent"), (ppo_rob, rp.OTHER, "s", "PPO agent")):
        ax.plot([r["seed"] for r in rob["rows"]], [r["rank"] for r in rob["rows"]], marker=marker, color=colour, ms=4,
                lw=0.8, label=label)
    ax.invert_yaxis()
    ax.set_ylabel("rank of 49")
    ax.set_xlabel(f"tournament seed ({name})")
    ax.legend(loc="lower right", fontsize=8)
    return fig


def robustness_figure(rob, name):
    rows = rob["rows"]
    seeds = [r["seed"] for r in rows]
    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    ax.plot(seeds, [r["bestOtherScore"] for r in rows], "o", color=rp.OTHER, ms=5, label="best other strategy")
    ax.plot(seeds, [r["agent"] for r in rows], "o", color=rp.AGENT, ms=5, label="Q-learning agent")
    for r in rows:
        ax.annotate(str(r["rank"]), (r["seed"], r["agent"]), xytext=(0, 6), textcoords="offset points", ha="center",
                    fontsize=7, color=rp.AGENT)
    ax.set_xlabel(f"tournament seed ({name}); numbers are the agent's rank")
    ax.set_ylabel("median score per turn")
    ax.legend(loc="lower left", fontsize=8)
    return fig


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


LOW_TRUST_CYCLE = [f"41-100|low|U|{h}" for h in ("DD DD", "DD CD", "CD CD", "CD DD")]  # the kept run's Defector cycle

KEY_STATES = [
    ("1-10|high|R|-- --", "opening move"),
    ("1-10|high|R|-- CC", "move 2 after mutual cooperation"),
    ("1-10|high|R|CC CC", "two rounds of mutual cooperation, early"),
    ("11-40|high|R|CC CC", "same, turns 11-40"),
    ("41-100|high|R|CC CC", "same, turns 41-100"),
    ("101+|high|R|CC CC", "same, turns 101+"),
    ("41-100|high|U|CC CC", "cooperative but unresponsive opponent"),
    ("41-100|high|U|DC CC", "it let the last defection pass"),
    ("101+|low|U|DD DD", "mutual defection, unresponsive"),
    ("101+|low|R|DD DD", "mutual defection, reciprocal"),
    ("101+|mid|R|CD DC", "echo: it retaliated, opponent returned to C"),
    ("101+|mid|R|DC CD", "echo: opponent retaliates for its defection"),
]


def rob_rows(data):
    return [[str(r["seed"]), str(r["rank"]), num(r["agent"]), tex(rp.NAMES[r["bestOther"]]),
             num(r["bestOtherScore"]), signed(r["agent"] - r["bestOtherScore"], 3)] for r in data["rows"]]


ROB_HEAD = ["Seed", "Rank", "Agent", "Best other", "Its score", "Gap"]


def top_three(data):
    return sum(r["rank"] <= 3 for r in data["rows"])


def key_state_rows(q, visits):
    rows = []
    for key, meaning in KEY_STATES:
        if key not in q:
            continue
        qc, qd = q[key]
        n = sum(visits.get(key, [0, 0]))
        rows.append([f"\\texttt{{{tex(key)}}}", tex(meaning), num(qc, 4), num(qd, 4), signed(qc - qd, 4),
                     "C" if qc >= qd else "D", thousands(n)])
    return rows


def pilot_label(s):
    parts = ["per-state averaging" if s.get("stateFloor") else "minibatch averaging", f"step {s['lr']:g}"]
    if s["theta0"]:
        parts.append(f"initial logit {s['theta0']:g}")
    if s["lambda"] != 0.95:
        parts.append(f"$\\lambda = {s['lambda']:g}$")
    if s["entropy"][0] != 0.01:
        parts.append(f"entropy bonus {s['entropy'][0]:g}")
    if s["batch"] != 32:
        parts.append(f"{s['batch']} matches per update")
    return ", ".join(parts)


def pilot_rows():
    """Every PPO pilot in rl/out/ppo/pilot/: its settings and validation scores."""
    rows = []
    for tag_dir in sorted((PPO_OUT / "pilot").glob("*")):
        runs = sorted(tag_dir.glob("seed-*/validation.json"))
        if not runs:
            continue
        settings = json.loads((runs[0].parent / "policy.json").read_text())["settings"]
        if settings["episodes"] < 50000:  # smoke tests of the code
            continue
        scores = [json.loads(path.read_text())["score"] for path in runs]
        rows.append((pilot_label(settings), float(np.mean(scores)), max(scores), len(scores), settings["episodes"],
                     min(scores)))
    return sorted(rows, key=lambda r: -r[1])


def phase_points(make_player, factory, seeds):
    """The agent's points per move in each phase, pooled over the head-to-head matches."""
    points, moves = np.zeros(len(PHASE_LABELS)), np.zeros(len(PHASE_LABELS))
    limits = [limit for limit, _ in PHASES]
    for seed in seeds:
        match = axl.Match((make_player(), factory()), prob_end=P_END, seed=seed)
        for turn, plays in enumerate(match.play()):
            phase = sum(turn >= limit for limit in limits)
            points[phase] += GAME.score(plays)[0]
            moves[phase] += 1
    return points / np.maximum(moves, 1)


def ppo_part(q_policy, q_h2h):
    """Numbers, tables and figures of the PPO agent and its comparison with the
    Q-learning agent; returns the macros for numbers.tex."""
    policy = load_policy(PPO_POLICY_PATH)
    p, v, visits, settings = policy["p"], policy["v"], policy["visits"], policy["settings"]
    q = q_policy["q"]
    evaluation = json.loads((PPO_OUT / "evaluation.json").read_text())
    h2h, tournament = evaluation["head_to_head"], evaluation["tournament"]
    rob = json.loads((PPO_OUT / "robustness.json").read_text())
    fresh = json.loads((PPO_OUT / "robustness-101.json").read_text())
    q_rob = json.loads((OUT / "robustness.json").read_text())
    q_fresh = json.loads((OUT / "robustness-101.json").read_text())
    selection = settings["selection"]
    runs = sorted(((int(s), score) for s, score in selection["runs"].items()), key=lambda r: -r[1])
    seconds = {seed: json.loads((PPO_OUT / "runs" / f"seed-{seed}" / "policy.json").read_text())["settings"]["seconds"]
               for seed, _ in runs}
    with open(PPO_OUT / "training_log.csv") as f:
        log = list(csv.DictReader(f))
    with open(PPO_OUT / "updates.csv") as f:
        updates = list(csv.DictReader(f))

    print("replaying the PPO agent against the field ...", flush=True)
    plays = rp.simulate(p, range(1, 9), TAIL + 400, PPOPlayer)
    critic = critic_measures(v, plays)
    solved = td_solution(v, plays, settings["lambda"])
    weights = np.array([n for *_, n in critic["rows"]], dtype=float)
    td_gap = np.array([value - solved[key] for key, value, _, _ in critic["rows"]])
    worst = max(critic["rows"], key=lambda r: abs(r[1] - r[2]) * r[3])
    q_vs, p_vs = rp.agents_match(q, p, range(1, 21))

    save(rp.probability_grid(policy, 100, ["R"]), "ppo_lookup_R.pdf")
    save(rp.probability_grid(policy, 100, ["U"]), "ppo_lookup_U.pdf")
    save(rp.training_figure(PPO_OUT / "training_log.csv"), "ppo_training.pdf")
    save(runs_figure(runs, selection["chosen"]), "ppo_runs.pdf")
    save(rp.comparison_bars(q_h2h, h2h), "ppo_diff.pdf")
    save(error_figure(critic, "learned V(s)", "the policy's own play"), "ppo_errors.pdf")
    save(ranks_figure(q_fresh, fresh, f"{fresh['rows'][0]['seed']}-{fresh['rows'][-1]['seed']}"), "ranks_fresh.pdf")

    ids, ranking = tournament["ids"], tournament["ranking"]
    med = dict(zip(ids, tournament["median_scores"]))
    others = [i for i in ranking if i != "ppoagent"]
    scores = np.array([s for _, s in runs])
    by = {r["opponent"]: r for r in h2h}
    q_by = {r["opponent"]: r for r in q_h2h}
    mixed = [k for k in p if sum(visits[k]) >= 1000 and 0.05 <= p[k] <= 0.95]
    total_visits = sum(sum(n) for n in visits.values())
    tail = log[-max(1, len(log) // 100):]
    numbers = {
        "PpoEpisodes": thousands(settings["episodes"]),
        "PpoBatch": str(settings["batch"]),
        "PpoEpochs": str(settings["epochs"]),
        "PpoMinibatches": str(settings["minibatches"]),
        "PpoClip": f"{settings['clip']:g}",
        "PpoLambda": f"{settings['lambda']:g}",
        "PpoLr": f"{settings['lr']:g}",
        "PpoStateFloor": str(settings["stateFloor"]),
        "PpoEntropyStart": f"{settings['entropy'][0]:g}",
        "PpoEntropyEnd": f"{settings['entropy'][1]:g}",
        "PpoThetaInit": f"{settings['theta0']:g}",
        "PpoVInit": f"{settings['v0']:g}",
        "PpoCriticStep": f"{settings['criticStep']:g}",
        "PpoUpdates": thousands(len(updates)),
        "PpoRuns": str(len(runs)),
        "PpoChosenSeed": str(selection["chosen"]),
        "PpoValScore": num(dict(runs)[selection["chosen"]], 4),
        "PpoValMin": num(scores.min()),
        "PpoValMax": num(scores.max()),
        "PpoValMean": num(scores.mean()),
        "PpoValSd": num(scores.std(ddof=1)),
        "PpoStates": str(len(p)),
        "PpoTrainMinutes": f"{np.mean(list(seconds.values())) / 60:.0f}",
        "PpoHtoHMean": num(evaluation["estimated_score"]),
        "PpoBestHtoH": num(max(r["agent"] for r in h2h)),
        "PpoTourRank": str(ranking.index("ppoagent") + 1),
        "PpoTourScore": num(med["ppoagent"]),
        "PpoTourBest": tex(rp.NAMES[others[0]]),
        "PpoTourBestScore": num(med[others[0]]),
        "PpoRobWins": str(rob["wins"]),
        "PpoRobMedian": str(rob["medianRank"]),
        "PpoRobWorst": str(rob["worstRank"]),
        "PpoRobTopThree": str(top_three(rob)),
        "PpoFreshWins": str(fresh["wins"]),
        "PpoFreshMedian": str(fresh["medianRank"]),
        "PpoFreshWorst": str(fresh["worstRank"]),
        "PpoFreshTopThree": str(top_three(fresh)),
        "PpoMixedStates": str(len(mixed)),
        "PpoMixedShare": f"{100 * sum(sum(visits[k]) for k in mixed) / total_visits:.1f}",
        "PpoEntropyFinal": num(float(np.mean([float(r["entropy"]) for r in tail]))),
        "PpoMCRmse": num(critic["mc_rmse"], 4),
        "PpoMCBias": signed(critic["mc_bias"], 4),
        "PpoMCStates": str(critic["states_compared"]),
        "PpoTDAbs": num(critic["td_abs"], 4),
        "PpoTDStateRms": num(critic["td_state_rms"], 5),
        "PpoVStart": num(critic["v_start"]),
        "PpoMCStart": num(critic["mc_start"]),
        "PpoSolvedRmse": num(float(np.sqrt(np.average(td_gap**2, weights=weights))), 3),
        "PpoWorstState": tex(worst[0]),
        "PpoWorstV": num(worst[1]),
        "PpoWorstSolved": num(solved[worst[0]]),
        "PpoWorstMC": num(worst[2]),
        "AgentsQScore": num(q_vs),
        "AgentsPpoScore": num(p_vs),
        "PpoRandomScore": num(by["random"]["agent"]),
        "PpoRandomCoop": f"{100 * by['random']['agent_coop']:.0f}",
        "PpoGrudgerScore": num(by["grudger"]["agent"]),
        "PpoDefectorScore": num(by["defector"]["agent"]),
        "PpoDefectorCoop": f"{100 * by['defector']['agent_coop']:.0f}",
        "QDefectorScore": num(q_by["defector"]["agent"]),
        "PpoTftScore": num(by["tft"]["agent"]),
        "PpoExtortScore": num(by["zdextort2"]["agent"]),
        "PpoBetterCount": str(sum(by[o]["agent"] > q_by[o]["agent"] + 1e-9 for o in by)),
        "PpoWorseCount": str(sum(by[o]["agent"] < q_by[o]["agent"] - 1e-9 for o in by)),
    }

    write("ppo_hyper.tex", tabular("p{4.4cm}p{10.4cm}", ["Setting", "Value"], [
        ["Algorithm", "PPO with a clipped objective, GAE and a tabular critic; sampling policy, frozen after training"],
        ["Policy", "one logit per state, $P(C \\mid s) = \\sigma(\\theta_s)$, initially "
                   f"$\\theta_s = {settings['theta0']:g}$"],
        ["Critic", f"a value per state, $V_0 = {settings['v0']:g}$; moves to the batch mean of its "
                   f"$\\lambda$-returns with weight $1-(1-{settings['criticStep']:g})^n$"],
        ["Matches per run (episodes)", numbers["PpoEpisodes"]],
        ["Update", f"{settings['batch']} matches, then {settings['epochs']} epochs of "
                   f"{settings['minibatches']} minibatches; {numbers['PpoUpdates']} updates"],
        ["Advantages", f"GAE with $\\lambda = {settings['lambda']:g}$, normalised per batch"],
        ["Clipping", f"$\\epsilon = {settings['clip']:g}$"],
        ["Step size", f"{settings['lr']:g} on the logits, falling linearly to {settings['lrEnd']:g} of it; "
                      + (f"each state's gradient averaged over $\\max(n_s, {settings['stateFloor']})$ samples"
                         if settings["stateFloor"] else "gradient averaged over the minibatch")],
        ["Entropy bonus", f"$c$ linear from {settings['entropy'][0]:g} to {settings['entropy'][1]:g}"],
        ["Discount, reward", "as for Q-learning: $\\gamma = 1 - p$, stage payoff weighted by $1-\\gamma$"],
        ["Runs", f"{len(runs)} seeds, best kept on the same validation matches"],
    ]))
    write("ppo_runs.tex", tabular("rrrl", ["Seed", "Validation score", "Training (min)", ""], [
        [str(seed), num(score, 4), f"{seconds[seed] / 60:.0f}", "kept" if seed == selection["chosen"] else ""]
        for seed, score in runs
    ]))
    pilots = pilot_rows()
    if pilots:
        write("ppo_pilot.tex", tabular("p{8.6cm}rrr", ["Pilot settings", "Mean", "Best", "Runs"], [
            [label, num(mean, 4), num(best, 4), str(n)] for label, mean, best, n, *_ in pilots
        ]))
        numbers["PpoPilotEpisodes"] = thousands(pilots[0][4])
        numbers["PpoPilots"] = str(len(pilots))
        numbers["PpoPilotWorst"] = num(min(r[5] for r in pilots), 4)

    q_settings = q_policy["settings"]
    q_scores = np.array(list(q_settings["selection"]["runs"].values()))
    q_eval = json.loads((OUT / "evaluation.json").read_text())
    q_tour = q_eval["tournament"]
    q_med = dict(zip(q_tour["ids"], q_tour["median_scores"]))

    def tour_cell(data, agent_id, medians):
        return f"rank {data['ranking'].index(agent_id) + 1}, {num(medians[agent_id])}"

    def rob_cell(data):
        return f"{data['wins']} won, {top_three(data)} top three, median {data['medianRank']}, worst {data['worstRank']}"

    write("comparison.tex", tabular("p{5.4cm}p{4.5cm}p{4.5cm}", ["Measure", "Q-learning agent", "PPO agent"], [
        ["Validation score of the kept run", num(dict((int(s), x) for s, x in q_settings["selection"]["runs"].items())
                                                 [q_settings["selection"]["chosen"]], 4), numbers["PpoValScore"]],
        ["Validation score over all runs, mean (sd)", f"{num(q_scores.mean())} ({num(q_scores.std(ddof=1))})",
         f"{numbers['PpoValMean']} ({numbers['PpoValSd']})"],
        ["Head-to-head score, seeds 1--20", num(q_eval["estimated_score"]), numbers["PpoHtoHMean"]],
        [f"Reference tournament, seed {tournament['seed']}", tour_cell(q_tour, "rlagent", q_med),
         tour_cell(tournament, "ppoagent", med)],
        [f"Tournament seeds 1--{rob['seeds']}", rob_cell(q_rob), rob_cell(rob)],
        [f"Fresh seeds {fresh['rows'][0]['seed']}--{fresh['rows'][-1]['seed']}", rob_cell(q_fresh), rob_cell(fresh)],
        ["Against each other, 20 matches", num(q_vs), num(p_vs)],
        ["States in the table", str(len(q)), str(len(p))],
        ["Moves played", "greedy, deterministic", "sampled, stochastic"],
    ]))

    key_rows = []
    for key, meaning in KEY_STATES:
        if key not in p:
            continue
        q_action = ("C" if q[key][0] >= q[key][1] else "D") if key in q else "--"
        key_rows.append([f"\\texttt{{{tex(key)}}}", tex(meaning), num(p[key], 3), num(v[key], 4), q_action,
                         thousands(sum(visits[key]))])
    write("ppo_keystates.tex", tabular("p{3.6cm}p{4.6cm}rrcr", ["State", "Meaning", "P(C)", "V", "Q plays", "Visits"],
                                       key_rows))
    mixed_rows = []
    for key in sorted(mixed, key=lambda k: -sum(visits[k]))[:12]:
        q_action = ("C" if q[key][0] >= q[key][1] else "D") if key in q else "--"
        mixed_rows.append([f"\\texttt{{{tex(key)}}}", num(p[key], 3), num(v[key], 4), q_action,
                           thousands(sum(visits[key]))])
    write("ppo_mixed.tex", tabular("lrrcr", ["State", "P(C)", "V", "Q plays", "Visits"], mixed_rows))

    phase_order = {"1-10": 0, "11-40": 1, "41-100": 2, "101+": 3}
    trust_order = {"high": 0, "mid": 1, "low": 2}
    lookup_rows = []
    for key in sorted(p, key=lambda k: (phase_order[k.split("|")[0]], trust_order[k.split("|")[1]], *k.split("|")[2:])):
        phase, trust, recip, hist = key.split("|")
        lookup_rows.append([phase, trust, recip, f"\\texttt{{{tex(hist)}}}", num(p[key], 3), num(v[key], 4),
                            thousands(sum(visits[key]))])
    write("ppo_lookup.tex", longtable("lllcrrr", ["Phase", "Trust", "Recip.", "Last two", "P(C)", "V", "Visits"],
                                      lookup_rows, f"The PPO agent's complete table: all {len(p)} states it met in "
                                      "training, with the probability of cooperating, the critic's value (points per "
                                      "turn) and the training visits.", "tab:ppo-lookup"))

    diff_rows = []
    for r in sorted(h2h, key=lambda r: q_by[r["opponent"]]["agent"] - r["agent"]):
        opp = r["opponent"]
        diff_rows.append([tex(rp.NAMES[opp]), num(q_by[opp]["agent"]), num(r["agent"]),
                          signed(r["agent"] - q_by[opp]["agent"], 3), f"{100 * r['agent_coop']:.0f}",
                          num(r["opponent_score"])])
    write("ppo_h2h.tex", longtable("lrrrrr", ["Opponent", "Q-learning", "PPO", "PPO $-$ Q", "PPO C\\%", "Opp. vs PPO"],
                                   diff_rows, "Head-to-head points per turn of both agents against every opponent "
                                   "(20 random-end matches, seeds 1--20), best gains for PPO first.", "tab:ppo-h2h"))

    # Where in the match the agents differ: the five largest gains and losses
    by_gap = sorted(h2h, key=lambda r: r["agent"] - q_by[r["opponent"]]["agent"])
    factories = dict(FIELD)
    phase_rows = []
    for r in by_gap[-5:][::-1] + by_gap[:5]:
        opp = r["opponent"]
        ppo_points = phase_points(lambda: PPOPlayer(p), factories[opp], range(1, 21))
        q_points = phase_points(lambda: QTablePlayer(q), factories[opp], range(1, 21))
        phase_rows.append([tex(rp.NAMES[opp])] + [signed(a - b, 2) for a, b in zip(ppo_points, q_points)]
                          + [signed(r["agent"] - q_by[opp]["agent"], 3)])
    write("ppo_phases.tex", tabular("lrrrrr", ["Opponent", *(label.replace("-", "--") for label in PHASE_LABELS),
                                               "Whole match"], phase_rows))

    top = ranking[:10] if "ppoagent" in ranking[:10] else ranking[:9] + ["ppoagent"]
    wins = dict(zip(ids, [float(np.median(w)) for w in tournament["wins"]]))
    write("ppo_tournament.tex", tabular("rlrr", ["Rank", "Strategy", "Median score / turn", "Median wins"], [
        [str(ranking.index(i) + 1), tex(rp.NAMES[i]), num(med[i]), f"{wins[i]:g}"] for i in top
    ]))
    write("ppo_robustness.tex", longtable("rrrlrr", ROB_HEAD, rob_rows(rob),
                                          f"The PPO agent in random-end tournaments, seeds 1--{rob['seeds']}.",
                                          "tab:ppo-robustness"))
    write("ppo_robustness_fresh.tex", longtable("rrrlrr", ROB_HEAD, rob_rows(fresh),
                                                f"The PPO agent on the fresh seeds {fresh['rows'][0]['seed']}"
                                                f"--{fresh['rows'][-1]['seed']}.", "tab:ppo-robustness-fresh"))
    write("ppo_errors.tex", tabular("lr", ["Measure", "Value"], [
        ["States compared (at least 30 returns each)", numbers["PpoMCStates"]],
        ["Value error RMSE, visit-weighted (points / turn)", numbers["PpoMCRmse"]],
        ["Value error bias, mean of $V - G$", numbers["PpoMCBias"]],
        ["Opening state: learned $V$", numbers["PpoVStart"]],
        ["Opening state: realised value", numbers["PpoMCStart"]],
        ["Mean $|\\delta|$ per move", numbers["PpoTDAbs"]],
        ["RMS of per-state mean $\\delta$, visit-weighted", numbers["PpoTDStateRms"]],
        [f"$V$ against the fixed point of its own update ($\\lambda = {settings['lambda']:g}$), RMSE",
         numbers["PpoSolvedRmse"]],
        ["Mean policy entropy per move, last 1\\% of training (nats)", numbers["PpoEntropyFinal"]],
        ["Mixing states (P(C) in [0.05, 0.95], at least 1{,}000 visits)", numbers["PpoMixedStates"]],
        ["Their share of training moves", numbers["PpoMixedShare"] + "\\%"],
    ]))

    # Why the runs fall into two groups
    groups = rp.run_groups(settings)
    gaps = rp.group_gaps(groups)
    upper = [dict(runs)[s] for s in groups["upper"]]
    lower = [dict(runs)[s] for s in groups["lower"]]
    big = [r for r in gaps if r["gap"] >= 0.1]
    transplant = groups["transplant"]
    closed = [(t["both"] - t["original"]) / (np.mean(upper) - t["original"]) for t in transplant]
    logits = groups["entryLogitsLower"]
    cycle = {c["state"]: c for c in groups["cycle"]}
    split, entry = cycle[groups["split"]], cycle[groups["entry"]]
    numbers.update({
        "PpoUpperRuns": str(len(upper)),
        "PpoLowerRuns": str(len(lower)),
        "PpoUpperLo": num(min(upper)),
        "PpoUpperHi": num(max(upper)),
        "PpoLowerLo": num(min(lower)),
        "PpoLowerHi": num(max(lower)),
        "PpoGroupGap": num(np.mean(upper) - np.mean(lower)),
        "PpoGroupBig": str(len(big)),
        "PpoGroupBigShare": f"{100 * sum(r['gap'] for r in big) / sum(r['gap'] for r in gaps):.0f}",
        "PpoGroupUpperCoop": f"{100 * np.mean([r['upperCoop'] for r in big]):.0f}",
        "PpoGroupLowerCoop": f"{100 * np.mean([r['lowerCoop'] for r in big]):.0f}",
        "PpoSplitState": tex(groups["split"]),
        "PpoEntryState": tex(groups["entry"]),
        "PpoSplitUpperMax": num(max(split["upper"])),
        "PpoSplitLowerMin": num(min(split["lower"])),
        "PpoSplitVisitsUpper": thousands(split["upperVisits"]),
        "PpoSplitVisitsLower": thousands(split["lowerVisits"]),
        "PpoEntryUpperLo": num(min(entry["upper"])),
        "PpoEntryUpperHi": num(max(entry["upper"])),
        "PpoEntryLogitLo": f"{min(logits):.1f}",
        "PpoEntryLogitHi": f"{max(logits):.1f}",
        "PpoEntryLowerPMin": num(1 / (1 + math.exp(-min(logits))), 4),
        "PpoTransplantSplit": num(max(abs(t["split"] - t["original"]) for t in transplant), 4),
        "PpoTransplantLo": f"{100 * min(closed):.0f}",
        "PpoTransplantHi": f"{100 * max(closed):.0f}",
        "PpoParity": thousands(len(ids) * (len(ids) + 1) // 2 * tournament["repetitions"]),
    })
    margins = [r["agent"] - r["bestOtherScore"] for r in rob["rows"] + fresh["rows"]]
    defector = [groups["perOpponent"][str(seed)]["defector"][0] for seed, _ in runs]
    numbers.update({
        "PpoGapMin": num(min(margins)),
        "PpoGapMedian": num(float(np.median(margins))),
        "PpoDefectorRunsLo": num(min(defector)),
        "PpoDefectorRunsHi": num(max(defector)),
    })
    run_tables = {seed: load_policy(PPO_OUT / "runs" / f"seed-{seed}" / "policy.json")["p"] for seed, _ in runs}
    write("ppo_lowtrust.tex", tabular("lrrrr", ["State", "Kept run", "Lowest run", "Highest run", "Visits"], [
        [f"\\texttt{{{tex(key)}}}", num(p[key]), num(min(t[key] for t in run_tables.values())),
         num(max(t[key] for t in run_tables.values())), thousands(sum(visits[key]))] for key in LOW_TRUST_CYCLE
    ]))
    write("ppo_groups.tex", tabular("lrrrrr", ["Opponent", "Upper", "Lower", "Gap", "Upper C\\%", "Lower C\\%"], [
        [tex(rp.NAMES[r["opponent"]]), num(r["upper"]), num(r["lower"]), signed(r["gap"], 3),
         f"{100 * r['upperCoop']:.0f}", f"{100 * r['lowerCoop']:.0f}"] for r in gaps if abs(r["gap"]) >= 0.05
    ]))

    def spread(values):
        return f"{num(np.mean(values))} ({num(min(values))}--{num(max(values))})"

    write("ppo_cycle.tex", tabular("lllrr", ["State", "Upper runs", "Lower runs", "Upper visits", "Lower visits"], [
        [f"\\texttt{{{tex(c['state'])}}}", spread(c["upper"]), spread(c["lower"]), thousands(c["upperVisits"]),
         thousands(c["lowerVisits"])] for c in groups["cycle"]
    ]))
    write("ppo_transplant.tex", tabular("rrrrr", ["Run", "As trained", "Split state copied", "Both copied",
                                                  "Gap closed"], [
        [str(t["seed"]), num(t["original"], 4), num(t["split"], 4), num(t["both"], 4), f"{100 * c:.0f}\\%"]
        for t, c in zip(transplant, closed)
    ]))
    return numbers


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    policy = load_policy()
    q, visits, settings = policy["q"], policy["visits"], policy["settings"]
    evaluation = json.loads((OUT / "evaluation.json").read_text())
    h2h = evaluation["head_to_head"]
    tournament = evaluation["tournament"]
    rob = json.loads((OUT / "robustness.json").read_text())
    fresh_path = OUT / "robustness-101.json"
    fresh = json.loads(fresh_path.read_text()) if fresh_path.exists() else None
    selection = settings["selection"]
    runs = sorted(((int(s), v) for s, v in selection["runs"].items()), key=lambda r: -r[1])
    run_seconds = {}
    for seed, _ in runs:
        run_policy = json.loads((OUT / "runs" / f"seed-{seed}" / "policy.json").read_text())
        run_seconds[seed] = run_policy["settings"].get("seconds", float("nan"))
    with open(OUT / "training_log.csv") as f:
        log = list(csv.DictReader(f))
    steps = sum(int(row["turns"]) for row in log)

    print("replaying the agent against the field ...", flush=True)
    plays = rp.simulate(q, range(1, 9), TAIL + 400)
    stream = {fid: np.mean([rp.rewards(a, b) for a, b in rs], axis=0) for fid, rs in plays.items()}
    systems = {fid: tf.matchup_system([tf.joint_codes(a, b) for a, b in rs], rp.PAYOFF) for fid, rs in plays.items()}
    errors = error_measures(q, plays)
    values_at_p = {fid: float(tf.value_per_turn(s, GAMMA)[0]) for fid, s in stream.items()}

    gaps = np.array([abs(v[0] - v[1]) for k, v in q.items() if sum(visits.get(k, [0, 0])) >= 100])
    one_move = (1 - GAMMA) * 1.0
    by_score = [r["opponent"] for r in sorted(h2h, key=lambda r: r["agent"])]
    highlight = [fid for fid in ("tft", "cooperator", "joss", "random", "grudger", "harrington")]

    # Figures
    print("drawing figures ...", flush=True)
    save(rp.lookup_grid(policy, 100, ["R"]), "lookup_R.pdf")
    save(rp.lookup_grid(policy, 100, ["U"]), "lookup_U.pdf")
    save(rp.training_figure(OUT / "training_log.csv"), "training.pdf")
    save(runs_figure(runs, selection["chosen"]), "runs.pdf")
    save(rp.payoff_bars(h2h), "payoffs.pdf")
    save(rp.value_curves(stream, highlight), "values.pdf")
    save(rp.pole_grid({fid: systems[fid] for fid in by_score[::-1]}), "poles.pdf")
    save(rp.s_plane_figure(systems, stream, highlight), "splane.pdf")
    save(rp.spectrum_figure(plays, by_score[::-1], ["cooperator", "joss"]), "spectrum.pdf")
    save(error_figure(errors), "errors.pdf")
    save(robustness_figure(rob, f"1-{rob['seeds']}"), "robustness.pdf")
    if fresh:
        save(robustness_figure(fresh, f"{fresh['rows'][0]['seed']}-{fresh['rows'][-1]['seed']}"), "robustness_fresh.pdf")

    # Numbers
    ids = tournament["ids"]
    ranking = tournament["ranking"]
    med = dict(zip(ids, tournament["median_scores"]))
    agent_rank = ranking.index("rlagent") + 1
    others = [i for i in ranking if i != "rlagent"]
    h2h_by = {r["opponent"]: r for r in h2h}
    scores = np.array([s for _, s in runs])
    lengths = sorted(int(row["turns"]) for row in log)
    numbers = {
        "NumEpisodes": thousands(settings["episodes"]),
        "NumStates": str(len(q)),
        "NumStatesVisited": str(len(gaps)),
        "NumRuns": str(len(runs)),
        "ChosenSeed": str(selection["chosen"]),
        "ValScore": num(dict(runs)[selection["chosen"]], 4),
        "ValMin": num(scores.min(), 3),
        "ValMax": num(scores.max(), 3),
        "ValMean": num(scores.mean(), 3),
        "ValSd": num(scores.std(ddof=1), 3),
        "ValLo": str(selection["validationSeeds"][0]),
        "ValHi": str(selection["validationSeeds"][1]),
        "EpsStart": str(settings["epsilon"][0]),
        "EpsEnd": str(settings["epsilon"][1]),
        "AlphaPower": str(settings["alphaPower"]),
        "AlphaMin": str(settings["alphaMin"]),
        "QInit": str(settings["qInit"]),
        "GammaValue": f"{GAMMA:.5f}",
        "PEnd": str(P_END),
        "MeanLength": f"{1 / P_END:.0f}",
        "MedianLength": f"{math.log(2) / -math.log(GAMMA):.0f}",
        "StepsChosen": f"{steps / 1e6:.1f}",
        "TrainMinutes": f"{np.nanmean(list(run_seconds.values())) / 60:.0f}",
        "TrainLongest": f"{lengths[-1]:,}".replace(",", "{,}"),
        "AxelrodVersion": tex(settings.get("axelrod", axl.__version__)),
        "TourSeed": str(tournament["seed"]),
        "TourReps": str(tournament["repetitions"]),
        "TourRank": str(agent_rank),
        "TourPlayers": str(len(ids)),
        "TourScore": num(med["rlagent"]),
        "TourSecond": tex(rp.NAMES[others[0]]),
        "TourSecondScore": num(med[others[0]]),
        "TourThird": tex(rp.NAMES[others[1]]),
        "TourThirdScore": num(med[others[1]]),
        "RobSeeds": str(rob["seeds"]),
        "RobWins": str(rob["wins"]),
        "RobMedian": str(rob["medianRank"]),
        "RobWorst": str(rob["worstRank"]),
        "RobTopThree": str(sum(r["rank"] <= 3 for r in rob["rows"])),
        "FreshSeeds": str(fresh["seeds"]) if fresh else "--",
        "FreshWins": str(fresh["wins"]) if fresh else "--",
        "FreshMedian": str(fresh["medianRank"]) if fresh else "--",
        "FreshWorst": str(fresh["worstRank"]) if fresh else "--",
        "FreshFirst": str(fresh["rows"][0]["seed"]) if fresh else "--",
        "FreshLast": str(fresh["rows"][-1]["seed"]) if fresh else "--",
        "FreshTopThree": str(sum(r["rank"] <= 3 for r in fresh["rows"])) if fresh else "--",
        "HtoHMean": num(evaluation["estimated_score"]),
        "BestHtoH": num(max(r["agent"] for r in h2h)),
        "GrudgerScore": num(h2h_by["grudger"]["agent"]),
        "GrofmanScore": num(h2h_by["grofman"]["agent"]),
        "RandomScore": num(h2h_by["random"]["agent"]),
        "RandomCoop": f"{100 * h2h_by['random']['agent_coop']:.0f}",
        "QStart": num(errors["q_start"]),
        "MCStart": num(errors["mc_start"]),
        "Overest": num(errors["q_start"] - errors["mc_start"]),
        "OverestPct": f"{100 * (errors['q_start'] - errors['mc_start']) / errors['mc_start']:.1f}",
        "MCRmse": num(errors["mc_rmse"], 4),
        "MCBias": signed(errors["mc_bias"], 4),
        "MCMax": num(errors["mc_max"], 3),
        "MCStates": str(errors["states_compared"]),
        "MCSamples": thousands(errors["samples"]),
        "TDAbs": num(errors["td_abs"], 4),
        "TDMean": signed(errors["td_mean"], 5),
        "TDStateRms": num(errors["td_state_rms"], 5),
        "TDStates": str(errors["td_states"]),
        "OneMove": num(one_move, 4),
        "GapMedian": num(float(np.median(gaps)), 4),
        "GapSmallShare": f"{100 * float(np.mean(gaps < one_move)):.0f}",
        "ReplaySeeds": "8",
        "ReplayTurns": thousands(TAIL + 400),
        "ReturnsWindow": "400",
        "TailWeight": f"{GAMMA ** TAIL:.4f}",
        "ParityAgent": thousands(len(ids) * (len(ids) + 1) // 2 * tournament["repetitions"]),
        "ParityLibrary": thousands(47 * 48 // 2 * (5 + 3 + 2 + 2)),
        "MeanValueZ": num(float(np.mean(list(values_at_p.values())))),
    }
    if PPO_POLICY_PATH.exists() and (PPO_OUT / "evaluation.json").exists():
        numbers.update(ppo_part(policy, h2h))
    write("numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in numbers.items()))

    # Tables
    write("hyper.tex", tabular("p{4.4cm}p{10.4cm}", ["Setting", "Value"], [
        ["Algorithm", "one-step tabular Q-learning, $\\varepsilon$-greedy, frozen after training"],
        ["Matches per run (episodes)", numbers["NumEpisodes"]],
        ["Opponent per episode", "uniform over the 48 strategies"],
        ["Match length", f"geometric, end chance $p = {P_END}$ after every move"],
        ["Discount", f"$\\gamma = 1 - p = {GAMMA:.5f}$"],
        ["Reward", "the agent's stage payoff $(R,S,T,P) = (3,0,5,1)$, weighted by $1-\\gamma$"],
        ["Initial Q-values", f"$Q_0 = {settings['qInit']}$ points per turn for both actions"],
        ["Exploration", f"$\\varepsilon$ linear from {settings['epsilon'][0]} to {settings['epsilon'][1]}"],
        ["Learning rate", f"$\\alpha = n^{{-{settings['alphaPower']}}}$ per state--action, floor {settings['alphaMin']}"],
        ["Runs", f"{len(runs)} seeds, best kept on validation"],
        ["Validation", f"48 opponents $\\times$ 20 matches, seeds {numbers['ValLo']}--{numbers['ValHi']}"],
    ]))

    write("runs.tex", tabular("rrrl", ["Seed", "Validation score", "Training (min)", ""], [
        [str(seed), num(score, 4), f"{run_seconds[seed] / 60:.0f}", "kept" if seed == selection["chosen"] else ""]
        for seed, score in runs
    ]))

    short_origin = {"Axelrod 1980, top 20": "Axelrod top 20", "Axelrod 1980, other": "Axelrod other",
                    "Gradual": "Gradual", "Stewart \\& Plotkin 2012": "S\\&P 2012"}
    field_rows = []
    for (fid, factory) in FIELD:
        origin, code, author, rank, sp, sp_rank = FIELD_INFO[fid]
        ranks = []
        if rank:
            ranks.append(f"{ordinal(rank)} (1980)")
        if sp_rank:
            ranks.append(f"{ordinal(sp_rank)} (2012)")
        label = " / ".join(x for x in (code, sp) if x)
        impl = "Fortran port (\\texttt{rl/mauk.py})" if fid == "mauk" else f"\\texttt{{{tex(factory.__name__)}}}"
        name = tex(rp.NAMES[fid]) + (f"\\newline{{\\scriptsize {tex(author)}}}" if author else "")
        field_rows.append([name, short_origin[origin], tex(label), ", ".join(ranks), impl])
    write("field.tex", longtable("p{3.2cm}p{2.0cm}p{2.4cm}p{2.5cm}l",
                                 ["Strategy", "Origin", "Code / label", "Reported rank", "Implementation"],
                                 field_rows, "The 48 opponents, in the order used for training, tournaments and seeding.",
                                 "tab:field"))

    h2h_rows = []
    for r in sorted(h2h, key=lambda r: -r["agent"]):
        h2h_rows.append([tex(rp.NAMES[r["opponent"]]), num(r["agent"]), num(r["opponent_score"]),
                         f"{100 * r['agent_coop']:.0f}", f"{100 * r['opponent_coop']:.0f}",
                         num(values_at_p[r["opponent"]]), f"{r['turns']:.0f}"])
    write("h2h.tex", longtable("lrrrrrr", ["Opponent", "Agent", "Opponent", "Agent C\\%", "Opp.\\ C\\%",
                                           "$(1-\\gamma)R(1/\\gamma)$", "Mean length"], h2h_rows,
                               "Head-to-head results: points per turn over 20 random-end matches per opponent "
                               "(seeds 1--20), cooperation rates, and the discounted value from the long replays.",
                               "tab:h2h"))

    top = ranking[:10] if "rlagent" in ranking[:10] else ranking[:9] + ["rlagent"]
    wins = dict(zip(ids, [float(np.median(w)) for w in tournament["wins"]]))
    write("tournament.tex", tabular("rlrr", ["Rank", "Strategy", "Median score / turn", "Median wins"], [
        [str(ranking.index(i) + 1), tex(rp.NAMES[i]), num(med[i]), f"{wins[i]:g}"] for i in top
    ]))

    write("robustness.tex", longtable("rrrlrr", ROB_HEAD, rob_rows(rob),
                                      f"Random-end tournaments with all 48 strategies and the agent, seeds 1--{rob['seeds']}.",
                                      "tab:robustness"))
    if fresh:
        write("robustness_fresh.tex", longtable("rrrlrr", ROB_HEAD, rob_rows(fresh),
                                                f"Fresh tournament seeds {numbers['FreshFirst']}--{numbers['FreshLast']}, "
                                                "never used for design, selection or reporting before.",
                                                "tab:robustness-fresh"))

    write("errors.tex", tabular("lr", ["Measure", "Value"], [
        ["States compared (at least 30 returns each)", numbers["MCStates"]],
        ["Returns used", numbers["MCSamples"]],
        ["Value error RMSE, visit-weighted (points / turn)", numbers["MCRmse"]],
        ["Value error bias, mean of $Q - G$", numbers["MCBias"]],
        ["Largest value error of a state", numbers["MCMax"]],
        ["Opening state: learned $\\max Q$", numbers["QStart"]],
        ["Opening state: realised value", numbers["MCStart"]],
        ["Mean $|\\delta|$ per move", numbers["TDAbs"]],
        ["Mean $\\delta$ per move", numbers["TDMean"]],
        ["RMS of per-state mean $\\delta$, visit-weighted", numbers["TDStateRms"]],
        ["Median action gap $|Q(s,C) - Q(s,D)|$", numbers["GapMedian"]],
        ["One move's reward scale $(1-\\gamma)\\cdot 1$", numbers["OneMove"]],
        ["States whose gap is below that scale", numbers["GapSmallShare"] + "\\%"],
    ]))

    worst = sorted(errors["rows"], key=lambda r: -abs(r[1] - r[2]) * r[3])[:8]
    worst_rows = []
    for key, qv, mc, n in worst:
        top = sorted(errors["visitors"][key].items(), key=lambda kv: -kv[1])[:3]
        share = sum(c for _, c in top) / sum(errors["visitors"][key].values())
        worst_rows.append([f"\\texttt{{{tex(key)}}}", num(qv), num(mc), signed(qv - mc, 3), thousands(n),
                           tex(", ".join(rp.NAMES[o] for o, _ in top)) + f" ({100 * share:.0f}\\%)"])
    write("worststates.tex", tabular("p{3.7cm}rrrrp{5.2cm}", ["State", "Q", "Realised", "Error", "Returns",
                                                              "Main opponents in greedy play"], worst_rows))

    weight_rows = []
    for h in (1, 10, 50, 100, 200, 289, 500, 1000, 2000):
        weight_rows.append([thousands(h), f"{(1 - GAMMA) * GAMMA ** (h - 1):.6f}", f"{100 * (1 - GAMMA ** h):.1f}\\%"])
    write("weights.tex", tabular("rrr", ["Move $h$", "Weight $(1-\\gamma)\\gamma^{h-1}$",
                                         "Share of all weight in moves $1,\\dots,h$"], weight_rows))

    write("keystates.tex", tabular("p{3.6cm}p{3.8cm}rrrcr", ["State", "Meaning", "Q(C)", "Q(D)", "Gap", "Plays", "Visits"],
                                   key_state_rows(q, visits)))

    lookup_rows = []
    phase_order = {"1-10": 0, "11-40": 1, "41-100": 2, "101+": 3}
    trust_order = {"high": 0, "mid": 1, "low": 2}

    def lookup_order(key):
        phase, trust, recip, hist = key.split("|")
        return phase_order[phase], trust_order[trust], recip, hist

    for key in sorted(q, key=lookup_order):
        phase, trust, recip, hist = key.split("|")
        qc, qd = q[key]
        n = sum(visits.get(key, [0, 0]))
        lookup_rows.append([phase, trust, recip, f"\\texttt{{{tex(hist)}}}", num(qc, 4), num(qd, 4), signed(qc - qd, 4),
                            "C" if qc >= qd else "D", thousands(n)])
    write("lookup.tex", longtable("lllcrrrcr", ["Phase", "Trust", "Recip.", "Last two", "Q(C)", "Q(D)", "Gap", "Plays", "Visits"],
                                  lookup_rows, f"The complete lookup table: all {len(q)} states the agent met in training, "
                                  "with both Q-values (points per turn), their gap, the action played and the training visits.",
                                  "tab:lookup"))
    print(f"wrote {GEN} and {FIG}")


if __name__ == "__main__":
    main()
