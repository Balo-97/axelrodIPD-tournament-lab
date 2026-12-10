"""Build the agents' interpretability report: report/index.html.

    python -m rl.report

Kept separate from the app. It replays the frozen Q-learning agent against
every strategy in the field and shows:

    1. the lookup table (the policy itself) and the Q-values behind it
    2. payoff tables: the stage game and the agent against each opponent
    3. value as a z-transform of the reward sequence, against the discount
    4. poles and zeros of each matchup's fitted Markov model
    5. the Laplace / s-plane view of the same quantities
    6. spectra of the cooperation sequences
    7. training curves
    8. once rl/out/ppo/ holds a trained PPO agent: its probability table, its
       payoffs, a comparison with the Q-learning agent, and why its runs fall
       into two groups (cached in rl/out/ppo/groups.json)
"""

import argparse
import csv
import html
import io
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import axelrod as axl
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import ppo  # noqa: E402,F401  (importing it speeds up Tranquilizer; same moves)
from . import transforms as tf  # noqa: E402
from .agent import GAMMA, P_END, POLICY_PATH, PPO_POLICY_PATH, ROOT, PPOPlayer, QTablePlayer, load_policy  # noqa: E402
from .evaluate import head_to_head  # noqa: E402
from .field import FIELD  # noqa: E402
from .train import VALIDATION_SEEDS  # noqa: E402

# The figures name IBM Plex Sans for the page to render; matplotlib only needs a
# local font for text metrics and falls back to DejaVu Sans without help.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

REPORT_DIR = ROOT / "report"
GAME = axl.Game()
PAYOFF = (3, 0, 5, 1)  # agent's payoff in CC, CD, DC, DD

INK = "#17201b"
INK_2 = "#48574e"
INK_3 = "#7a887f"
RULE = "#d2dbce"
COOP = "#2a62a8"
DEFECT = "#cf5427"
AGENT = "#0f766e"
OTHER = "#a3367a"

plt.rcParams.update(
    {
        "svg.fonttype": "none",
        "font.family": ["IBM Plex Sans", "DejaVu Sans", "sans-serif"],
        "font.size": 9,
        "axes.edgecolor": RULE,
        "axes.labelcolor": INK_2,
        "axes.titlesize": 9,
        "axes.titlecolor": INK,
        "xtick.color": INK_3,
        "ytick.color": INK_3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e8ede5",
        "grid.linewidth": 0.7,
        "legend.frameon": False,
    }
)

NAMES = {
    "tft": "Tit For Tat", "champion": "Champion", "borufsen": "Borufsen", "cave": "Cave", "wmadams": "WmAdams",
    "graaskampkatzen": "Graaskamp & Katzen", "weiner": "Weiner", "harrington": "Harrington",
    "tidemanchieruzzi": "Tideman & Chieruzzi", "kluepfel": "Kluepfel", "getzler": "Getzler", "leyvraz": "Leyvraz",
    "white": "White", "eatherley": "Eatherley", "black": "Black", "richardhufford": "Richard Hufford",
    "yamachi": "Yamachi", "colbert": "Colbert", "mauk": "Mauk", "mikkelson": "Mikkelson", "rowsam": "Rowsam",
    "appold": "Appold", "gobymajority": "Go By Majority", "tranquilizer": "Tranquilizer", "grofman": "Grofman",
    "reviseddowning": "Revised Downing", "gladstein": "Gladstein", "gradual": "Gradual",
    "originalgradual": "Original Gradual", "cooperator": "Cooperator", "defector": "Defector",
    "zdextort2": "ZD-Extort-2", "hardgobymajority": "Hard Go By Majority", "joss": "Joss",
    "hardtitfortat": "Hard Tit For Tat", "hardtitfor2tats": "Hard Tit For 2 Tats", "grudger": "Grudger",
    "gtft": "GTFT", "titfor2tats": "Tit For 2 Tats", "wsls": "Win-Stay Lose-Shift", "random": "Random",
    "zdgtft2": "ZD-GTFT-2", "calculator": "Calculator", "prober": "Prober", "prober2": "Prober 2",
    "prober3": "Prober 3", "hardprober": "Hard Prober", "naiveprober": "Naive Prober", "rlagent": "Q-learning agent",
    "ppoagent": "PPO agent",
}


def svg(fig):
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    plt.close(fig)
    text = buffer.getvalue()
    return text[text.index("<svg") :]


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def simulate(table, seeds, turns, player=QTablePlayer):
    """Long matches of the frozen agent against each opponent.

    The opponents are told the length is unknown, as in a random-end match, and
    the agent never sees it, so a long fixed run shows the reward stream the
    discount weighs.
    """
    attributes = {"length": float("inf"), "game": GAME, "noise": 0}
    plays = {}
    for field_id, factory in FIELD:
        runs = []
        for seed in seeds:
            match = axl.Match((player(table), factory()), turns=turns, seed=seed, match_attributes=attributes)
            result = match.play()
            a = np.array([0 if x == axl.Action.C else 1 for x, _ in result])
            b = np.array([0 if y == axl.Action.C else 1 for _, y in result])
            runs.append((a, b))
        plays[field_id] = runs
    return plays


def rewards(a, b):
    return np.asarray(PAYOFF)[tf.joint_codes(a, b)]


def opponent_rewards(a, b):
    return np.asarray(PAYOFF)[tf.joint_codes(b, a)]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def state_grid(policy, min_visits, classes, cell):
    """One grid per reciprocity class: two-round histories down, phase x trust
    across. cell(key) gives a state's (colour, strength, label)."""
    spec = policy["state"]
    visits = policy["visits"]
    rounds = ["CC", "CD", "DC", "DD"]
    histories = ["-- --"] + [f"-- {r}" for r in rounds] + [f"{r1} {r2}" for r1 in rounds for r2 in rounds]
    columns = [(phase, trust) for phase in spec["phaseLabels"] for trust in spec["trustLabels"]]
    titles = {"R": "Opponent reciprocal (R): its cooperation follows the agent's",
              "U": "Opponent unresponsive (U): it cooperates regardless of the agent"}

    classes = classes or spec["reciprocityLabels"]
    fig, axes = plt.subplots(len(classes), 1, figsize=(8.4, 6.6 * len(classes)), squeeze=False)
    for ax, recip in zip(axes[:, 0], classes):
        ax.grid(False)
        for i, hist in enumerate(histories):
            for j, (phase, trust) in enumerate(columns):
                key = f"{phase}|{trust}|{recip}|{hist}"
                if key not in visits or sum(visits[key]) < min_visits:
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="#f4f6f1", edgecolor="white", lw=1.5))
                    continue
                colour, strength, label = cell(key)
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=colour, alpha=strength, edgecolor="white", lw=1.5))
                ax.text(j + 0.5, i + 0.5, label, ha="center", va="center", fontsize=8,
                        color="white" if strength > 0.55 else INK, fontweight="bold")
        ax.set_xlim(0, len(columns))
        ax.set_ylim(len(histories), 0)
        ax.set_xticks(np.arange(len(columns)) + 0.5)
        ax.set_xticklabels([t for _, t in columns], fontsize=8)
        ax.set_yticks(np.arange(len(histories)) + 0.5)
        ax.set_yticklabels(histories, fontfamily=["IBM Plex Mono", "DejaVu Sans Mono", "monospace"], fontsize=9)
        width = len(spec["trustLabels"])
        for k, phase in enumerate(spec["phaseLabels"]):
            ax.text(k * width + width / 2, -0.7, f"turns {phase}", ha="center", va="bottom", fontsize=9, color=INK)
            if k:
                ax.axvline(k * width, color=INK_3, lw=1)
        ax.axhline(5, color=INK_3, lw=1)
        ax.set_title(titles.get(recip, recip), loc="left", pad=30, fontsize=10)
        ax.set_xlabel("opponent's cooperation so far (trust)")
        ax.set_ylabel("last two rounds, oldest first (agent, opponent)")
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    fig.subplots_adjust(hspace=0.32)
    return fig


def lookup_grid(policy, min_visits, classes=None):
    """The Q-table: colour is the action, depth the Q-gap."""
    q, visits = policy["q"], policy["visits"]
    gaps = [abs(v[0] - v[1]) for k, v in q.items() if sum(visits.get(k, [0, 0])) >= min_visits]
    scale = np.percentile(gaps, 90) if gaps else 1

    def cell(key):
        gap = q[key][0] - q[key][1]
        return (COOP if gap >= 0 else DEFECT), 0.25 + 0.75 * min(1, abs(gap) / scale), ("C" if gap >= 0 else "D")

    return state_grid(policy, min_visits, classes, cell)


def probability_grid(policy, min_visits, classes=None):
    """The PPO policy: colour is the likelier move, depth how far P(C) is from
    a coin flip, and each cell shows P(C) in percent."""
    p = policy["p"]

    def cell(key):
        pc = p[key]
        return (COOP if pc >= 0.5 else DEFECT), 0.25 + 1.5 * abs(pc - 0.5), f"{100 * pc:.0f}"

    return state_grid(policy, min_visits, classes, cell)


def payoff_bars(rows):
    rows = sorted(rows, key=lambda r: r["agent"])
    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    y = np.arange(len(rows))
    ax.barh(y, [r["agent"] for r in rows], color=AGENT, height=0.62, label="agent's score per turn")
    ax.scatter([r["opponent_score"] for r in rows], y, color=OTHER, s=14, zorder=3, label="opponent's score per turn")
    ax.axvline(3, color=INK_3, lw=1, ls="--")
    ax.text(3.02, len(rows) - 0.4, "mutual cooperation", color=INK_3, fontsize=8, va="top")
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES[r["opponent"]] for r in rows], fontsize=8)
    ax.set_xlabel("points per turn, random-end matches")
    ax.set_xlim(0, 5)
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    return fig


def value_curves(stream_by_opp, highlight):
    gammas = 1 - np.logspace(-4, -0.5, 80)
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    for field_id, stream in stream_by_opp.items():
        v = tf.value_per_turn(stream, gammas)
        if field_id in highlight:
            ax.plot(1 - gammas, v, lw=1.8, label=NAMES[field_id])
        else:
            ax.plot(1 - gammas, v, lw=0.7, color=INK_3, alpha=0.45)
    ax.axvline(P_END, color=INK, lw=1)
    ax.text(P_END * 1.08, 0.15, "p = 0.00346\n(Axelrod 1980)", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("chance the match ends after a move, p = 1 − γ  (z = 1/γ)")
    ax.set_ylabel("(1 − γ) R(1/γ), points per turn")
    ax.set_ylim(0, 5)
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    return fig


def pole_grid(systems):
    ids = list(systems)
    cols = 6
    rows = int(np.ceil(len(ids) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(8.4, 1.55 * rows))
    theta = np.linspace(0, 2 * np.pi, 200)
    for ax, field_id in zip(axes.flat, ids):
        system = systems[field_id]
        ax.plot(np.cos(theta), np.sin(theta), color=INK_3, lw=0.8)
        ax.axhline(0, color=RULE, lw=0.6)
        ax.axvline(0, color=RULE, lw=0.6)
        zeros = system["zeros"]
        poles = system["poles"]
        ax.scatter(zeros.real, zeros.imag, s=22, facecolors="none", edgecolors=COOP, lw=1)
        ax.scatter(poles.real, poles.imag, s=28, marker="x", color=DEFECT, lw=1.3)
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(NAMES[field_id], fontsize=8, pad=3)
    for ax in list(axes.flat)[len(ids) :]:
        ax.axis("off")
    fig.subplots_adjust(wspace=0.08, hspace=0.32)
    return fig


def s_plane_figure(systems, stream_by_opp, highlight):
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.6), gridspec_kw={"width_ratios": [1, 1.15]})
    for field_id, system in systems.items():
        s = tf.s_plane(system["poles"])
        s = s[np.abs(s) > 1e-9]
        if len(s):
            left.scatter(s.real, s.imag, s=14, marker="x", color=DEFECT if field_id in highlight else INK_3, lw=1,
                         alpha=1 if field_id in highlight else 0.6)
    left.axvline(0, color=INK, lw=0.9)
    left.axvline(-np.log(GAMMA), color=AGENT, lw=1, ls="--")
    left.text(-np.log(GAMMA) + 0.05, 2.9, "s = −ln γ", color=AGENT, fontsize=8)
    left.set_xlim(-4, 0.5)
    left.set_ylim(-3.5, 3.5)
    left.set_yticks([-np.pi, 0, np.pi])
    left.set_yticklabels(["−π", "0", "π"])
    left.set_xlabel("Re s  (decay per move)")
    left.set_ylabel("Im s  (frequency)")
    left.set_title("Matchup poles mapped by s = ln z")

    s_grid = np.logspace(-4, -0.5, 80)
    for field_id in highlight:
        right.plot(s_grid, tf.laplace_value(stream_by_opp[field_id], s_grid), lw=1.6, label=NAMES[field_id])
    right.axvline(-np.log(GAMMA), color=INK, lw=1)
    right.set_xscale("log")
    right.set_ylim(0, 5)
    right.set_xlabel("stopping rate s")
    right.set_ylabel("s·L{r}(s), points per turn")
    right.set_title("Value under exponential stopping")
    right.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def spectrum_figure(plays, order, focus):
    n_bins = 64
    heat = []
    for field_id in order:
        rows = []
        for a, _ in plays[field_id]:
            omega, power = tf.spectrum(a[:512])
            edges = np.linspace(0, np.pi, n_bins + 1)
            idx = np.clip(np.digitize(omega, edges) - 1, 0, n_bins - 1)
            binned = np.bincount(idx, weights=power, minlength=n_bins)
            rows.append(binned)
        heat.append(np.mean(rows, axis=0))
    heat = np.log10(np.asarray(heat) + 1e-3)

    fig = plt.figure(figsize=(8.4, 12.5))
    grid = fig.add_gridspec(2, 2, height_ratios=[3.9, 1], hspace=0.22)
    ax = fig.add_subplot(grid[0, :])
    ax.grid(False)
    image = ax.imshow(heat, aspect="auto", cmap="Greens", extent=[0, 1, len(order), 0], interpolation="nearest")
    ax.set_yticks(np.arange(len(order)) + 0.5)
    ax.set_yticklabels([NAMES[i] for i in order], fontsize=8)
    ax.set_xlabel("frequency ω / π   (1 = alternating every move)")
    ax.set_title("Agent's cooperation spectrum against each opponent (log power, first 512 moves)")
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01)

    for k, field_id in enumerate(focus[:2]):
        sub = fig.add_subplot(grid[1, k])
        a, b = plays[field_id][0]
        for moves, colour, label in ((a, AGENT, "agent"), (b, OTHER, "opponent")):
            omega, power = tf.spectrum(moves[:512])
            sub.plot(omega / np.pi, power, color=colour, lw=1, label=label)
        sub.set_title(f"against {NAMES[field_id]}")
        sub.set_xlabel("ω / π")
        sub.set_ylabel("power")
        sub.legend(fontsize=8)
    return fig


def training_figure(log_path):
    """Reward per turn over training, with the Q-learning agent's exploration
    rate or the PPO agent's policy entropy on the right."""
    episodes, rewards_, second = [], [], []
    with open(log_path) as f:
        reader = csv.DictReader(f)
        column = "epsilon" if "epsilon" in reader.fieldnames else "entropy"
        for row in reader:
            episodes.append(int(row["episode"]))
            rewards_.append(float(row["reward_per_turn"]))
            second.append(float(row[column]))
    window = max(1, len(rewards_) // 80)
    smooth = np.convolve(rewards_, np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(8.2, 3.0))
    lines = ax.plot(episodes[window - 1 :], smooth, color=AGENT, lw=1.5,
                    label=f"reward per turn, mean of {window} episodes")
    ax.set_xlabel("episode (one random-end match against a random opponent)")
    ax.set_ylabel("points per turn")
    twin = ax.twinx()
    if column == "epsilon":
        twin.plot(episodes, second, color=INK_3, lw=1, ls="--")
        twin.set_ylabel("exploration ε", color=INK_3)
    else:
        lines += twin.plot(episodes[window - 1 :], np.convolve(second, np.ones(window) / window, mode="valid"),
                           color=INK_3, lw=1, ls="--", label="policy entropy per move (right axis)")
        twin.set_ylabel("policy entropy per move (nats)", color=INK_3)
        twin.set_ylim(0, np.log(2) * 1.05)
    twin.grid(False)
    twin.spines["right"].set_visible(True)
    ax.legend(handles=lines, loc="lower right" if column == "epsilon" else "center right")
    return fig


def comparison_bars(q_rows, ppo_rows):
    """PPO minus Q-learning, points per turn against each opponent."""
    q_score = {r["opponent"]: r["agent"] for r in q_rows}
    rows = sorted(((r["opponent"], r["agent"] - q_score[r["opponent"]]) for r in ppo_rows), key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    y = np.arange(len(rows))
    ax.barh(y, [d for _, d in rows], color=[AGENT if d >= 0 else OTHER for _, d in rows], height=0.62)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES[fid] for fid, _ in rows], fontsize=8)
    ax.set_xlabel("PPO agent minus Q-learning agent, points per turn (20 random-end matches each)")
    ax.grid(axis="y", visible=False)
    return fig


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def esc(value):
    return html.escape(str(value))


def table(head, rows, cls=""):
    out = [f'<table class="{cls}"><thead><tr>' + "".join(f"<th>{esc(h)}</th>" for h in head) + "</tr></thead><tbody>"]
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def fmt_complex(values):
    parts = []
    for v in sorted(values, key=lambda c: (-abs(c), -c.real)):
        if abs(v.imag) < 1e-9:
            parts.append(f"{v.real:+.3f}")
        else:
            parts.append(f"{v.real:+.3f}{v.imag:+.3f}i")
    return " ".join(parts)


def selection_table(settings):
    selection = settings.get("selection")
    if not selection:
        return ""
    lo, hi = selection["validationSeeds"]
    rows = []
    for seed, score in sorted(selection["runs"].items(), key=lambda item: -item[1]):
        chosen = "kept" if int(seed) == selection["chosen"] else ""
        rows.append([esc(seed), f"{score:.4f}", chosen])
    return table([f"Training seed", f"Validation score / turn (seeds {lo}–{hi})", ""], rows)


def robustness_summary(directory, first):
    path = directory / ("robustness.json" if first == 1 else f"robustness-{first}.json")
    if not path.exists():
        return "–"
    rob = json.loads(path.read_text())
    seeds = [r["seed"] for r in rob["rows"]]
    return f"{rob['wins']} of {rob['seeds']} won (seeds {seeds[0]}–{seeds[-1]}); median rank {rob['medianRank']}, worst {rob['worstRank']}"


def agent_summary(policy, evaluation, directory, agent_id):
    """One agent's column of the comparison table."""
    selection = policy["settings"].get("selection", {})
    tournament = evaluation.get("tournament")
    if tournament:
        ids = tournament["ids"]
        reference = (f"rank {tournament['ranking'].index(agent_id) + 1} of {len(ids)}, "
                     f"{tournament['median_scores'][ids.index(agent_id)]:.3f} per turn")
    else:
        reference = "–"
    return [
        f"{selection['runs'][str(selection['chosen'])]:.4f}" if selection else "–",
        f"{evaluation['estimated_score']:.3f}",
        reference,
        robustness_summary(directory, 1),
        robustness_summary(directory, 101),
        f"{len(policy.get('q') or policy.get('p'))}",
    ]


def agents_match(q_table, p_table, seeds):
    """The two frozen agents against each other: mean points per turn."""
    q_scores, p_scores = [], []
    for seed in seeds:
        match = axl.Match((QTablePlayer(q_table), PPOPlayer(p_table)), prob_end=P_END, seed=seed)
        match.play()
        q_score, p_score = match.final_score_per_turn()
        q_scores.append(q_score)
        p_scores.append(p_score)
    return float(np.mean(q_scores)), float(np.mean(p_scores))


GROUP_PHASES = ("11-40", "41-100", "101+")
GROUP_HISTORIES = ("CC CC", "DC CC", "CC DC")  # mutual C; its defection two rounds ago went unanswered; it just defected


def _validation_rows(table):
    """A PPO table's head-to-head rows on the validation matches (a worker)."""
    return head_to_head(table, VALIDATION_SEEDS, PPOPlayer)


def run_groups(settings):
    """Why the PPO runs' validation scores fall into two groups.

    The runs split at the widest gap between consecutive scores. The split
    state is the state, visited at least 1,000 times in an average run, whose
    P(C) separates the two groups by the widest margin; its entry state is the
    mutual-cooperation state with the same phase, trust and reciprocity. The
    transplant test gives the three best lower runs the upper group's mean
    P(C) in the split state, then in both states, and scores them again on the
    validation matches. Cached in rl/out/ppo/groups.json until the runs change."""
    out = PPO_POLICY_PATH.parent
    path = out / "groups.json"
    runs = {int(seed): score for seed, score in settings["selection"]["runs"].items()}
    if path.exists():
        cached = json.loads(path.read_text())
        if cached["runs"] == {str(seed): score for seed, score in runs.items()}:
            return cached
    order = sorted(runs, key=lambda s: -runs[s])
    cut = 1 + int(np.argmax([runs[a] - runs[b] for a, b in zip(order, order[1:])]))
    upper, lower = order[:cut], order[cut:]
    policies = {s: load_policy(out / "runs" / f"seed-{s}" / "policy.json") for s in order}
    common = sorted(set.intersection(*(set(policies[s]["p"]) for s in order)))

    def p_of(key, group):
        return [policies[s]["p"][key] for s in group]

    def visits_of(key, group):
        return float(np.mean([sum(policies[s]["visits"][key]) for s in group]))

    def margin(key):
        return max(min(p_of(key, lower)) - max(p_of(key, upper)), min(p_of(key, upper)) - max(p_of(key, lower)))

    split = max((k for k in common if visits_of(k, order) >= 1000), key=margin)
    entry = split.rsplit("|", 1)[0] + "|CC CC"
    donor = {key: float(np.mean(p_of(key, upper))) for key in (split, entry)}
    patients = lower[:3]
    tables = [policies[s]["p"] for s in order]
    tables += [{**policies[s]["p"], split: donor[split]} for s in patients]
    tables += [{**policies[s]["p"], **donor} for s in patients]
    print(f"scoring {len(order)} PPO runs and {2 * len(patients)} transplants on the validation matches ...", flush=True)
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(_validation_rows, tables))

    def score(index):
        return float(np.mean([r["agent"] for r in rows[index]]))

    trust, reciprocity = split.split("|")[1:3]
    cycle = []
    for phase in GROUP_PHASES:
        for history in GROUP_HISTORIES:
            key = "|".join((phase, trust, reciprocity, history))
            if key in common:
                cycle.append({"state": key, "upper": p_of(key, upper), "lower": p_of(key, lower),
                              "upperVisits": visits_of(key, upper), "lowerVisits": visits_of(key, lower)})
    n, m = len(order), len(patients)
    result = {
        "runs": {str(seed): score_ for seed, score_ in runs.items()},
        "upper": upper,
        "lower": lower,
        "split": split,
        "entry": entry,
        "donor": donor,
        "entryLogitsLower": [policies[s]["logit"][entry] for s in lower],
        "perOpponent": {str(s): {r["opponent"]: [r["agent"], r["agent_coop"]] for r in rows[i]} for i, s in enumerate(order)},
        "transplant": [{"seed": s, "original": score(order.index(s)), "split": score(n + i), "both": score(n + m + i)}
                       for i, s in enumerate(patients)],
        "cycle": cycle,
    }
    path.write_text(json.dumps(result, indent=1))
    return result


def group_gaps(groups):
    """Per opponent, best gap first: both groups' mean validation score and cooperation."""
    per = groups["perOpponent"]
    rows = []
    for opponent in per[str(groups["upper"][0])]:
        up = np.mean([per[str(s)][opponent] for s in groups["upper"]], axis=0)
        low = np.mean([per[str(s)][opponent] for s in groups["lower"]], axis=0)
        rows.append({"opponent": opponent, "upper": float(up[0]), "lower": float(low[0]), "gap": float(up[0] - low[0]),
                     "upperCoop": float(up[1]), "lowerCoop": float(low[1])})
    return sorted(rows, key=lambda r: -r["gap"])


def ppo_section(args, q_policy, q_evaluation):
    """Section 8: the PPO agent next to the Q-learning agent. Empty until
    python -m rl.ppo and python -m rl.evaluate --agent ppo have run."""
    out = PPO_POLICY_PATH.parent
    if not PPO_POLICY_PATH.exists() or not (out / "evaluation.json").exists():
        return ""
    policy = load_policy(PPO_POLICY_PATH)
    p, v, visits, settings = policy["p"], policy["v"], policy["visits"], policy["settings"]
    evaluation = json.loads((out / "evaluation.json").read_text())
    rows = evaluation["head_to_head"]
    q_score = {r["opponent"]: r["agent"] for r in q_evaluation["head_to_head"]}

    q_column = agent_summary(q_policy, q_evaluation, POLICY_PATH.parent, "rlagent")
    p_column = agent_summary(policy, evaluation, out, "ppoagent")
    q_vs, p_vs = agents_match(q_policy["q"], p, range(1, 21))
    measures = [
        f"Validation score (matches on seeds {settings['selection']['validationSeeds'][0]}–"
        f"{settings['selection']['validationSeeds'][1]})",
        "Head-to-head score (seeds 1–20)",
        "Reference tournament (axelrod.Tournament)",
        "Random-end tournaments",
        "Fresh tournament seeds",
        "States in the table",
    ]
    comparison = table(["Measure", "Q-learning agent", "PPO agent"],
                       [[esc(m), esc(a), esc(b)] for m, a, b in zip(measures, q_column, p_column)]
                       + [["Against each other (20 random-end matches)", f"{q_vs:.3f} per turn", f"{p_vs:.3f} per turn"]],
                       "wide")

    mixed = [k for k in p if sum(visits[k]) >= 1000 and 0.05 <= p[k] <= 0.95]
    mixed_rows = []
    for key in sorted(mixed, key=lambda k: -sum(visits[k]))[:16]:
        mixed_rows.append([f"<code>{esc(key)}</code>", f"{p[key]:.3f}", f"{v[key]:.3f}", f"{sum(visits[key]):,}"])
    share = sum(sum(visits[k]) for k in mixed) / sum(sum(n) for n in visits.values())

    payoff_rows = []
    for r in sorted(rows, key=lambda r: -r["agent"]):
        diff = r["agent"] - q_score[r["opponent"]]
        payoff_rows.append([esc(NAMES[r["opponent"]]), f"{r['agent']:.3f}", f"{r['opponent_score']:.3f}",
                            f"{100 * r['agent_coop']:.0f}%", f"{100 * r['opponent_coop']:.0f}%",
                            f"{q_score[r['opponent']]:.3f}", f"{diff:+.3f}"])

    table_rows = []
    with open(REPORT_DIR / "ppo_table.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["phase", "trust", "reciprocity", "last_two_rounds", "p_cooperate", "value", "visits"])
        for key in sorted(p):
            phase, trust, recip, hist = key.split("|")
            writer.writerow([phase, trust, recip, hist, p[key], v[key], sum(visits[key])])
    for key in sorted(p, key=lambda k: (-sum(visits[k]), k)):
        phase, trust, recip, hist = key.split("|")
        table_rows.append([esc(phase), esc(trust), esc(recip), f"<code>{esc(hist)}</code>", f"{p[key]:.3f}",
                           f"{v[key]:.3f}", f"{sum(visits[key]):,}"])

    floor = settings["stateFloor"]
    averaging = (f"Each state's gradient is averaged over that state's own samples (at least {floor} per step), "
                 "so rarely visited states learn as well as common ones."
                 if floor else "The gradient is averaged over each minibatch, as in standard PPO.")
    entropy = settings["entropy"]
    facts = [
        ("Training matches", f"{settings['episodes']:,}"),
        ("Matches per update", f"{settings['batch']}"),
        ("GAE λ", f"{settings['lambda']}"),
        ("Clip ε", f"{settings['clip']}"),
        ("Entropy bonus c", f"{entropy[0]} → {entropy[1]}"),
        ("Runs, best kept", f"{len(settings['selection']['runs'])}"),
    ]
    groups = run_groups(settings)
    gaps = group_gaps(groups)
    scores = {int(s): x for s, x in settings["selection"]["runs"].items()}
    upper = [scores[s] for s in groups["upper"]]
    lower = [scores[s] for s in groups["lower"]]
    big = [r for r in gaps if r["gap"] >= 0.1]
    big_share = sum(r["gap"] for r in big) / sum(r["gap"] for r in gaps)
    logits = groups["entryLogitsLower"]
    transplant = groups["transplant"]
    closed = [(t["both"] - t["original"]) / (np.mean(upper) - t["original"]) for t in transplant]
    before = ", ".join(f"{t['original']:.3f}" for t in transplant)
    after = ", ".join(f"{t['both']:.3f}" for t in transplant)
    cycle_rows = []
    for c in groups["cycle"]:
        cycle_rows.append([f"<code>{esc(c['state'])}</code>",
                           f"{np.mean(c['upper']):.3f} ({min(c['upper']):.3f}–{max(c['upper']):.3f})",
                           f"{np.mean(c['lower']):.3f} ({min(c['lower']):.3f}–{max(c['lower']):.3f})",
                           f"{c['upperVisits']:,.0f}", f"{c['lowerVisits']:,.0f}"])
    groups_html = (
        f"<p><strong>Two groups of runs.</strong> The {len(scores)} runs fall into two groups: {len(upper)} score "
        f"{min(upper):.3f}–{max(upper):.3f} on the validation matches and {len(lower)} score "
        f"{min(lower):.3f}–{max(lower):.3f}. {len(big)} opponents that let an occasional defection pass account for "
        f"{100 * big_share:.0f}% of the difference: {esc(', '.join(NAMES[r['opponent']] for r in big))}. Against them "
        f"the upper runs cooperate {100 * np.mean([r['upperCoop'] for r in big]):.0f}% of the time and the lower runs "
        f"{100 * np.mean([r['lowerCoop'] for r in big]):.0f}%. The table shows why. In <code>{esc(groups['split'])}</code>, "
        "where its defection two rounds ago went unanswered, every upper run defects again and every lower run "
        "cooperates. Followed by C in <code>CC DC</code>, that makes the upper runs alternate D and C from move "
        f"{groups['split'].split('|')[0].split('-')[0]}. The lower runs almost never defect in "
        f"<code>{esc(groups['entry'])}</code> (logit {min(logits):.1f} to {max(logits):.1f}), so they seldom reach "
        "the state where the alternation would continue and never learned it there. They start alternating only "
        "after move 100. Giving the three best lower runs the upper group's P(C) in "
        f"<code>{esc(groups['split'])}</code> alone moves their validation scores by at most {max(abs(t['split'] - t['original']) for t in transplant):.4f}; in both "
        f"states it raises them from {before} to {after}, {100 * min(closed):.0f}–{100 * max(closed):.0f}% of the way "
        "to the upper group's mean.</p>"
        '<div class="table-wrap">'
        + table(["State", "P(C), upper runs", "P(C), lower runs", "Visits, upper", "Visits, lower"], cycle_rows)
        + "</div>"
    )
    figures = {
        "grid": svg(probability_grid(policy, args.min_visits)),
        "diff": svg(comparison_bars(q_evaluation["head_to_head"], rows)),
        "training": svg(training_figure(out / "training_log.csv")),
    }
    return f"""
<h2><span class="num">8</span>A PPO agent on the same states</h2>
<p>Proximal policy optimisation (PPO) learns the policy itself instead of action values. The PPO agent reads exactly the state of section 1 but keeps two numbers per state: a probability of cooperating, P(C | s) = σ(θ<sub>s</sub>), and a value V(s) in points per turn. Training plays batches of {settings['batch']} random-end matches with the current policy, estimates each move's advantage with GAE, and moves the logits θ along PPO's clipped objective:</p>
<div class="formula">δ_t = (1 − γ)·r_t + γ·V(s_t+1) − V(s_t)        A_t = δ_t + γλ·A_t+1
maximise  mean( min(ρ_t·A_t, clip(ρ_t, 1 − ε, 1 + ε)·A_t) ) + c·mean( H(π(·|s_t)) ),   ρ_t = π(a_t|s_t) / π_old(a_t|s_t)</div>
<p>{esc(averaging)} The frozen agent draws every move from its probabilities, so it is stochastic. In a state that different opponents share it can mix C and D, which a greedy table cannot. As for the Q-learning agent, several runs were trained and the best on the validation matches was kept.</p>
<dl class="facts">{"".join(f"<div><dt>{esc(k)}</dt><dd>{esc(val)}</dd></div>" for k, val in facts)}</dl>
<div class="table-wrap">{comparison}</div>
<figure>{figures['grid']}<figcaption>The PPO agent's probability of cooperating in each state, in percent, laid out as in section 1. Blue cells lean to C and orange cells to D; the deeper the colour, the further from a coin flip. Grey cells were visited fewer than {args.min_visits:,} times in training.</figcaption></figure>
<p>States where the policy still mixes, cooperating with a probability between 5% and 95%, among those visited at least 1,000 times; together they hold {100 * share:.1f}% of all training moves.</p>
<div class="table-wrap">{table(["State", "P(C)", "V(s)", "Visits"], mixed_rows)}</div>
<figure>{figures['diff']}<figcaption>Where the two agents differ: the PPO agent's score per turn minus the Q-learning agent's, against each opponent.</figcaption></figure>
<div class="table-wrap">{table(["Opponent", "PPO / turn", "Opponent / turn", "PPO C", "Opponent C", "Q-learning / turn", "PPO − Q"], payoff_rows, "wide")}</div>
<details>
  <summary>Every state with P(C) and V (also in ppo_table.csv)</summary>
  <div class="table-wrap">{table(["Phase", "Trust", "Reciprocity", "Last two rounds", "P(C)", "V(s)", "Visits"], table_rows, "wide lookup")}</div>
</details>
<figure>{figures['training']}<figcaption>Reward per turn during PPO training (rolling mean; the moves are sampled from the policy) and the policy's mean entropy per move, which starts at ln 2 for a coin flip.</figcaption></figure>
<div class="table-wrap">{selection_table(settings)}</div>
{groups_html}
"""


def build(args):
    policy = load_policy()
    q = policy["q"]
    visits = policy["visits"]
    settings = policy["settings"]
    evaluation_path = POLICY_PATH.parent / "evaluation.json"
    evaluation = json.loads(evaluation_path.read_text()) if evaluation_path.exists() else {}
    rows = evaluation.get("head_to_head")
    if not rows:
        raise SystemExit("Run python -m rl.evaluate first: the report reads rl/out/evaluation.json.")

    seeds = range(1, args.seeds + 1)
    plays = simulate(q, seeds, args.turns)
    stream = {fid: np.mean([rewards(a, b) for a, b in runs], axis=0) for fid, runs in plays.items()}
    systems = {fid: tf.matchup_system([tf.joint_codes(a, b) for a, b in runs], PAYOFF) for fid, runs in plays.items()}
    by_score = [r["opponent"] for r in sorted(rows, key=lambda r: r["agent"])]
    highlight = [fid for fid in ("tft", "cooperator", "joss", "random", "grudger", "harrington") if fid in stream]
    focus = [fid for fid in ("cooperator", "joss") if fid in plays]

    values_at_p = {fid: float(tf.value_per_turn(s, GAMMA)[0]) for fid, s in stream.items()}
    start_key = next(k for k in q if k.endswith("|-- --"))
    learned_start = max(q[start_key])
    mean_value = float(np.mean(list(values_at_p.values())))

    robustness_path = POLICY_PATH.parent / "robustness.json"
    robustness = json.loads(robustness_path.read_text()) if robustness_path.exists() else None
    if robustness:
        rob = robustness
        robustness_text = (
            f"Across tournament seeds 1–{rob['seeds']} it ranked first in <strong>{rob['wins']} of {rob['seeds']}</strong> "
            f"(median rank {rob['medianRank']}, worst {rob['worstRank']}), using the app's engine, which plays the "
            "same matches as the library."
        )
    else:
        robustness_text = ""

    tournament = evaluation.get("tournament")
    if tournament:
        ids = tournament["ids"]
        rank = tournament["ranking"].index("rlagent") + 1
        top = [(NAMES[i], tournament["median_scores"][ids.index(i)]) for i in tournament["ranking"][:6]]
        headline = (
            f"In the random-end tournament with all {len(ids) - 1} strategies (seed {tournament['seed']}, "
            f"{tournament['repetitions']} repetitions) the agent ranked <strong>{rank} of {len(ids)}</strong>."
        )
        top_table = table(["#", "Strategy", "Score / turn"], [[k + 1, esc(n), f"{s:.3f}"] for k, (n, s) in enumerate(top)])
    else:
        headline = "Run <code>python -m rl.evaluate --tournament</code> to add the full tournament result."
        top_table = ""

    # Lookup table rows, most visited first
    REPORT_DIR.mkdir(exist_ok=True)
    lookup_rows = []
    for key in sorted(q, key=lambda k: (-sum(visits.get(k, [0, 0])), k)):
        phase, trust, recip, hist = key.split("|")
        qc, qd = q[key]
        n = visits.get(key, [0, 0])
        action = "C" if qc >= qd else "D"
        lookup_rows.append([esc(phase), esc(trust), esc(recip), f"<code>{esc(hist)}</code>", f"{qc:.4f}", f"{qd:.4f}",
                            f"{qc - qd:+.4f}", f'<span class="act {action.lower()}">{action}</span>', f"{n[0] + n[1]:,}"])
    with open(REPORT_DIR / "lookup_table.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["phase", "trust", "reciprocity", "last_two_rounds", "q_cooperate", "q_defect", "advantage",
                         "action", "visits"])
        for key in sorted(q):
            phase, trust, recip, hist = key.split("|")
            qc, qd = q[key]
            writer.writerow([phase, trust, recip, hist, qc, qd, qc - qd, "C" if qc >= qd else "D",
                             sum(visits.get(key, [0, 0]))])

    payoff_rows = []
    for r in sorted(rows, key=lambda r: -r["agent"]):
        system = systems[r["opponent"]]
        payoff_rows.append([
            esc(NAMES[r["opponent"]]), f"{r['agent']:.3f}", f"{r['opponent_score']:.3f}",
            f"{100 * r['agent_coop']:.0f}%", f"{100 * r['opponent_coop']:.0f}%",
            f"{values_at_p[r['opponent']]:.3f}", f"<code>{esc(fmt_complex(system['poles']))}</code>",
        ])

    stage = (
        '<table class="stage"><thead><tr><th></th><th>Opponent C</th><th>Opponent D</th></tr></thead><tbody>'
        "<tr><th>Agent C</th><td>R = 3, 3</td><td>S = 0, T = 5</td></tr>"
        "<tr><th>Agent D</th><td>T = 5, S = 0</td><td>P = 1, 1</td></tr></tbody></table>"
    )

    figures = {
        "lookup": svg(lookup_grid(policy, args.min_visits)),
        "payoffs": svg(payoff_bars(rows)),
        "values": svg(value_curves(stream, highlight)),
        "poles": svg(pole_grid({fid: systems[fid] for fid in by_score[::-1]})),
        "splane": svg(s_plane_figure(systems, stream, highlight)),
        "spectrum": svg(spectrum_figure(plays, by_score[::-1], focus)),
        "training": svg(training_figure(POLICY_PATH.parent / "training_log.csv")),
    }

    template = (Path(__file__).parent / "report_template.html").read_text(encoding="utf-8")
    replacements = {
        "{{HEADLINE}}": f"{headline} {robustness_text}",
        "{{TOP_TABLE}}": top_table,
        "{{EPISODES}}": f"{settings['episodes']:,}",
        "{{STATES}}": f"{len(q)}",
        "{{GAMMA}}": f"{GAMMA:.5f}",
        "{{P_END}}": f"{P_END}",
        "{{EPSILON}}": f"{settings['epsilon'][0]} → {settings['epsilon'][1]}",
        "{{ALPHA}}": f"n^−{settings['alphaPower']} (floor {settings['alphaMin']})",
        "{{SEEDS}}": f"{len(seeds)}",
        "{{TURNS}}": f"{args.turns:,}",
        "{{LEARNED_START}}": f"{learned_start:.3f}",
        "{{MEAN_VALUE}}": f"{mean_value:.3f}",
        "{{STAGE_TABLE}}": stage,
        "{{PAYOFF_TABLE}}": table(["Opponent", "Agent / turn", "Opponent / turn", "Agent C", "Opponent C",
                                    "(1−γ)R(1/γ)", "Poles of the fitted chain"], payoff_rows, "wide"),
        "{{LOOKUP_TABLE}}": table(["Phase", "Trust", "Reciprocity", "Last two rounds", "Q(C)", "Q(D)", "Q(C) − Q(D)",
                                   "Plays", "Visits"], lookup_rows, "wide lookup"),
        "{{MIN_VISITS}}": f"{args.min_visits:,}",
        "{{SELECTION_TABLE}}": selection_table(settings),
        "{{AXELROD}}": esc(axl.__version__),
        "{{PPO_SECTION}}": ppo_section(args, policy, evaluation),
    }
    for name, figure in figures.items():
        replacements["{{FIG_" + name.upper() + "}}"] = figure
    page = template
    for marker, value in replacements.items():
        page = page.replace(marker, value)
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {REPORT_DIR / 'index.html'} and lookup_table.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", type=int, default=8, help="replays per opponent")
    parser.add_argument("--turns", type=int, default=2000, help="length of each replay")
    parser.add_argument("--min-visits", type=int, default=100, help="hide grid cells trained on fewer visits")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
