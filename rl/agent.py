"""The learning agents: what they observe, how they play, how they are saved.

The Q-learning agent (rl/train.py) and the PPO agent (rl/ppo.py) read the same
state; they differ in what they keep per state and in how they choose a move.

State, read before every move:
    phase        the turn number in buckets 1-10, 11-40, 41-100, 101+
    trust        the opponent's cooperation rate so far: high (>= 0.9),
                 mid (>= 0.6) or low
    reciprocity  whether the opponent's cooperation follows the agent's:
                 R if P(C after agent's C) - P(C after agent's D) >= 0.5,
                 otherwise U (unresponsive). The two rates start from one
                 imagined reply each, a C after a C and a D after a D, so an
                 opponent counts as reciprocal until shown otherwise.
    last rounds  the last two rounds, oldest first, each as the agent's move
                 then the opponent's, e.g. "CC CD"; "--" is a round not yet played

A state key looks like "11-40|high|R|CC CD". js/strategies.js implements the
same encoding, so the app plays exactly the moves this module plays.

The random end is not part of the state. Each move ends the match with chance
P_END whatever has happened, so the expected number of moves left is always
1 / P_END (about 289). It enters through the discount GAMMA = 1 - P_END: the
expected payoff of a match is the discounted sum of its rewards.

Q-values are kept in points per turn, (1 - GAMMA) times the discounted sum, so
Q = 3.0 means "worth mutual cooperation from here on".
"""

import json
from pathlib import Path

import axelrod as axl

C, D = axl.Action.C, axl.Action.D
ACTIONS = (C, D)

P_END = 0.00346  # Axelrod's second tournament: chance a match ends after each move
GAMMA = 1 - P_END
PHASES = ((10, "1-10"), (40, "11-40"), (100, "41-100"))
PHASE_LABELS = ("1-10", "11-40", "41-100", "101+")
TRUST = ((0.9, "high"), (0.6, "mid"))
TRUST_LABELS = ("high", "mid", "low")
RECIPROCITY = 0.5
RECIPROCITY_LABELS = ("R", "U")

ROOT = Path(__file__).resolve().parent.parent
POLICY_PATH = ROOT / "rl" / "out" / "policy.json"
JS_POLICY_PATH = ROOT / "js" / "agent_policy.js"
PPO_POLICY_PATH = ROOT / "rl" / "out" / "ppo" / "policy.json"
JS_PPO_POLICY_PATH = ROOT / "js" / "ppo_policy.js"


class Features:
    """Running summary of a match from the agent's side; key() is the state."""

    def __init__(self):
        self.played = 0
        self.opp_coops = 0
        self.after_c = 0  # opponent moves that followed an agent C ...
        self.c_after_c = 0  # ... and how many of them were C
        self.after_d = 0
        self.c_after_d = 0
        self.rounds = []  # "CD"-style strings for the last two rounds

    def observe(self, own, opp):
        """Record one round, given as the agent's move and the opponent's."""
        if self.played:
            previous_own = self.rounds[-1][0]
            if previous_own == "C":
                self.after_c += 1
                self.c_after_c += opp == C
            else:
                self.after_d += 1
                self.c_after_d += opp == C
        self.played += 1
        self.opp_coops += opp == C
        self.rounds = (self.rounds + [str(own) + str(opp)])[-2:]

    def phase(self):
        turn = self.played + 1
        for limit, label in PHASES:
            if turn <= limit:
                return label
        return PHASE_LABELS[-1]

    def trust(self):
        rate = self.opp_coops / self.played if self.played else 1.0
        for limit, label in TRUST:
            if rate >= limit:
                return label
        return TRUST_LABELS[-1]

    def reciprocity(self):
        after_own_c = (self.c_after_c + 1) / (self.after_c + 1)
        after_own_d = self.c_after_d / (self.after_d + 1)
        return RECIPROCITY_LABELS[0] if after_own_c - after_own_d >= RECIPROCITY else RECIPROCITY_LABELS[1]

    def key(self):
        rounds = ["--"] * (2 - len(self.rounds)) + self.rounds
        return f"{self.phase()}|{self.trust()}|{self.reciprocity()}|{rounds[0]} {rounds[1]}"


def greedy(q):
    """Cooperate unless defecting is worth strictly more."""
    return C if q[0] >= q[1] else D


class QTablePlayer(axl.Player):
    """The trained agent, frozen: it plays the greedy action of its Q-table.

    States it never met in training fall back to Tit For Tat.
    """

    name = "Q-learning agent"
    classifier = {
        "memory_depth": float("inf"),
        "stochastic": False,
        "long_run_time": False,
        "inspects_source": False,
        "manipulates_source": False,
        "manipulates_state": False,
    }

    def __init__(self, table=None):
        super().__init__()
        self.table = table if table is not None else load_policy()["q"]
        self.features = Features()

    def __repr__(self):
        return self.name

    def strategy(self, opponent):
        if len(self.history):
            self.features.observe(self.history[-1], opponent.history[-1])
        q = self.table.get(self.features.key())
        if q is None:
            return opponent.history[-1] if len(opponent.history) else C
        return greedy(q)


class PPOPlayer(axl.Player):
    """The PPO agent, frozen: it cooperates with its learned probability P(C | s).

    The draw comes from the player's own random generator, which the match
    seeds, so the agent is classified as stochastic and a seed fixes its moves.
    States it never met in training fall back to Tit For Tat.
    """

    name = "PPO agent"
    classifier = {
        "memory_depth": float("inf"),
        "stochastic": True,
        "long_run_time": False,
        "inspects_source": False,
        "manipulates_source": False,
        "manipulates_state": False,
    }

    def __init__(self, table=None):
        super().__init__()
        self.table = table if table is not None else load_policy(PPO_POLICY_PATH)["p"]
        self.features = Features()

    def __repr__(self):
        return self.name

    def strategy(self, opponent):
        if len(self.history):
            self.features.observe(self.history[-1], opponent.history[-1])
        p = self.table.get(self.features.key())
        if p is None:
            return opponent.history[-1] if len(opponent.history) else C
        return self._random.random_choice(p)


def state_spec():
    return {
        "phases": [limit for limit, _ in PHASES],
        "phaseLabels": list(PHASE_LABELS),
        "trust": [limit for limit, _ in TRUST],
        "trustLabels": list(TRUST_LABELS),
        "reciprocity": RECIPROCITY,
        "reciprocityLabels": list(RECIPROCITY_LABELS),
        "pEnd": P_END,
        "gamma": GAMMA,
    }


def save_policy(q, visits, settings, path=POLICY_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    policy = {
        "settings": settings,
        "state": state_spec(),
        "q": {key: list(values) for key, values in sorted(q.items())},
        "visits": {key: list(values) for key, values in sorted(visits.items())},
    }
    path.write_text(json.dumps(policy, indent=1))
    return policy


def save_ppo_policy(probabilities, logits, values, visits, settings, path=PPO_POLICY_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    policy = {
        "settings": settings,
        "state": state_spec(),
        "p": {key: probabilities[key] for key in sorted(probabilities)},
        "logit": {key: logits[key] for key in sorted(logits)},
        "v": {key: values[key] for key in sorted(values)},
        "visits": {key: list(visits[key]) for key in sorted(visits)},
    }
    path.write_text(json.dumps(policy, indent=1))
    return policy


def load_policy(path=POLICY_PATH):
    return json.loads(Path(path).read_text())


def export_js(policy, path=JS_POLICY_PATH, variable="AXL_AGENT_POLICY", command="python -m rl.train",
              source=POLICY_PATH):
    """Write the policy where the app picks it up (a script, so it also loads
    from the file system)."""
    body = json.dumps(policy, separators=(",", ":"))
    path.write_text(
        f"// Generated by `{command}` from {source.relative_to(ROOT).as_posix()}. Do not edit.\n"
        f"globalThis.{variable} = {body};\n"
    )


def export_ppo_js(policy):
    export_js(policy, JS_PPO_POLICY_PATH, "AXL_PPO_POLICY", "python -m rl.ppo", PPO_POLICY_PATH)
