"""Fred Mauk's entry (K78R) to Axelrod's second tournament.

The axelrod library does not implement it. The Fortran K78R simply calls GRASR,
Jim Graaskamp's program from the first tournament (grasr.f in
Axelrod-Python/TourExec). This translation mirrors SecondByMauk in
js/strategies.js line for line, including when random numbers are drawn, so the
two give identical matches for the same seed.
"""

import axelrod as axl

C, D = axl.Action.C, axl.Action.D


class SecondByMauk(axl.Player):
    """Tit For Tat for 50 moves, a probe on move 51, five more moves of Tit For
    Tat, then a decision on move 57:

    - opponent scored 135 or less: assume RANDOM and defect for good;
    - replies look like Tit For Tat or its own twin: Tit For Tat;
    - replies look like the program ANALOGY: cooperate until move 118;
    - otherwise Tit For Tat with a random defection every 6 to 15 moves.
    """

    name = "Second by Mauk"
    classifier = {
        "memory_depth": float("inf"),
        "stochastic": True,
        "long_run_time": False,
        "inspects_source": False,
        "manipulates_source": False,
        "manipulates_state": False,
    }

    def __init__(self) -> None:
        super().__init__()
        # NMOV(1..4): rounds 52-55, own C/D coded 2/4 plus opponent C/D coded 0/1.
        self.nmov = [0, 0, 0, 0]
        self.mmove = 0
        self.igame = 0  # plan from move 58: 1 random defections, 2 TFT, 3 defect, 4 cooperate
        self.n = 0  # moves until the next random defection

    def _opponent_score(self, opponent):
        game = self.match_attributes["game"]
        return sum(game.score(pair)[1] for pair in zip(self.history, opponent.history))

    def _reset_countdown(self):
        self.n = int(self._random.random() * 10.0 + 5.0)

    def strategy(self, opponent):
        moven = len(self.history) + 1
        if moven == 1:
            return C
        jpick = opponent.history[-1]
        if moven < 51:
            return jpick
        if moven == 51:
            return D
        if moven < 57:
            if moven > 52:
                self.nmov[moven - 53] = self.mmove + (1 if jpick == D else 0)
            self.mmove = 2 if jpick == C else 4
            return jpick
        if moven == 57:
            if self._opponent_score(opponent) <= 135:
                self.igame = 3
                return D
            n1, n2, n3, n4 = self.nmov
            # Fortran: GO TO (12, 12, 30, 31, 32), NMOV(2)
            tft_or_twin = (n2 == 4 and n1 == 3 and n3 == 3) or (n2 == 5 and n1 == 5 and n3 == 5)
            analogy = n2 == 3 and n1 == 2 and n3 == 4 and n4 == 2
            if tft_or_twin:
                self.igame = 2
                return C
            if analogy:
                self.igame = 4
                return C
            self.igame = 1
            self._reset_countdown()
            return C
        if self.igame == 1:
            if self.n <= 0:
                self._reset_countdown()
                return D
            self.n -= 1
            return jpick
        if self.igame == 2:
            return jpick
        if self.igame == 3:
            return D
        # Cooperate until move 118, then Tit For Tat.
        if moven >= 118:
            self.igame = 2
        return C
