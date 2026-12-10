/*
 * Axelrod Tournament Lab: strategies.
 *
 * Ports of the Python `axelrod` library's implementations (dev branch), kept
 * line-for-line close to the originals so that random numbers are drawn in the
 * same order. The one exception is Fred Mauk's K78R, which the library does
 * not implement: it is translated from the original Fortran (the GRASR routine
 * in Axelrod-Python/TourExec).
 *
 * Groups:
 *   axelrod2      the top 20 entries of Axelrod's second tournament (1980b),
 *                 in reported rank order
 *   axelrod2more  the other entries of that tournament the library implements
 *   gradual       Gradual (Beaufils, Delahaye & Mathieu 1997)
 *   sp2012        the strategies of Stewart & Plotkin's 2012 tournament
 */
(function (root) {
  "use strict";

  const Axl = root.Axl || (typeof require === "function" ? require("./engine.js") : null);
  const { C, D, Player, last, detectCycle, DEFAULT_GAME } = Axl;
  const flip = (action) => 1 - action;

  // ---------------------------------------------------------------------------
  // Shared building blocks
  // ---------------------------------------------------------------------------

  class TitForTat extends Player {
    strategy(opponent) {
      if (!this.history.length) return C;
      return last(opponent.history) === D ? D : C;
    }
  }

  // Four-vector strategies: P(C | CC), P(C | CD), P(C | DC), P(C | DD), where
  // the first letter is this player's previous move.
  class MemoryOnePlayer extends Player {
    constructor(fourVector, initial = C) {
      super();
      this.fourVector = fourVector;
      this.initial = initial;
    }

    strategy(opponent) {
      if (!opponent.history.length) return this.initial;
      const p = this.fourVector[last(this.history) * 2 + last(opponent.history)];
      return this._random.randomChoice(p);
    }
  }

  // Linear-relation (zero-determinant) players, Hilbe et al. 2013, eq. 14.
  class LRPlayer extends MemoryOnePlayer {
    constructor(phi, s) {
      super(null);
      this.phi = phi;
      this.s = s;
    }

    baseline() {
      throw new Error("baseline() is not implemented");
    }

    receiveMatchAttributes() {
      const [R, P, S, T] = this.matchAttributes.game.RPST();
      const l = this.baseline(R, P);
      const phi = this.phi;
      const s = this.s;
      const sMin = -Math.min((T - l) / (l - S), (l - S) / (T - l));
      if (l < P || l > R || s > 1 || s < sMin) {
        throw new Error("Zero-determinant parameters are not enforceable for these payoffs.");
      }
      const p1 = 1 - phi * (1 - s) * (R - l);
      const p2 = 1 - phi * (s * (l - S) + (T - l));
      const p3 = phi * (l - S + s * (T - l));
      const p4 = phi * (1 - s) * (l - P);
      this.fourVector = checkedFourVector([p1, p2, p3, p4]);
    }
  }

  function checkedFourVector(vector) {
    if (!vector.every((p) => p >= 0 && p <= 1)) {
      throw new Error(`Probabilities ${vector.join(", ")} are not all between 0 and 1.`);
    }
    return vector;
  }

  // ---------------------------------------------------------------------------
  // Axelrod's second tournament, top 20 (reported rank order)
  // ---------------------------------------------------------------------------

  // 2. K61R, Danny C Champion
  class SecondByChampion extends Player {
    strategy(opponent) {
      const currentRound = this.history.length;
      if (currentRound < 10) return C;
      if (currentRound < 25) return last(opponent.history);
      const defectionProp = opponent.defections / opponent.history.length;
      if (last(opponent.history) === D) {
        const r = this._random.random();
        if (defectionProp >= Math.max(0.4, r)) return D;
      }
      return C;
    }
  }

  // 3. K42R, Otto Borufsen
  class SecondByBorufsen extends Player {
    constructor() {
      super();
      this.cdCounts = 0;
      this.ccCounts = 0;
      this.mutualDefectStreak = 0;
      this.echoStreak = 0;
      this.flipNextDefect = false;
      this.mode = "Normal";
    }

    tryReturn(toReturn) {
      if (toReturn === C) return C;
      if (this.flipNextDefect) {
        this.flipNextDefect = false;
        return C;
      }
      return D;
    }

    strategy(opponent) {
      const turn = this.history.length + 1;
      if (turn === 1) return C;

      // Update the response history.
      if (turn >= 3 && last(opponent.history) === C) {
        if (last(this.history, 2) === C) this.ccCounts++;
        else this.cdCounts++;
      }

      // Re-evaluate the mode every 25 turns, starting on turn 27.
      if (turn > 2 && turn % 25 === 2) {
        const comingFromDefect = this.mode === "Defect";
        this.mode = "Normal";
        const coops = this.cdCounts + this.ccCounts;
        if (coops < 3) this.mode = "Defect"; // defective opponent
        if (coops >= 8 && coops <= 17 && this.ccCounts / coops < 0.7) this.mode = "Defect"; // random opponent
        this.cdCounts = 0;
        this.ccCounts = 0;
        if (this.mode === "Defect") {
          this.mutualDefectStreak = 0;
          this.echoStreak = 0;
          this.flipNextDefect = false;
        }
        if (this.mode === "Normal" && comingFromDefect) return D;
      }

      if (this.mode === "Defect") return D;

      // Break a run of three mutual defections.
      if (last(this.history) === D && last(opponent.history) === D) this.mutualDefectStreak++;
      else this.mutualDefectStreak = 0;
      if (this.mutualDefectStreak >= 3) {
        this.mutualDefectStreak = 0;
        this.echoStreak = 0;
        return this.tryReturn(C);
      }

      // Break an alternating echo (the Fortran treats turn 0 as C, C).
      let myTwoBack = C;
      let oppTwoBack = C;
      if (turn >= 3) {
        myTwoBack = last(this.history, 2);
        oppTwoBack = last(opponent.history, 2);
      }
      if (
        last(this.history) !== last(opponent.history) &&
        last(this.history) === oppTwoBack &&
        last(opponent.history) === myTwoBack
      ) {
        this.echoStreak++;
      } else {
        this.echoStreak = 0;
      }
      if (this.echoStreak >= 3) {
        this.mutualDefectStreak = 0;
        this.echoStreak = 0;
        this.flipNextDefect = true;
      }

      return this.tryReturn(last(opponent.history));
    }
  }

  // 4. K49R, Rob Cave
  class SecondByCave extends Player {
    strategy(opponent) {
      const turn = this.history.length + 1;
      if (turn === 1) return C;
      const numberDefects = opponent.defections;
      const percDefects = numberDefects / turn;
      if (turn > 39 && percDefects > 0.39) return D;
      if (turn > 29 && percDefects > 0.65) return D;
      if (turn > 19 && percDefects > 0.79) return D;
      if (last(opponent.history) === D) {
        if (numberDefects > 17) return D;
        return this._random.randomChoice(0.5);
      }
      return C;
    }
  }

  // 5. K44R, William Adams
  class SecondByWmAdams extends Player {
    strategy(opponent) {
      if (this.history.length <= 1) return C;
      let numberDefects = opponent.defections;
      if (opponent.history[0] === D) numberDefects -= 1;
      if (numberDefects === 4 || numberDefects === 7 || numberDefects === 9) return D;
      if (numberDefects > 9 && last(opponent.history) === D) {
        return this._random.randomChoice(Math.pow(0.5, numberDefects - 9));
      }
      return C;
    }
  }

  // 6. K60R, Jim Graaskamp and Ken Katzen
  class SecondByGraaskampKatzen extends Player {
    constructor() {
      super();
      this.ownScore = 0;
      this.mode = "Normal";
    }

    strategy(opponent) {
      if (this.mode === "Defect") return D;
      const turn = this.history.length + 1;
      if (turn === 1) return C;
      this.ownScore += this.matchAttributes.game.score(last(this.history), last(opponent.history))[0];
      if (
        (turn === 11 && this.ownScore < 23) ||
        (turn === 21 && this.ownScore < 53) ||
        (turn === 31 && this.ownScore < 83) ||
        (turn === 41 && this.ownScore < 113) ||
        (turn === 51 && this.ownScore < 143) ||
        (turn === 101 && this.ownScore < 293)
      ) {
        this.mode = "Defect";
        return D;
      }
      return last(opponent.history); // Tit For Tat
    }
  }

  // 7. K41R, Herb Weiner
  class SecondByWeiner extends Player {
    constructor() {
      super();
      this.forgiveFlag = false;
      this.grudge = 0;
      this.defectPadding = 0;
      this.lastTwelve = new Array(12).fill(0);
      this.ltIndex = 0; // circles around lastTwelve
    }

    tryReturn(toReturn) {
      let defects = 0;
      for (const v of this.lastTwelve) defects += v;
      return defects >= 5 ? D : toReturn;
    }

    strategy(opponent) {
      if (!opponent.history.length) return C;

      // Update history, lag 1.
      if (opponent.history.length >= 2) {
        this.lastTwelve[this.ltIndex] = last(opponent.history, 2) === D ? 1 : 0;
        this.ltIndex = (this.ltIndex + 1) % 12;
      }

      if (this.forgiveFlag) {
        this.forgiveFlag = false;
        this.defectPadding = 0;
        if (this.grudge < this.history.length + 1 && last(opponent.history) === D) {
          this.grudge += 20;
          return this.tryReturn(C);
        }
        return this.tryReturn(last(opponent.history));
      }

      if (last(opponent.history) === D) {
        this.defectPadding += 1;
      } else {
        if (this.defectPadding % 2 === 1) this.forgiveFlag = true;
        this.defectPadding = 0;
      }
      return this.tryReturn(last(opponent.history));
    }
  }

  // 8. K75R, Paul D Harrington
  class SecondByHarrington extends Player {
    constructor() {
      super();
      this.mode = "Normal";
      this.recordedDefects = 0; // opponent defects after turn 1
      this.exitDefectMeter = 0; // leave Defect mode at 11
      this.wasDefective = false;
      this.prob = 0.25; // after turn 37, chance of a "generous" defection
      this.moveHistory = [
        [0, 0],
        [0, 0],
        [0, 0],
        [0, 0],
      ];
      this.moreCoop = 0; // scheduled cooperations
      this.lastGenerousNTurnsAgo = 3;
      this.burned = false;
      this.defectStreak = 0;
      this.parityStreak = [0, 0];
      this.parityBit = 0;
      this.parityLimit = 5;
      this.parityHits = 0;
    }

    tryReturn(toReturn, lowerFlags = true, incParity = false) {
      if (lowerFlags && toReturn === C) {
        this.moreCoop -= 1;
        this.lastGenerousNTurnsAgo += 1;
      }
      if (incParity && toReturn === D) this.parityStreak[this.parityBit] += 1;
      return toReturn;
    }

    // Pearson's chi-squared over the move-history table, skipping cells whose
    // expected count is at most 1.
    calculateChiSquared(turn) {
      const denom = turn - 2;
      const m = this.moveHistory;
      const rowSums = m.map((row) => row[0] + row[1]);
      const colSums = [m[0][0] + m[1][0] + m[2][0] + m[3][0], m[0][1] + m[1][1] + m[2][1] + m[3][1]];
      let chiSquared = 0.0;
      for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 2; j++) {
          const expect = (rowSums[i] * colSums[j]) / denom;
          if (expect > 1.0) {
            const diff = expect - m[i][j];
            chiSquared += (diff * diff) / expect;
          }
        }
      }
      return chiSquared;
    }

    detectRandom(turn) {
      const denom = turn - 2;
      if (this.moveHistory[0][0] / denom >= 0.8) return false;
      if (this.recordedDefects / denom < 0.25 || this.recordedDefects / denom > 0.75) return false;
      if (this.calculateChiSquared(turn) > 3) return false;
      return true;
    }

    detectStreak(lastMove) {
      if (lastMove === D) this.defectStreak += 1;
      else this.defectStreak = 0;
      return this.defectStreak >= 20;
    }

    detectParityStreak(lastMove) {
      this.parityBit = 1 - this.parityBit;
      if (lastMove === D) this.parityStreak[this.parityBit] += 1;
      else this.parityStreak[this.parityBit] = 0;
      return this.parityStreak[this.parityBit] >= this.parityLimit;
    }

    strategy(opponent) {
      const turn = this.history.length + 1;
      if (turn === 1) return C;
      const oppLast = last(opponent.history);

      if (this.mode === "Defect") {
        if (oppLast === D) this.exitDefectMeter += 1;
        else this.exitDefectMeter -= 3;
        if (this.exitDefectMeter >= 11) {
          this.mode = "Normal";
          this.wasDefective = true;
          this.moreCoop = 2;
          return this.tryReturn(C, false);
        }
        return this.tryReturn(D);
      }

      if (!this.wasDefective) {
        if (turn > 2) {
          if (oppLast === D) this.recordedDefects += 1;
          const col = oppLast === D ? 1 : 0;
          let row = last(opponent.history, 2) === D ? 1 : 0;
          if (last(this.history, 2) === D) row += 2;
          this.moveHistory[row][col] += 1;
        }
        if (turn % 15 === 0 && turn > 15 && this.detectRandom(turn)) {
          this.mode = "Defect";
          return this.tryReturn(D, false);
        }
      }

      if (this.lastGenerousNTurnsAgo === 2 && oppLast === D) this.burned = true;

      // Fair-weather: the opponent cooperated 36 times, then defected on 37.
      if (turn === 38 && oppLast === D && opponent.cooperations === 36) {
        this.mode = "Fair-weather";
        return this.tryReturn(C, false);
      }

      if (this.mode === "Fair-weather") {
        if (oppLast === D) this.mode = "Normal";
        else return this.tryReturn(C);
      }

      if (this.detectStreak(oppLast)) return this.tryReturn(D, true, true);
      if (this.detectParityStreak(oppLast)) {
        this.parityStreak[this.parityBit] = 0;
        this.parityHits += 1;
        if (this.parityHits >= 8) this.parityLimit = 3;
        return this.tryReturn(C, true, true);
      }

      if (this.moreCoop >= 1) return this.tryReturn(C, true, true);

      if (turn < 37) return this.tryReturn(oppLast, true, true);
      if (turn === 37) {
        this.moreCoop = 2;
        this.lastGenerousNTurnsAgo = 1;
        return this.tryReturn(D, false);
      }
      if (this.burned || this._random.random() > this.prob) return this.tryReturn(oppLast, true, true);

      // Defect, then cooperate twice, and grow `prob`.
      this.prob += 0.05;
      this.moreCoop = 2;
      this.lastGenerousNTurnsAgo = 1;
      return this.tryReturn(D, false);
    }
  }

  // 9. K84R, T Nicolaus Tideman and Paula Chieruzzi
  class SecondByTidemanAndChieruzzi extends Player {
    constructor() {
      super();
      this.currentScore = 0;
      this.opponentScore = 0;
      this.lastFreshStart = 0;
      this.freshStart = false;
      this.scoreToBeat = 0;
      this.scoreToBeatInc = 0;
    }

    strategy(opponent) {
      const currentRound = this.history.length + 1;
      if (currentRound === 1) return C;

      const scores = this.matchAttributes.game.score(last(this.history), last(opponent.history));
      this.currentScore += scores[0];
      this.opponentScore += scores[1];

      if (this.freshStart) {
        this.currentScore = 0;
        this.opponentScore = 0;
        this.scoreToBeat = 0;
        this.scoreToBeatInc = 0;
        this.lastFreshStart = currentRound;
        this.freshStart = false;
        return C; // second cooperation
      }

      let opponentCDd = false;
      const oppTwoTurnsAgo = opponent.history.length >= 2 ? last(opponent.history, 2) : C;
      if (oppTwoTurnsAgo === C && last(opponent.history) === D) {
        opponentCDd = true;
        this.scoreToBeat += this.scoreToBeatInc;
        this.scoreToBeatInc += 5;
      }

      if (this.currentScore - this.opponentScore >= this.scoreToBeat) return C;

      if (!opponentCDd && currentRound - this.lastFreshStart >= 10) {
        // Is the opponent's defection count 3 standard deviations from 50/50?
        const N = opponent.cooperations + opponent.defections;
        const stdDeviation = Math.sqrt(N) / 2;
        const lower = N / 2 - 3 * stdDeviation;
        const upper = N / 2 + 3 * stdDeviation;
        if (opponent.defections <= lower || opponent.defections >= upper) {
          this.freshStart = true;
          return C; // first cooperation
        }
      }
      return D;
    }
  }

  // 10. K32R, Charles Kluepfel
  class SecondByKluepfel extends Player {
    constructor() {
      super();
      this.cdCounts = 0;
      this.ddCounts = 0;
      this.dcCounts = 0;
      this.ccCounts = 0;
    }

    strategy(opponent) {
      // Update the response matrix.
      if (this.history.length >= 2) {
        if (last(this.history, 2) === D) {
          if (last(opponent.history) === C) this.cdCounts++;
          else this.ddCounts++;
        } else if (last(opponent.history) === C) {
          this.ccCounts++;
        } else {
          this.dcCounts++;
        }
      }

      // Check for randomness.
      if (this.history.length > 26) {
        const afterD = this.cdCounts + this.ddCounts;
        const afterC = this.dcCounts + this.ccCounts;
        if (
          this.cdCounts >= afterD / 2 - 0.75 * Math.sqrt(afterD) &&
          this.dcCounts >= afterC / 2 - 0.75 * Math.sqrt(afterC)
        ) {
          return D;
        }
      }

      // Otherwise respond to recent history.
      const h = opponent.history;
      const oneMoveAgo = h.length >= 1 ? last(h, 1) : C;
      const twoMovesAgo = h.length >= 2 ? last(h, 2) : C;
      const threeMovesAgo = h.length >= 3 ? last(h, 3) : C;
      if (oneMoveAgo === twoMovesAgo && twoMovesAgo === threeMovesAgo) return oneMoveAgo;

      const r = this._random.random();
      if (oneMoveAgo === twoMovesAgo) return r < 0.9 ? oneMoveAgo : flip(oneMoveAgo);
      if (oneMoveAgo === C) return r < 0.7 ? oneMoveAgo : flip(oneMoveAgo);
      return r < 0.6 ? oneMoveAgo : flip(oneMoveAgo);
    }
  }

  // 11. K35R, Abraham Getzler
  class SecondByGetzler extends Player {
    constructor() {
      super();
      this.flack = 0.0; // the relative untrustworthiness of the opponent
    }

    strategy(opponent) {
      if (!opponent.history.length) return C;
      this.flack += last(opponent.history) === D ? 1 : 0;
      this.flack *= 0.5; // defections have a half-life of one round
      return this._random.randomChoice(1.0 - this.flack);
    }
  }

  // 12. K68R, Francois Leyvraz. Indexed by the opponent's moves three, two and
  // one turns ago (C = 0, D = 1).
  const LEYVRAZ_PROB_COOP = [1.0, 0.5, 0.0, 0.25, 1.0, 1.0, 1.0, 0.25];

  class SecondByLeyvraz extends Player {
    strategy(opponent) {
      const h = opponent.history;
      const recent = [C, C, C]; // default to C
      for (let goBack = 1; goBack <= 3; goBack++) {
        if (h.length >= goBack) recent[3 - goBack] = last(h, goBack);
      }
      return this._random.randomChoice(LEYVRAZ_PROB_COOP[recent[0] * 4 + recent[1] * 2 + recent[2]]);
    }
  }

  // 13. K72R, Edward C White Jr
  class SecondByWhite extends Player {
    strategy(opponent) {
      const turn = this.history.length + 1;
      if (turn <= 10 || last(opponent.history) === C) return C;
      if (Math.floor(Math.log(turn)) * opponent.defections >= turn) return D;
      return C;
    }
  }

  // 14. K46R, Graham J Eatherley
  class SecondByEatherley extends Player {
    strategy(opponent) {
      if (!opponent.history.length) return C;
      if (last(opponent.history) === C) return C;
      const defectionProp = opponent.defections / opponent.history.length;
      return this._random.randomChoice(1 - defectionProp);
    }
  }

  // 15. K83R, Paul E Black. Indexed by opponent defections in the last five.
  const BLACK_PROB_COOP = [1.0, 1.0, 0.88, 0.68, 0.4, 0.04];

  class SecondByBlack extends Player {
    strategy(opponent) {
      const h = opponent.history;
      if (h.length < 5) return C;
      let numberDefects = 0;
      for (let k = 1; k <= 5; k++) if (last(h, k) === D) numberDefects++;
      return this._random.randomChoice(BLACK_PROB_COOP[numberDefects]);
    }
  }

  // 16. K47R, Richard Hufford
  class SecondByRichardHufford extends Player {
    constructor() {
      super();
      this.numAgreements = 2;
      this.lastFourAgreements = [1, 1, 1, 1];
      this.lastFourIndex = 0;
      this.streakNeeded = 21;
      this.currentStreak = 2;
      this.lastAberration = Infinity;
      this.coopAfterAbCount = 2;
      this.defAfterAbCount = 2;
    }

    strategy(opponent) {
      const turn = this.history.length + 1;
      if (turn === 1) return C;

      // Did the opponent agree with us (repeat our move from two turns ago)?
      this.lastFourIndex = (this.lastFourIndex + 1) % 4;
      const meTwoMovesAgo = turn > 2 ? last(this.history, 2) : C;
      if (meTwoMovesAgo === last(opponent.history)) {
        this.numAgreements += 1;
        this.lastFourAgreements[this.lastFourIndex] = 1;
      } else {
        this.lastFourAgreements[this.lastFourIndex] = 0;
      }

      if (turn < this.lastAberration) {
        if (last(opponent.history) === C) this.currentStreak += 1;
        else this.currentStreak = 0;
        if (this.currentStreak >= this.streakNeeded) {
          this.lastAberration = turn;
          if (this.currentStreak === this.streakNeeded) return D;
        }
      } else if (turn === this.lastAberration + 2) {
        this.lastAberration = Infinity;
        if (last(opponent.history) === C) this.coopAfterAbCount += 1;
        else this.defAfterAbCount += 1;
        this.streakNeeded = Math.floor((20.0 * this.defAfterAbCount) / this.coopAfterAbCount) + 1;
        this.currentStreak = 0;
        return C;
      }

      const proportionAgree = this.numAgreements / turn;
      let lastFourNum = 0;
      for (const v of this.lastFourAgreements) lastFourNum += v;
      if (proportionAgree > 0.9 && lastFourNum >= 4) return C;
      if (proportionAgree >= 0.625 && lastFourNum >= 2) return last(opponent.history);
      return D;
    }
  }

  // 17. K64R, Brian Yamachi
  class SecondByYamachi extends Player {
    constructor() {
      super();
      // Keyed by (opponent move, our next move, opponent's next move).
      this.countThemUsThem = new Array(8).fill(0);
      this.modHistory = []; // our moves before the 45-55% override
    }

    tryReturn(toReturn, oppDefections) {
      const turn = this.history.length + 1;
      this.modHistory.push(toReturn);
      if (turn > 40) {
        const portionDefect = (oppDefections + 0.5) / turn;
        if (portionDefect > 0.45 && portionDefect < 0.55) return D;
      }
      return toReturn;
    }

    strategy(opponent) {
      const turn = this.history.length + 1;
      if (turn === 1) return this.tryReturn(C, 0);

      const usLast = last(this.modHistory);
      let themTwoAgo = C;
      let usTwoAgo = C;
      let themThreeAgo = C;
      if (turn >= 3) {
        themTwoAgo = last(opponent.history, 2);
        usTwoAgo = last(this.modHistory, 2);
      }
      if (turn >= 4) themThreeAgo = last(opponent.history, 3);

      if (turn >= 3) this.countThemUsThem[themThreeAgo * 4 + usTwoAgo * 2 + themTwoAgo] += 1;

      const base = themTwoAgo * 4 + usLast * 2;
      if (this.countThemUsThem[base + C] >= this.countThemUsThem[base + D]) {
        return this.tryReturn(C, opponent.defections);
      }
      return this.tryReturn(D, opponent.defections);
    }
  }

  // 18. K51R, John William Colbert: a finite-state machine.
  // Rows: [next state, action] for opponent C, then opponent D.
  const COLBERT_FSM = [
    [[1, C], [1, C]], // 0: first 8 turns are scripted
    [[2, C], [2, C]],
    [[3, C], [3, C]],
    [[4, C], [4, C]],
    [[5, D], [5, D]], // defect on turn 6
    [[6, C], [6, C]],
    [[7, C], [7, C]],
    [[7, C], [8, D]], // 7: cooperate after C; D starts D, D, C, C
    [[9, D], [9, D]],
    [[10, C], [10, C]],
    [[7, C], [7, C]],
  ];

  class SecondByColbert extends Player {
    constructor() {
      super();
      this.state = 0;
    }

    strategy(opponent) {
      if (!this.history.length) return C;
      const [nextState, action] = COLBERT_FSM[this.state][last(opponent.history)];
      this.state = nextState;
      return action;
    }
  }

  // 19. K78R, Fred Mauk. Not in the Python library. The Fortran K78R simply
  // calls GRASR, Graaskamp's program from the first tournament; this is a
  // translation of grasr.f (TourExec). The Fortran's random number RANDO is
  // drawn only on the moves that use it.
  class SecondByMauk extends Player {
    constructor() {
      super();
      this.nmov = [0, 0, 0, 0]; // NMOV(1..4): rounds 52-55 coded own C/D = 2/4, + opponent C/D = 0/1
      this.mmove = 0;
      this.igame = 0; // plan from move 58: 1 random defections, 2 TFT, 3 defect, 4 cooperate
      this.n = 0; // moves until the next random defection
    }

    opponentScore(opponent) {
      const game = this.matchAttributes.game;
      let total = 0;
      for (let t = 0; t < this.history.length; t++) total += game.score(this.history[t], opponent.history[t])[1];
      return total;
    }

    resetCountdown() {
      this.n = Math.trunc(this._random.random() * 10.0 + 5.0);
    }

    strategy(opponent) {
      const moven = this.history.length + 1;
      if (moven === 1) return C;
      const jpick = last(opponent.history);
      if (moven < 51) return jpick; // Tit For Tat for 50 moves
      if (moven === 51) return D;
      if (moven < 57) {
        // Five more moves of Tit For Tat, recording rounds 52-55.
        if (moven > 52) this.nmov[moven - 53] = this.mmove + jpick;
        this.mmove = jpick === C ? 2 : 4;
        return jpick;
      }
      if (moven === 57) {
        // A low opponent score after 56 moves suggests RANDOM.
        if (this.opponentScore(opponent) <= 135) {
          this.igame = 3;
          return D;
        }
        const [n1, n2, n3, n4] = this.nmov;
        // Fortran: GO TO (12, 12, 30, 31, 32), NMOV(2).
        const tftOrTwin = (n2 === 4 && n1 === 3 && n3 === 3) || (n2 === 5 && n1 === 5 && n3 === 5);
        const analogy = n2 === 3 && n1 === 2 && n3 === 4 && n4 === 2;
        if (tftOrTwin) {
          this.igame = 2;
          return C;
        }
        if (analogy) {
          this.igame = 4;
          return C;
        }
        this.igame = 1;
        this.resetCountdown();
        return C;
      }
      switch (this.igame) {
        case 1:
          if (this.n <= 0) {
            this.resetCountdown();
            return D;
          }
          this.n -= 1;
          return jpick;
        case 2:
          return jpick;
        case 3:
          return D;
        default:
          // Cooperate until move 118, then Tit For Tat.
          if (moven >= 118) this.igame = 2;
          return C;
      }
    }
  }

  // 20. K66R, Ray Mikkelson
  class SecondByMikkelson extends Player {
    constructor() {
      super();
      this.credit = 7;
    }

    strategy(opponent) {
      const turn = this.history.length + 1;
      if (turn === 1) return C;
      if (last(opponent.history) === C) {
        this.credit += 1;
        if (this.credit > 8) this.credit = 8;
      } else {
        this.credit -= 2;
        if (this.credit < -7) this.credit = -7;
      }
      if (turn === 2) return C;
      if (this.credit > 0) return C;
      if (turn <= 10) {
        this.credit = 4;
        return D;
      }
      if (opponent.defections / turn >= 0.15) return D;
      return C;
    }
  }

  // ---------------------------------------------------------------------------
  // Axelrod's second tournament, further entries (reported rank order)
  // ---------------------------------------------------------------------------

  // 21. K58R, Glen Rowsam
  class SecondByRowsam extends Player {
    constructor() {
      super();
      this.mode = "Normal";
      this.distrustPoints = 0;
      this.currentScore = 0;
      this.opponentScore = 0;
    }

    strategy(opponent) {
      const turn = this.history.length + 1;
      if (turn > 1) {
        const scores = this.matchAttributes.game.score(last(this.history), last(opponent.history));
        this.currentScore += scores[0];
        this.opponentScore += scores[1];
      }

      if (this.mode === "Defect") return D;
      if (this.mode === "Coop Def Cycle 1") {
        this.mode = "Coop Def Cycle 2";
        return C;
      }
      if (this.mode === "Coop Def Cycle 2") {
        this.mode = "Normal";
        return D;
      }

      // Distrust wears off a little every 18 turns.
      if (turn % 18 === 0 && this.distrustPoints >= 3) this.distrustPoints -= 1;

      // Only check the score every sixth turn.
      if (turn % 6 !== 0) return C;

      const pointsPerTurn = this.currentScore / turn; // off by one, as in the original
      if (pointsPerTurn < 1.0) this.distrustPoints += 5;
      else if (pointsPerTurn < 1.5) this.distrustPoints += 3;
      else if (pointsPerTurn < 2.0) this.distrustPoints += 2;
      else if (pointsPerTurn < 2.5) this.distrustPoints += 1;
      else return C;

      // Defect now, then cooperate and defect, or defect for good.
      this.mode = this.distrustPoints >= 7 ? "Defect" : "Coop Def Cycle 1";
      return D;
    }
  }

  // 22. K88R, Scott Appold
  class SecondByAppold extends Player {
    constructor() {
      super();
      // P(opponent C after our X two turns ago) = oppCAfterX[X] / totalNumOfX[X].
      this.oppCAfterX = [0, 1];
      this.totalNumOfX = [0, 1];
      this.firstOppDef = false;
    }

    strategy(opponent) {
      const turn = this.history.length + 1;
      const usTwoTurnsAgo = turn <= 2 ? C : last(this.history, 2);
      if (turn > 1) {
        this.totalNumOfX[usTwoTurnsAgo] += 1;
        if (last(opponent.history) === C) this.oppCAfterX[usTwoTurnsAgo] += 1;
      }
      if (turn <= 4) return C;
      if (last(opponent.history) === D && !this.firstOppDef) {
        this.firstOppDef = true;
        return C;
      }
      return this._random.randomChoice(this.oppCAfterX[usTwoTurnsAgo] / this.totalNumOfX[usTwoTurnsAgo]);
    }
  }

  // 23. K31R, Gail Grisell: the library's (soft) GoByMajority.
  class GoByMajority extends Player {
    strategy(opponent) {
      return opponent.defections > opponent.cooperations ? D : C;
    }
  }

  // 27. K67R, Craig Feathers. Variable names follow the library, which follows
  // the Fortran (FD, S, AD, NO, AK, NK).
  class SecondByTranquilizer extends Player {
    constructor() {
      super();
      this.numTurnsAfterGoodDefection = 0;
      this.opponentConsecutiveDefections = 0;
      this.oneTurnAfterGoodDefectionRatio = 5;
      this.twoTurnsAfterGoodDefectionRatio = 0;
      this.oneTurnAfterGoodDefectionRatioCount = 1;
      this.twoTurnsAfterGoodDefectionRatioCount = 1;
      // Running totals. The library scores this player with the standard
      // payoffs whatever game the match uses.
      this.ownScore = 0;
      this.opponentScore = 0;
    }

    updateState(opponent) {
      const opp = last(opponent.history);
      const own = last(this.history);
      if (opp === D) this.opponentConsecutiveDefections += 1;
      else this.opponentConsecutiveDefections = 0;

      if (this.numTurnsAfterGoodDefection === 2) {
        this.numTurnsAfterGoodDefection = 0;
        this.twoTurnsAfterGoodDefectionRatio =
          (this.twoTurnsAfterGoodDefectionRatio * this.twoTurnsAfterGoodDefectionRatioCount + (3 - 3 * opp) + 2 * own - opp * own) /
          (this.twoTurnsAfterGoodDefectionRatioCount + 1);
        this.twoTurnsAfterGoodDefectionRatioCount += 1;
      } else if (this.numTurnsAfterGoodDefection === 1) {
        this.numTurnsAfterGoodDefection = 2;
        this.oneTurnAfterGoodDefectionRatio =
          (this.oneTurnAfterGoodDefectionRatio * this.oneTurnAfterGoodDefectionRatioCount + (3 - 3 * opp) + 2 * own - opp * own) /
          (this.oneTurnAfterGoodDefectionRatioCount + 1);
        this.oneTurnAfterGoodDefectionRatioCount += 1;
      }
    }

    strategy(opponent) {
      if (!this.history.length) return C;
      const scores = DEFAULT_GAME.score(last(this.history), last(opponent.history));
      this.ownScore += scores[0];
      this.opponentScore += scores[1];

      this.updateState(opponent);
      if (this.numTurnsAfterGoodDefection === 1 || this.numTurnsAfterGoodDefection === 2) return C;

      const n = this.history.length;
      const opp = last(opponent.history);
      if (this.ownScore / (n + 1) >= 2.25) {
        const probability =
          0.95 - (this.oneTurnAfterGoodDefectionRatio + this.twoTurnsAfterGoodDefectionRatio - 5) / 15 + 1 / (n + 1) ** 2 - opp / 4;
        if (this._random.random() <= probability) return C;
        this.numTurnsAfterGoodDefection = 1;
        return D;
      }
      if (this.ownScore / (n + 1) >= 1.75) {
        const probability =
          0.25 + (opponent.cooperations + 1) / (n + 1) - this.opponentConsecutiveDefections * 0.25 + (this.ownScore - this.opponentScore) / 100 + 4 / (n + 1);
        if (this._random.random() <= probability) return C;
        return D;
      }
      return opp;
    }
  }

  // 28. K86R, Bernard Grofman
  class SecondByGrofman extends Player {
    strategy(opponent) {
      const n = this.history.length;
      if (n < 2) return C;
      if (n <= 6) return last(opponent.history);
      // The Fortran looks at the first 7 of the last 8 rounds, skipping the latest.
      let defections = 0;
      for (const move of opponent.history.slice(-8, -1)) if (move === D) defections++;
      if (last(this.history) === C && defections <= 2) return C;
      if (last(this.history) === D && defections <= 1) return C;
      return D;
    }
  }

  // 40. K59R, Leslie Downing
  class RevisedDowning extends Player {
    constructor() {
      super();
      this.good = 1.0; // P(opponent C | our C)
      this.bad = 0.0; // P(opponent C | our D)
      this.nice1 = 0;
      this.nice2 = 0;
      this.totalC = 0;
      this.totalD = 0;
    }

    strategy(opponent) {
      const roundNumber = this.history.length + 1;
      if (roundNumber === 1) return C;
      if (roundNumber > 2) {
        if (last(this.history, 2) === D) {
          if (last(opponent.history) === C) this.nice2 += 1;
          this.totalD += 1;
          this.bad = this.nice2 / this.totalD;
        } else {
          if (last(opponent.history) === C) this.nice1 += 1;
          this.totalC += 1;
          this.good = this.nice1 / this.totalC;
        }
      }
      const c = 6.0 * this.good - 8.0 * this.bad - 2;
      const alt = 4.0 * this.good - 5.0 * this.bad - 1;
      if (c >= 0 && c >= alt) return C;
      if ((c >= 0 && c < alt) || alt >= 0) return flip(last(this.history));
      return D;
    }
  }

  // 46. K76R, David Gladstein (Axelrod's TESTER)
  class SecondByGladstein extends Player {
    constructor() {
      super();
      this.patsy = true; // assume the opponent can be exploited
    }

    strategy(opponent) {
      if (!this.history.length) return D;
      if (this.patsy) {
        if (last(opponent.history) === D) {
          this.patsy = false;
          return C; // apologise, then Tit For Tat
        }
        return this.cooperations / this.history.length > 0.5 ? D : C;
      }
      return last(opponent.history);
    }
  }

  // ---------------------------------------------------------------------------
  // Gradual
  // ---------------------------------------------------------------------------

  // The library's Gradual (CRISTAL-SMAC 2018): the punishment length is the
  // opponent's total defections so far.
  class Gradual extends Player {
    constructor() {
      super();
      this.calmCount = 0;
      this.punishCount = 0;
    }

    strategy(opponent) {
      if (!this.history.length) return C;
      if (this.punishCount > 0) {
        this.punishCount -= 1;
        return D;
      }
      if (this.calmCount > 0) {
        this.calmCount -= 1;
        return C;
      }
      if (last(opponent.history) === D) {
        this.punishCount = opponent.defections - 1;
        this.calmCount = 2;
        return D;
      }
      return C;
    }
  }

  // Beaufils et al. 1997 as interpreted by the library's OriginalGradual.
  class OriginalGradual extends Player {
    constructor() {
      super();
      this.calming = false;
      this.punishing = false;
      this.punishmentCount = 0;
      this.punishmentLimit = 0;
    }

    strategy(opponent) {
      if (this.calming) {
        this.calming = false;
        return C;
      }
      if (this.punishing) {
        if (this.punishmentCount < this.punishmentLimit) {
          this.punishmentCount += 1;
          return D;
        }
        this.calming = true;
        this.punishing = false;
        this.punishmentCount = 0;
        return C;
      }
      if (opponent.history.length && last(opponent.history) === D) {
        this.punishing = true;
        this.punishmentCount += 1;
        this.punishmentLimit += 1;
        return D;
      }
      return C;
    }
  }

  // ---------------------------------------------------------------------------
  // Stewart & Plotkin (2012)
  // ---------------------------------------------------------------------------

  class Cooperator extends Player {
    strategy() {
      return C;
    }
  }

  class Defector extends Player {
    strategy() {
      return D;
    }
  }

  class ZDExtort2 extends LRPlayer {
    constructor() {
      super(1 / 9, 0.5);
    }

    baseline(R, P) {
      return P;
    }
  }

  class ZDGTFT2 extends LRPlayer {
    constructor() {
      super(0.25, 0.5);
    }

    baseline(R) {
      return R;
    }
  }

  class GTFT extends MemoryOnePlayer {
    constructor() {
      super(null);
      // The library fixes p while building the player, from the standard
      // payoffs, and keeps it when a match passes a different game.
      const [R, P, S, T] = DEFAULT_GAME.RPST();
      const p = Math.min(1 - (T - R) / (R - S), (R - P) / (T - P));
      this.fourVector = checkedFourVector([1, p, 1, p]);
    }
  }

  class FirstByJoss extends MemoryOnePlayer {
    constructor(p = 0.9) {
      super([p, 0, p, 0]);
    }
  }

  class HardGoByMajority extends Player {
    strategy(opponent) {
      return opponent.defections >= opponent.cooperations ? D : C;
    }
  }

  class HardTitForTat extends Player {
    strategy(opponent) {
      const h = opponent.history;
      if (!h.length) return C;
      for (let k = 1; k <= 3 && k <= h.length; k++) if (last(h, k) === D) return D;
      return C;
    }
  }

  class HardTitFor2Tats extends Player {
    strategy(opponent) {
      const h = opponent.history;
      if (!h.length) return C;
      const recent = h.slice(-3);
      for (let k = 1; k < recent.length; k++) if (recent[k - 1] === D && recent[k] === D) return D;
      return C;
    }
  }

  class Grudger extends Player {
    strategy(opponent) {
      return opponent.defections ? D : C;
    }
  }

  class TitFor2Tats extends Player {
    strategy(opponent) {
      const h = opponent.history;
      return h.length >= 2 && last(h, 1) === D && last(h, 2) === D ? D : C;
    }
  }

  class WinStayLoseShift extends Player {
    strategy(opponent) {
      if (!this.history.length) return C;
      return last(this.history) === last(opponent.history) ? C : D;
    }
  }

  class RandomPlayer extends Player {
    constructor(p = 0.5) {
      super();
      this.p = p;
    }

    strategy() {
      return this._random.randomChoice(this.p);
    }
  }

  // Joss for 20 rounds, then a cycle check: defect forever if the opponent's
  // first 20 moves repeat with a period of at most 10, else Tit For Tat. The
  // library's inner Joss shares this player's seed, so one RNG serves both.
  const JOSS_FOUR_VECTOR = [0.9, 0, 0.9, 0];

  class Calculator extends Player {
    constructor() {
      super();
      this.cycle = null;
    }

    strategy(opponent) {
      const turn = this.history.length;
      if (turn === 20) this.cycle = detectCycle(opponent.history);
      if (turn >= 20) {
        if (this.cycle) return D;
        return opponent.history.length && last(opponent.history) === D ? D : C;
      }
      if (!opponent.history.length) return C;
      const p = JOSS_FOUR_VECTOR[last(this.history) * 2 + last(opponent.history)];
      return this._random.randomChoice(p);
    }
  }

  class Prober extends Player {
    strategy(opponent) {
      const turn = this.history.length;
      if (turn === 0) return D;
      if (turn <= 2) return C;
      const h = opponent.history;
      if (h[1] === C && h[2] === C) return D;
      return last(h) === D ? D : C;
    }
  }

  class Prober2 extends Player {
    strategy(opponent) {
      const turn = this.history.length;
      if (turn === 0) return D;
      if (turn <= 2) return C;
      const h = opponent.history;
      if (h[1] === D && h[2] === C) return C;
      return last(h) === D ? D : C;
    }
  }

  class Prober3 extends Player {
    strategy(opponent) {
      const turn = this.history.length;
      if (turn === 0) return D;
      if (turn === 1) return C;
      const h = opponent.history;
      if (h[1] === C) return D;
      return last(h) === D ? D : C;
    }
  }

  class HardProber extends Player {
    strategy(opponent) {
      const turn = this.history.length;
      if (turn <= 1) return D;
      if (turn <= 3) return C;
      const h = opponent.history;
      if (h[1] === C && h[2] === C) return D;
      return last(h) === D ? D : C;
    }
  }

  class NaiveProber extends Player {
    constructor(p = 0.1) {
      super();
      this.p = p;
    }

    strategy(opponent) {
      if (!this.history.length) return C;
      if (last(opponent.history) === D) return D;
      if (this.p === 0) return C;
      if (this.p === 1) return D;
      return this._random.randomChoice(1 - this.p);
    }
  }

  // ---------------------------------------------------------------------------
  // Reinforcement learning: the Q-learning and PPO agents trained in Python (rl/)
  // ---------------------------------------------------------------------------

  // The frozen policies come from js/agent_policy.js and js/ppo_policy.js, which
  // `python -m rl.train` and `python -m rl.ppo` write. An agent whose file is
  // missing is simply left out of the catalogue.
  function loadPolicy(variable, file) {
    if (root[variable]) return root[variable];
    if (typeof require !== "function") return null;
    try {
      require(file);
    } catch (err) {
      return null;
    }
    return root[variable] || null;
  }

  const POLICY = loadPolicy("AXL_AGENT_POLICY", "./agent_policy.js");
  const PPO_POLICY = loadPolicy("AXL_PPO_POLICY", "./ppo_policy.js");

  // Mirrors Features in rl/agent.py: a running summary of the match whose
  // key() is the state, "phase|trust|reciprocity|older newer", e.g.
  // "11-40|high|R|CC CD".
  class AgentFeatures {
    constructor(spec) {
      this.spec = spec;
      this.played = 0;
      this.oppCoops = 0;
      this.afterC = 0;
      this.cAfterC = 0;
      this.afterD = 0;
      this.cAfterD = 0;
      this.rounds = [];
    }

    observe(own, opp) {
      if (this.played) {
        if (this.rounds[this.rounds.length - 1][0] === "C") {
          this.afterC++;
          if (opp === C) this.cAfterC++;
        } else {
          this.afterD++;
          if (opp === C) this.cAfterD++;
        }
      }
      this.played++;
      if (opp === C) this.oppCoops++;
      this.rounds = [...this.rounds, (own === C ? "C" : "D") + (opp === C ? "C" : "D")].slice(-2);
    }

    key() {
      const spec = this.spec;
      let phase = spec.phaseLabels[spec.phaseLabels.length - 1];
      for (let i = 0; i < spec.phases.length; i++) {
        if (this.played + 1 <= spec.phases[i]) {
          phase = spec.phaseLabels[i];
          break;
        }
      }
      const rate = this.played ? this.oppCoops / this.played : 1.0;
      let trust = spec.trustLabels[spec.trustLabels.length - 1];
      for (let i = 0; i < spec.trust.length; i++) {
        if (rate >= spec.trust[i]) {
          trust = spec.trustLabels[i];
          break;
        }
      }
      const afterOwnC = (this.cAfterC + 1) / (this.afterC + 1);
      const afterOwnD = this.cAfterD / (this.afterD + 1);
      const reciprocity = spec.reciprocityLabels[afterOwnC - afterOwnD >= spec.reciprocity ? 0 : 1];
      const rounds = [...Array(2 - this.rounds.length).fill("--"), ...this.rounds];
      return `${phase}|${trust}|${reciprocity}|${rounds[0]} ${rounds[1]}`;
    }
  }

  // Plays the greedy action of the frozen Q-table; unseen states fall back to
  // Tit For Tat, as in rl/agent.py.
  class QTableAgent extends Player {
    constructor() {
      super();
      this.features = new AgentFeatures(POLICY.state);
    }

    strategy(opponent) {
      if (this.history.length) this.features.observe(last(this.history), last(opponent.history));
      const q = POLICY.q[this.features.key()];
      if (!q) return opponent.history.length ? last(opponent.history) : C;
      return q[0] >= q[1] ? C : D;
    }
  }

  // Cooperates with its learned probability P(C | state), drawn from its own
  // seeded generator as PPOPlayer in rl/agent.py does, so a seed gives the same
  // moves in both. Unseen states fall back to Tit For Tat.
  class PPOAgent extends Player {
    constructor() {
      super();
      this.features = new AgentFeatures(PPO_POLICY.state);
    }

    strategy(opponent) {
      if (this.history.length) this.features.observe(last(this.history), last(opponent.history));
      const p = PPO_POLICY.p[this.features.key()];
      if (p === undefined) return opponent.history.length ? last(opponent.history) : C;
      return this._random.randomChoice(p);
    }
  }

  // ---------------------------------------------------------------------------
  // Catalogue
  // ---------------------------------------------------------------------------

  const GROUPS = [
    {
      id: "axelrod2",
      title: "Axelrod's second tournament",
      short: "Axelrod 1980",
      note: "The 20 highest-ranked of the 63 entries, in reported rank order (Axelrod 1980b).",
    },
    {
      id: "axelrod2more",
      title: "More second-tournament entries",
      short: "Axelrod 1980",
      note: "The other 10 of the 63 entries that the library implements, ranked 21st to 62nd. The new ones are off by default.",
    },
    {
      id: "gradual",
      title: "Gradual",
      short: "Gradual",
      note: "Beaufils, Delahaye & Mathieu (1997). Original Gradual is an optional variant.",
    },
    {
      id: "sp2012",
      title: "Stewart & Plotkin 2012",
      short: "S&P 2012",
      note: "The classical and zero-determinant strategies of Stewart & Plotkin's PNAS tournament.",
    },
  ];

  // axelrod2 entries carry { rank, code, author }; sp2012 entries carry the
  // S&P label and, where the library docs report them, S&P's average-score
  // and wins ranks.
  const CATALOGUE = [
    {
      id: "tft",
      name: "Tit For Tat",
      cls: TitForTat,
      libClass: "TitForTat",
      group: "axelrod2",
      alsoIn: ["sp2012"],
      a80: { rank: 1, code: "K92R", author: "Anatol Rapoport" },
      sp: { label: "TFT" },
      stochastic: false,
      memory: 1,
      description:
        "Cooperates on the first move, then copies the opponent's previous move. Rapoport's entry won both of Axelrod's tournaments.",
    },
    {
      id: "champion",
      name: "Champion",
      cls: SecondByChampion,
      libClass: "SecondByChampion",
      group: "axelrod2",
      a80: { rank: 2, code: "K61R", author: "Danny C Champion" },
      stochastic: true,
      memory: Infinity,
      description:
        "Cooperates for 10 moves, then plays Tit For Tat for 15. From move 26 it cooperates unless the opponent just defected, has defected at least 40% of the time, and a random draw falls below that defection rate.",
    },
    {
      id: "borufsen",
      name: "Borufsen",
      cls: SecondByBorufsen,
      libClass: "SecondByBorufsen",
      group: "axelrod2",
      a80: { rank: 3, code: "K42R", author: "Otto Borufsen" },
      stochastic: false,
      memory: Infinity,
      description:
        "Tit For Tat with two patches: it answers three mutual defections in a row with one cooperation, and when moves echo back and forth it turns its next defection into a cooperation. Every 25 moves from move 27 it re-checks the opponent and switches to always-defect if they cooperated fewer than 3 times, or 8 to 17 times with under 70% of those answering its own cooperation.",
    },
    {
      id: "cave",
      name: "Cave",
      cls: SecondByCave,
      libClass: "SecondByCave",
      group: "axelrod2",
      a80: { rank: 4, code: "K49R", author: "Rob Cave" },
      stochastic: true,
      memory: Infinity,
      description:
        "Cooperates after a cooperation. After a defection it defects if the opponent has defected more than 17 times, otherwise flips a coin. It defects outright against opponents whose defection rate passes 79% (after move 19), 65% (after 29) or 39% (after 39).",
    },
    {
      id: "wmadams",
      name: "WmAdams",
      cls: SecondByWmAdams,
      libClass: "SecondByWmAdams",
      group: "axelrod2",
      a80: { rank: 5, code: "K44R", author: "William Adams" },
      stochastic: true,
      memory: Infinity,
      description:
        "Counts the opponent's defections, ignoring their first move. It defects when the count reaches 4, 7 or 9. Past 9, it answers each defection by cooperating with probability 0.5^(count − 9), so retaliation becomes ever more likely. Otherwise it cooperates.",
    },
    {
      id: "graaskampkatzen",
      name: "Graaskamp & Katzen",
      cls: SecondByGraaskampKatzen,
      libClass: "SecondByGraaskampKatzen",
      group: "axelrod2",
      a80: { rank: 6, code: "K60R", author: "Jim Graaskamp and Ken Katzen" },
      stochastic: false,
      memory: Infinity,
      description:
        "Tit For Tat while keeping score. If its score misses a checkpoint (23 by move 11, 53 by 21, 83 by 31, 113 by 41, 143 by 51 or 293 by 101) it defects for the rest of the game.",
    },
    {
      id: "weiner",
      name: "Weiner",
      cls: SecondByWeiner,
      libClass: "SecondByWeiner",
      group: "axelrod2",
      a80: { rank: 7, code: "K41R", author: "Herb Weiner" },
      stochastic: false,
      memory: Infinity,
      description:
        "Tit For Tat with forgiveness. When an odd-length run of opponent defections ends, it may forgive the next defection, at most once every 20 moves. It defects whenever 5 or more of the opponent's 12 moves before last were defections.",
    },
    {
      id: "harrington",
      name: "Harrington",
      cls: SecondByHarrington,
      libClass: "SecondByHarrington",
      group: "axelrod2",
      a80: { rank: 8, code: "K75R", author: "Paul D Harrington" },
      stochastic: true,
      memory: Infinity,
      description:
        "Mostly Tit For Tat. It defects on move 37 and afterwards at random (25% at first, 5% more each time), following each probe with two cooperations, and stops probing once an opponent punishes one. Every 15 moves from move 30 it runs a chi-squared test for a random opponent and defects until that opponent has defected long enough. It also breaks long runs of defection.",
    },
    {
      id: "tidemanchieruzzi",
      name: "Tideman & Chieruzzi",
      cls: SecondByTidemanAndChieruzzi,
      libClass: "SecondByTidemanAndChieruzzi",
      group: "axelrod2",
      a80: { rank: 9, code: "K84R", author: "T Nicolaus Tideman and Paula Chieruzzi" },
      stochastic: false,
      memory: Infinity,
      description:
        "Cooperates while its score lead over the opponent is at least a threshold that grows every time the opponent switches from C to D. Otherwise it defects, but at most every 10 moves it offers a fresh start (two cooperations and a reset of scores) when the opponent's defections sit more than 3 standard deviations from a 50/50 split.",
    },
    {
      id: "kluepfel",
      name: "Kluepfel",
      cls: SecondByKluepfel,
      libClass: "SecondByKluepfel",
      group: "axelrod2",
      a80: { rank: 10, code: "K32R", author: "Charles Kluepfel" },
      stochastic: true,
      memory: Infinity,
      description:
        "After move 26 it tests whether the opponent's replies to its moves look random, and if so always defects. Otherwise it reacts to the opponent's last three moves: it copies a run of three, copies a repeated pair with 90% probability, and otherwise cooperates after C with 70% and defects after D with 60% probability.",
    },
    {
      id: "getzler",
      name: "Getzler",
      cls: SecondByGetzler,
      libClass: "SecondByGetzler",
      group: "axelrod2",
      a80: { rank: 11, code: "K35R", author: "Abraham Getzler" },
      stochastic: true,
      memory: Infinity,
      description:
        "Keeps a flack score: each opponent defection adds 1 and the score halves every move, so a defection n moves ago weighs 0.5^n. It defects with probability equal to the flack.",
    },
    {
      id: "leyvraz",
      name: "Leyvraz",
      cls: SecondByLeyvraz,
      libClass: "SecondByLeyvraz",
      group: "axelrod2",
      a80: { rank: 12, code: "K68R", author: "Fransois Leyvraz" },
      stochastic: true,
      memory: 3,
      description:
        "Reads the opponent's last three moves: two defections in a row, defect with 75% probability; a defection three moves ago, cooperate; two moves ago, defect; last move, defect with 50% probability; no defections, cooperate.",
    },
    {
      id: "white",
      name: "White",
      cls: SecondByWhite,
      libClass: "SecondByWhite",
      group: "axelrod2",
      a80: { rank: 13, code: "K72R", author: "Edward C White Jr" },
      stochastic: false,
      memory: Infinity,
      description:
        "Cooperates for 10 moves and whenever the opponent just cooperated. After an opponent defection on turn t it defects if floor(ln t) × (opponent defections) ≥ t.",
    },
    {
      id: "eatherley",
      name: "Eatherley",
      cls: SecondByEatherley,
      libClass: "SecondByEatherley",
      group: "axelrod2",
      a80: { rank: 14, code: "K46R", author: "Graham J Eatherley" },
      stochastic: true,
      memory: Infinity,
      description:
        "Cooperates after a cooperation. After a defection it defects with probability equal to the opponent's overall defection rate.",
    },
    {
      id: "black",
      name: "Black",
      cls: SecondByBlack,
      libClass: "SecondByBlack",
      group: "axelrod2",
      a80: { rank: 15, code: "K83R", author: "Paul E Black" },
      stochastic: true,
      memory: 5,
      description:
        "Cooperates for 5 moves, then cooperates with a probability set by the opponent's defections among the last five: 0 or 1 gives 100%, 2 gives 88%, 3 gives 68%, 4 gives 40% and 5 gives 4%.",
    },
    {
      id: "richardhufford",
      name: "Richard Hufford",
      cls: SecondByRichardHufford,
      libClass: "SecondByRichardHufford",
      group: "axelrod2",
      a80: { rank: 16, code: "K47R", author: "Richard Hufford" },
      stochastic: false,
      memory: Infinity,
      description:
        "Tracks how often the opponent agrees, meaning they repeat its move from two turns earlier. Very agreeable opponents get cooperation, fairly agreeable ones Tit For Tat, the rest defection. After a long run of opponent cooperation (21 moves at first) it slips in one defection, then sets the next run length from how opponents have reacted to these.",
    },
    {
      id: "yamachi",
      name: "Yamachi",
      cls: SecondByYamachi,
      libClass: "SecondByYamachi",
      group: "axelrod2",
      a80: { rank: 17, code: "K64R", author: "Brian Yamachi" },
      stochastic: false,
      memory: Infinity,
      description:
        "Tabulates how the opponent replied in each context of (their earlier move, its move) and cooperates if cooperation was at least as common a reply to the current context. After move 40 it defects against opponents whose defection rate sits between 45% and 55%.",
    },
    {
      id: "colbert",
      name: "Colbert",
      cls: SecondByColbert,
      libClass: "SecondByColbert",
      group: "axelrod2",
      a80: { rank: 18, code: "K51R", author: "John William Colbert" },
      stochastic: false,
      memory: 4,
      description:
        "A finite-state machine. It cooperates for the first 8 moves except for a defection on move 6. After that it cooperates after a cooperation and answers a defection with D, D, C, C, ignoring the opponent during that sequence.",
    },
    {
      id: "mauk",
      name: "Mauk",
      cls: SecondByMauk,
      libClass: null,
      source: "Fortran K78R → GRASR (TourExec)",
      group: "axelrod2",
      a80: { rank: 19, code: "K78R", author: "Fred Mauk" },
      stochastic: true,
      memory: Infinity,
      description:
        "Mauk resubmitted Graaskamp's first-tournament program. Tit For Tat for 50 moves, a defection on move 51, then 5 more moves of Tit For Tat. On move 57 it defects for good if the opponent has scored 135 or less, which suggests RANDOM. If the replies to move 51 look like Tit For Tat or its own twin it plays Tit For Tat; against one more pattern (the program ANALOGY) it cooperates until move 118. Otherwise it plays Tit For Tat with a random defection every 6 to 15 moves.",
    },
    {
      id: "mikkelson",
      name: "Mikkelson",
      cls: SecondByMikkelson,
      libClass: "SecondByMikkelson",
      group: "axelrod2",
      a80: { rank: 20, code: "K66R", author: "Ray Mikkelson" },
      stochastic: false,
      memory: Infinity,
      description:
        "Keeps a credit balance that starts at 7, rises 1 for each opponent cooperation and falls 2 for each defection, capped between −7 and 8. It cooperates while the credit is positive. Out of credit, it defects during the first 10 moves (resetting credit to 4) and later only if the opponent has defected at least 15% of the time.",
    },
    {
      id: "rowsam",
      name: "Rowsam",
      cls: SecondByRowsam,
      libClass: "SecondByRowsam",
      group: "axelrod2more",
      defaultOff: true,
      a80: { rank: 21, code: "K58R", author: "Glen Rowsam" },
      stochastic: false,
      memory: Infinity,
      description:
        "Cooperates, but every sixth move checks its own average score. Below 2.5 points a move it gains distrust points (more the lower the score) and plays D, C, D; at 7 points it defects for good. Distrust wears off by one point every 18 moves.",
    },
    {
      id: "appold",
      name: "Appold",
      cls: SecondByAppold,
      libClass: "SecondByAppold",
      group: "axelrod2more",
      defaultOff: true,
      a80: { rank: 22, code: "K88R", author: "Scott Appold" },
      stochastic: true,
      memory: Infinity,
      description:
        "Cooperates for 4 moves and once more after the opponent's first defection. Otherwise it cooperates with the probability that the opponent cooperated in reply to the move it made two turns ago, as measured over the game so far.",
    },
    {
      id: "gobymajority",
      name: "Go By Majority",
      cls: GoByMajority,
      libClass: "GoByMajority",
      group: "axelrod2more",
      defaultOff: true,
      a80: { rank: 23, code: "K31R", author: "Gail Grisell" },
      stochastic: false,
      memory: Infinity,
      description:
        "Cooperates unless the opponent has defected more often than they have cooperated; ties go to cooperation. Grisell's entry was 10 lines of BASIC.",
    },
    {
      id: "tranquilizer",
      name: "Tranquilizer",
      cls: SecondByTranquilizer,
      libClass: "SecondByTranquilizer",
      group: "axelrod2more",
      defaultOff: true,
      a80: { rank: 27, code: "K67R", author: "Craig Feathers" },
      stochastic: true,
      memory: Infinity,
      description:
        "Cooperates at first. While it averages at least 2.25 points a move it slips in random defections, each followed by two cooperations, with the chance tuned by how opponents reacted to earlier ones. Between 1.75 and 2.25 points it cooperates with a probability built from the opponent's cooperation, their current run of defections and the score gap. Below 1.75 it plays Tit For Tat.",
    },
    {
      id: "grofman",
      name: "Grofman",
      cls: SecondByGrofman,
      libClass: "SecondByGrofman",
      group: "axelrod2more",
      defaultOff: true,
      a80: { rank: 28, code: "K86R", author: "Bernard Grofman" },
      stochastic: false,
      memory: 8,
      description:
        "Cooperates twice, then plays Tit For Tat up to move 7. After that it counts defections in 7 of the opponent's last 8 moves (skipping the latest): after its own C it cooperates unless there were 3 or more, and after its own D it cooperates only if there was at most 1.",
    },
    {
      id: "reviseddowning",
      name: "Revised Downing",
      cls: RevisedDowning,
      libClass: "RevisedDowning",
      group: "axelrod2more",
      defaultOff: true,
      a80: { rank: 40, code: "K59R", author: "Leslie Downing" },
      stochastic: false,
      memory: Infinity,
      description:
        "Downing's revision of his first-tournament rule. It estimates how often the opponent cooperates after its own cooperation and after its own defection, starting from the assumption that cooperation is returned and defection is not, and uses those estimates to choose between cooperating, alternating and defecting.",
    },
    {
      id: "gladstein",
      name: "Gladstein",
      cls: SecondByGladstein,
      libClass: "SecondByGladstein",
      group: "axelrod2more",
      defaultOff: true,
      a80: { rank: 46, code: "K76R", author: "David Gladstein" },
      stochastic: false,
      memory: Infinity,
      description:
        "Axelrod's TESTER. It defects on the first move to test the opponent. If the opponent ever defects, it apologises with a cooperation and plays Tit For Tat from then on. Otherwise it treats the opponent as a patsy and defects whenever more than half of its own moves so far are cooperations.",
    },
    {
      id: "gradual",
      name: "Gradual",
      cls: Gradual,
      libClass: "Gradual",
      group: "gradual",
      stochastic: false,
      memory: Infinity,
      description:
        "Cooperates until the opponent defects. When it sees the opponent's n-th defection it defects n times in a row, then cooperates twice to calm things down. This is the library's Gradual (from CRISTAL-SMAC 2018), where n also counts defections made during a punishment.",
    },
    {
      id: "originalgradual",
      name: "Original Gradual",
      cls: OriginalGradual,
      libClass: "OriginalGradual",
      group: "gradual",
      defaultOff: true,
      stochastic: false,
      memory: Infinity,
      description:
        "The library's reading of Gradual as published in 1997: the punishment only lengthens when the opponent defects while Gradual is neither punishing nor calming. It reproduces the scores Beaufils et al. reported.",
    },
    {
      id: "cooperator",
      name: "Cooperator",
      cls: Cooperator,
      libClass: "Cooperator",
      group: "sp2012",
      sp: { label: "ALLC" },
      stochastic: false,
      memory: 0,
      description: "Always cooperates.",
    },
    {
      id: "defector",
      name: "Defector",
      cls: Defector,
      libClass: "Defector",
      group: "sp2012",
      sp: { label: "ALLD" },
      stochastic: false,
      memory: 0,
      description: "Always defects.",
    },
    {
      id: "zdextort2",
      name: "ZD-Extort-2",
      cls: ZDExtort2,
      libClass: "ZDExtort2",
      group: "sp2012",
      sp: { label: "EXTORT-2", scoreRank: 18, winsRank: 2 },
      stochastic: true,
      memory: 1,
      description:
        "An extortionate zero-determinant memory-one strategy: P(C) after CC, CD, DC, DD is 8/9, 1/2, 1/3, 0. It enforces a payoff above P that is twice the opponent's, so it rarely loses a match yet scores poorly overall.",
    },
    {
      id: "hardgobymajority",
      name: "Hard Go By Majority",
      cls: HardGoByMajority,
      libClass: "HardGoByMajority",
      group: "sp2012",
      sp: { label: "HARD_MAJO", scoreRank: 13, winsRank: 5 },
      stochastic: false,
      memory: Infinity,
      description:
        "Defects whenever the opponent has defected at least as often as they have cooperated, including on the first move. Otherwise cooperates.",
    },
    {
      id: "joss",
      name: "Joss",
      cls: FirstByJoss,
      libClass: "FirstByJoss",
      group: "sp2012",
      sp: { label: "HARD_JOSS", scoreRank: 16, winsRank: 4 },
      stochastic: true,
      memory: 1,
      description:
        "Tit For Tat that cooperates only 90% of the time after the opponent cooperates. Johann Joss entered it in Axelrod's first tournament.",
    },
    {
      id: "hardtitfortat",
      name: "Hard Tit For Tat",
      cls: HardTitForTat,
      libClass: "HardTitForTat",
      group: "sp2012",
      sp: { label: "HARD_TFT", scoreRank: 12, winsRank: 10 },
      stochastic: false,
      memory: 3,
      description: "Defects if the opponent defected in any of the last three moves; otherwise cooperates.",
    },
    {
      id: "hardtitfor2tats",
      name: "Hard Tit For 2 Tats",
      cls: HardTitFor2Tats,
      libClass: "HardTitFor2Tats",
      group: "sp2012",
      sp: { label: "HARD_TF2T", scoreRank: 6, winsRank: 17 },
      stochastic: false,
      memory: 3,
      description: "Defects if the opponent defected twice in a row within the last three moves; otherwise cooperates.",
    },
    {
      id: "grudger",
      name: "Grudger",
      cls: Grudger,
      libClass: "Grudger",
      group: "sp2012",
      alsoIn: ["axelrod2more"],
      a80: { rank: 52, code: "K34R", author: "James W Friedman" },
      sp: { label: "GRIM", scoreRank: 10, winsRank: 11 },
      stochastic: false,
      memory: Infinity,
      description:
        "Cooperates until the opponent defects once, then defects forever. James W Friedman entered it in both of Axelrod's tournaments.",
    },
    {
      id: "gtft",
      name: "GTFT",
      cls: GTFT,
      libClass: "GTFT",
      group: "sp2012",
      sp: { label: "GTFT", scoreRank: 2, winsRank: 18 },
      stochastic: true,
      memory: 1,
      description:
        "Generous Tit For Tat: always cooperates after an opponent cooperation and forgives a defection with probability p = min(1 − (T − R)/(R − S), (R − P)/(T − P)) = 1/3. As in the library, p comes from the standard payoffs even when a tournament uses others.",
    },
    {
      id: "titfor2tats",
      name: "Tit For 2 Tats",
      cls: TitFor2Tats,
      libClass: "TitFor2Tats",
      group: "sp2012",
      alsoIn: ["axelrod2more"],
      a80: { rank: 24, code: "K90R", author: "John Maynard Smith" },
      sp: { label: "TF2T", scoreRank: 3 },
      stochastic: false,
      memory: 2,
      description:
        "Defects only after two consecutive opponent defections. John Maynard Smith entered it in Axelrod's second tournament (K90R), where it placed 24th.",
    },
    {
      id: "wsls",
      name: "Win-Stay Lose-Shift",
      cls: WinStayLoseShift,
      libClass: "WinStayLoseShift",
      group: "sp2012",
      sp: { label: "WSLS", scoreRank: 7, winsRank: 13 },
      stochastic: false,
      memory: 1,
      description:
        "Also called Pavlov. Repeats its move after earning R or T and switches after S or P, which means it cooperates exactly when both players made the same move last round.",
    },
    {
      id: "random",
      name: "Random",
      cls: RandomPlayer,
      libClass: "Random",
      group: "sp2012",
      alsoIn: ["axelrod2more"],
      a80: { rank: 62, code: "K93R", author: "Axelrod's RANDOM rule" },
      sp: { label: "RANDOM", scoreRank: 8, winsRank: 8 },
      stochastic: true,
      memory: 0,
      description: "Cooperates with probability 0.5 on every move. Axelrod included it in both tournaments; in the second it is the Fortran K93R.",
    },
    {
      id: "zdgtft2",
      name: "ZD-GTFT-2",
      cls: ZDGTFT2,
      libClass: "ZDGTFT2",
      group: "sp2012",
      sp: { label: "ZDGTFT-2", scoreRank: 1, winsRank: 16 },
      stochastic: true,
      memory: 1,
      description:
        "A generous zero-determinant memory-one strategy: P(C) after CC, CD, DC, DD is 1, 1/8, 1, 1/4. It came first on average score in Stewart & Plotkin's tournament.",
    },
    {
      id: "calculator",
      name: "Calculator",
      cls: Calculator,
      libClass: "Calculator",
      group: "sp2012",
      sp: { label: "CALCULATOR" },
      stochastic: true,
      memory: Infinity,
      description:
        "Plays like Joss for 20 moves. On move 21 it checks whether the opponent's moves so far repeat in a cycle of length 10 or less; if so it defects forever, otherwise it plays Tit For Tat.",
    },
    {
      id: "prober",
      name: "Prober",
      cls: Prober,
      libClass: "Prober",
      group: "sp2012",
      sp: { label: "PROBE", scoreRank: 15, winsRank: 9 },
      stochastic: false,
      memory: Infinity,
      description: "Opens D, C, C. If the opponent cooperated on moves 2 and 3 it defects forever; otherwise it plays Tit For Tat.",
    },
    {
      id: "prober2",
      name: "Prober 2",
      cls: Prober2,
      libClass: "Prober2",
      group: "sp2012",
      sp: { label: "PROBE2", scoreRank: 9, winsRank: 12 },
      stochastic: false,
      memory: Infinity,
      description: "Opens D, C, C. If the opponent answered D then C on moves 2 and 3 it cooperates forever; otherwise it plays Tit For Tat.",
    },
    {
      id: "prober3",
      name: "Prober 3",
      cls: Prober3,
      libClass: "Prober3",
      group: "sp2012",
      sp: { label: "PROBE3", scoreRank: 17, winsRank: 7 },
      stochastic: false,
      memory: Infinity,
      description: "Opens D, C. If the opponent cooperated on move 2 it defects forever; otherwise it plays Tit For Tat.",
    },
    {
      id: "hardprober",
      name: "Hard Prober",
      cls: HardProber,
      libClass: "HardProber",
      group: "sp2012",
      sp: { label: "HARD_PROBE", scoreRank: 5, winsRank: 6 },
      stochastic: false,
      memory: Infinity,
      description: "Opens D, D, C, C. If the opponent cooperated on moves 2 and 3 it defects forever; otherwise it plays Tit For Tat.",
    },
    {
      id: "naiveprober",
      name: "Naive Prober",
      cls: NaiveProber,
      libClass: "NaiveProber",
      group: "sp2012",
      sp: { label: "NAIVE_PROBER" },
      stochastic: true,
      memory: 1,
      description: "Tit For Tat that defects at random 10% of the time after the opponent cooperates.",
    },
  ];

  if (POLICY || PPO_POLICY) {
    GROUPS.push({
      id: "rl",
      title: "Reinforcement learning",
      short: "RL",
      note: "The tabular Q-learning and PPO agents trained in Python (rl/). Off by default.",
    });
  }
  if (POLICY) {
    const s = POLICY.settings;
    CATALOGUE.push({
      id: "rlagent",
      name: "Q-learning agent",
      cls: QTableAgent,
      libClass: null,
      source: "rl/agent.py, trained with python -m rl.train",
      group: "rl",
      defaultOff: true,
      stochastic: false,
      memory: Infinity,
      description: `Trained with tabular Q-learning over ${s.episodes.toLocaleString("en-US")} random-end matches against all 48 strategies, then frozen. Before each move it looks up its state: the turn phase, how often the opponent has cooperated, whether the opponent's cooperation follows its own (reciprocity), and the last two rounds. It plays the action with the higher Q-value. The random end enters as the discount γ = 1 − ${s.pEnd}. States it never met fall back to Tit For Tat. Its lookup table, payoffs and transforms are in the Learning Agents Report, linked at the top of the page.`,
    });
  }
  if (PPO_POLICY) {
    const s = PPO_POLICY.settings;
    CATALOGUE.push({
      id: "ppoagent",
      name: "PPO agent",
      cls: PPOAgent,
      libClass: null,
      source: "rl/agent.py, trained with python -m rl.ppo",
      group: "rl",
      defaultOff: true,
      stochastic: true,
      memory: Infinity,
      description: `Trained with tabular PPO (proximal policy optimisation) over ${s.episodes.toLocaleString("en-US")} random-end matches against all 48 strategies, then frozen. It reads the same state as the Q-learning agent, but keeps a probability of cooperating for each state instead of two Q-values, and draws every move from it, so it can mix C and D where different opponents look alike. The random end enters as the discount γ = 1 − ${s.pEnd}. States it never met fall back to Tit For Tat. Its probability table and its comparison with the Q-learning agent are in the Learning Agents Report, linked at the top of the page.`,
    });
  }

  const STRATEGIES = CATALOGUE.map((entry) => {
    const def = Object.assign({ alsoIn: [], a80: null, sp: null, defaultOff: false }, entry);
    def.groups = [def.group, ...def.alsoIn];
    def.make = () => {
      const player = new entry.cls();
      player.stochastic = def.stochastic;
      return player;
    };
    return def;
  });

  const byId = new Map(STRATEGIES.map((def) => [def.id, def]));

  Object.assign(Axl, {
    GROUPS,
    STRATEGIES,
    strategy: (id) => byId.get(id),
    agentPolicy: POLICY,
    ppoPolicy: PPO_POLICY,
    AgentFeatures,
    classes: {
      TitForTat,
      MemoryOnePlayer,
      SecondByMauk,
      Gradual,
      OriginalGradual,
      QTableAgent,
      PPOAgent,
    },
  });
  if (typeof module !== "undefined" && module.exports) module.exports = Axl;
})(typeof globalThis !== "undefined" ? globalThis : this);
