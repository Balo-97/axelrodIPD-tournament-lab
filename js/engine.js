/*
 * Axelrod Tournament Lab: match and tournament engine.
 *
 * A JavaScript port of the parts of the Python `axelrod` library
 * (https://github.com/Axelrod-Python/Axelrod) that run a tournament: the stage
 * game, the Match and Tournament loops, and the ResultSet summaries.
 *
 * Random numbers come from the same MT19937 generator and seeding chain the
 * library gets from numpy's legacy RandomState, so a seed here reproduces the
 * library's matches move for move:
 *   Tournament seed -> one seed per pairing -> Match RNG -> one seed per
 *   stochastic player (+ the noise flips).
 */
(function (root) {
  "use strict";

  const C = 0;
  const D = 1;

  // ---------------------------------------------------------------------------
  // Random numbers: numpy.random.RandomState (MT19937, legacy seeding)
  // ---------------------------------------------------------------------------

  class MT19937 {
    constructor(seed) {
      this.mt = new Uint32Array(624);
      this.index = 624;
      this.seed(seed);
    }

    // numpy `mt19937_seed`: Knuth's initialisation from the reference code.
    seed(seed) {
      const mt = this.mt;
      mt[0] = seed >>> 0;
      for (let i = 1; i < 624; i++) {
        const prev = mt[i - 1] ^ (mt[i - 1] >>> 30);
        mt[i] = (Math.imul(1812433253, prev) + i) >>> 0;
      }
      this.index = 624;
    }

    twist() {
      const mt = this.mt;
      let i = 0;
      let y;
      for (; i < 227; i++) {
        y = (mt[i] & 0x80000000) | (mt[i + 1] & 0x7fffffff);
        mt[i] = mt[i + 397] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      }
      for (; i < 623; i++) {
        y = (mt[i] & 0x80000000) | (mt[i + 1] & 0x7fffffff);
        mt[i] = mt[i - 227] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      }
      y = (mt[623] & 0x80000000) | (mt[0] & 0x7fffffff);
      mt[623] = mt[396] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      this.index = 0;
    }

    nextUint32() {
      if (this.index >= 624) this.twist();
      let y = this.mt[this.index++];
      y ^= y >>> 11;
      y ^= (y << 7) & 0x9d2c5680;
      y ^= (y << 15) & 0xefc60000;
      y ^= y >>> 18;
      return y >>> 0;
    }

    // numpy `random_sample()`: 53-bit double in [0, 1).
    nextDouble() {
      const a = this.nextUint32() >>> 5;
      const b = this.nextUint32() >>> 6;
      return (a * 67108864 + b) / 9007199254740992;
    }
  }

  // Mirrors axelrod.random_.RandomGenerator.
  class RandomGenerator {
    constructor(seed) {
      this.originalSeed = seed;
      this.mt = new MT19937(seed);
    }

    random() {
      return this.mt.nextDouble();
    }

    // randint(low=0, high=2**32 - 1, dtype="uint64") with numpy's masked
    // rejection sampling: only 0xFFFFFFFF is rejected.
    randomSeedInt() {
      let value;
      do {
        value = this.mt.nextUint32();
      } while (value === 0xffffffff);
      return value;
    }

    // C with probability p. No number is drawn when p is 0 or 1.
    randomChoice(p = 0.5) {
      if (p === 0) return D;
      if (p === 1) return C;
      return this.random() < p ? C : D;
    }

    randomFlip(action, threshold) {
      return this.randomChoice(threshold) === C ? 1 - action : action;
    }
  }

  // ---------------------------------------------------------------------------
  // Stage game
  // ---------------------------------------------------------------------------

  class Game {
    constructor(r = 3, s = 0, t = 5, p = 1) {
      this.r = r;
      this.s = s;
      this.t = t;
      this.p = p;
      // Indexed by 2 * own action + opponent action.
      this.table = [
        [r, r],
        [s, t],
        [t, s],
        [p, p],
      ];
    }

    score(own, other) {
      return this.table[own * 2 + other];
    }

    RPST() {
      return [this.r, this.p, this.s, this.t];
    }

    // The usual Prisoner's Dilemma conditions: T > R > P > S and 2R > T + S.
    validate() {
      const { r, s, t, p } = this;
      const problems = [];
      if (!(t > r && r > p && p > s)) problems.push("Payoffs must satisfy T > R > P > S.");
      if (!(2 * r > t + s)) problems.push("Payoffs must satisfy 2R > T + S.");
      return problems;
    }
  }

  const DEFAULT_GAME = new Game();

  // ---------------------------------------------------------------------------
  // Players
  // ---------------------------------------------------------------------------

  // Base class for strategies. A fresh instance is built for every match,
  // which plays the role of Player.reset() in the library.
  class Player {
    constructor() {
      this.history = [];
      this.cooperations = 0;
      this.defections = 0;
      this._random = null;
      this.matchAttributes = { length: -1, game: DEFAULT_GAME, noise: 0 };
    }

    setMatchAttributes(attributes) {
      this.matchAttributes = attributes;
      this.receiveMatchAttributes();
    }

    // Override to read the game, match length or noise.
    receiveMatchAttributes() {}

    setSeed(seed) {
      this._random = new RandomGenerator(seed);
    }

    updateHistory(play) {
      this.history.push(play);
      if (play === C) this.cooperations++;
      else this.defections++;
    }

    strategy() {
      throw new Error("strategy() is not implemented");
    }
  }

  // ---------------------------------------------------------------------------
  // Helpers shared by strategies
  // ---------------------------------------------------------------------------

  // Python's history[-k].
  function last(history, k = 1) {
    return history[history.length - k];
  }

  // axelrod._strategy_utils.detect_cycle
  function detectCycle(history, minSize = 1, maxSize = 12, offset = 0) {
    const tail = history.slice(offset);
    const largest = Math.min(Math.floor(tail.length / 2), maxSize);
    for (let size = minSize; size <= largest; size++) {
      let hasCycle = true;
      for (let j = 0; j < tail.length; j++) {
        if (tail[j] !== tail[j % size]) {
          hasCycle = false;
          break;
        }
      }
      if (hasCycle) return tail.slice(0, size);
    }
    return null;
  }

  // Total scores of an interaction given as two action arrays.
  function finalScores(a, b, game = DEFAULT_GAME) {
    let sa = 0;
    let sb = 0;
    for (let t = 0; t < a.length; t++) {
      const pay = game.score(a[t], b[t]);
      sa += pay[0];
      sb += pay[1];
    }
    return [sa, sb];
  }

  // ---------------------------------------------------------------------------
  // Match
  // ---------------------------------------------------------------------------

  // axelrod.match.sample_length
  function sampleLength(probEnd, randomValue) {
    if (probEnd === 0) return Infinity;
    if (probEnd === 1) return 1;
    return Math.ceil(Math.log(1 - randomValue) / Math.log(1 - probEnd));
  }

  // Mirrors axelrod.Match. `defs` are two strategy definitions (see
  // strategies.js); each play() builds fresh players, seeds the stochastic
  // ones from the match RNG and plays the turns. Repeated play() calls continue
  // the same RNG stream, exactly as tournament repetitions do.
  class Match {
    constructor(defs, { turns = 200, probEnd = 0, game = DEFAULT_GAME, noise = 0, seed = 0 } = {}) {
      this.defs = defs;
      this.probEnd = probEnd || 0;
      this.turns = turns == null ? Infinity : turns;
      this.game = game;
      this.noise = noise || 0;
      this.matchAttributes = {
        length: this.probEnd ? Infinity : this.turns,
        game,
        noise: this.noise,
      };
      this.seed = seed;
      this._random = new RandomGenerator(seed);
    }

    play() {
      let turns = this.turns;
      if (this.probEnd) {
        const r = this._random.random();
        turns = Math.min(sampleLength(this.probEnd, r), this.turns);
      }
      const players = [this.defs[0].make(), this.defs[1].make()];
      for (const player of players) {
        player.setMatchAttributes(this.matchAttributes);
        if (player.stochastic) player.setSeed(this._random.randomSeedInt());
      }
      const [p1, p2] = players;
      const a = new Uint8Array(turns);
      const b = new Uint8Array(turns);
      const noise = this.noise;
      for (let t = 0; t < turns; t++) {
        let s1 = p1.strategy(p2);
        let s2 = p2.strategy(p1);
        if (noise) {
          // The match RNG flips the moves, so neither player can predict it.
          s1 = this._random.randomFlip(s1, noise);
          s2 = this._random.randomFlip(s2, noise);
        }
        p1.updateHistory(s1);
        p2.updateHistory(s2);
        a[t] = s1;
        b[t] = s2;
      }
      return { a, b };
    }
  }

  // ---------------------------------------------------------------------------
  // Tournament
  // ---------------------------------------------------------------------------

  function median(values) {
    const sorted = values.filter((v) => !Number.isNaN(v)).sort((x, y) => x - y);
    if (!sorted.length) return NaN;
    const mid = sorted.length >> 1;
    return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  }

  function mean(values) {
    let total = 0;
    for (const v of values) total += v;
    return values.length ? total / values.length : NaN;
  }

  // Compensated summation, as pandas uses for groupby sums and means. The
  // library's normalised scores go through it, and exact ties in the ranking
  // depend on matching it to the last bit.
  function kahanSum(values) {
    let sum = 0;
    let compensation = 0;
    for (const value of values) {
      const y = value - compensation;
      const t = sum + y;
      compensation = t - sum - y;
      sum = t;
    }
    return sum;
  }

  // Yield to the page between time slices. A MessageChannel is not throttled
  // in background tabs the way setTimeout is.
  let tickChannel = null;
  const tickQueue = [];
  function nextTick() {
    if (typeof MessageChannel === "undefined") return new Promise((resolve) => setTimeout(resolve, 0));
    if (!tickChannel) {
      tickChannel = new MessageChannel();
      tickChannel.port1.onmessage = () => tickQueue.shift()();
    }
    return new Promise((resolve) => {
      tickQueue.push(resolve);
      tickChannel.port2.postMessage(null);
    });
  }
  const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

  // Mirrors axelrod.Tournament(...).play(): a round robin over every pairing
  // including self-play (each side is a separate clone), `repetitions` matches
  // per pairing. Matches are played in time slices so a page stays responsive.
  async function runTournament(defs, options = {}, hooks = {}) {
    const {
      turns = 200,
      repetitions = 5,
      noise = 0,
      probEnd = 0,
      seed = 0,
      game = DEFAULT_GAME,
    } = options;
    const n = defs.length;
    const seeds = new RandomGenerator(seed); // BulkRandomGenerator
    const pairs = [];
    for (let i = 0; i < n; i++) {
      for (let j = i; j < n; j++) pairs.push({ i, j, seed: seeds.randomSeedInt() });
    }

    const interactions = new Map();
    let sliceStart = now();
    for (let k = 0; k < pairs.length; k++) {
      const pair = pairs[k];
      const match = new Match([defs[pair.i], defs[pair.j]], {
        turns: probEnd ? Infinity : turns,
        probEnd,
        game,
        noise,
        seed: pair.seed,
      });
      const reps = [];
      for (let r = 0; r < repetitions; r++) reps.push(match.play());
      interactions.set(pair.i * n + pair.j, reps);

      if (now() - sliceStart > 14) {
        if (hooks.onProgress) hooks.onProgress(k + 1, pairs.length);
        if (hooks.yieldToHost !== false) await nextTick();
        if (hooks.isCancelled && hooks.isCancelled()) return null;
        sliceStart = now();
      }
    }
    if (hooks.onProgress) hooks.onProgress(pairs.length, pairs.length);
    return buildResults(defs, interactions, { turns, repetitions, noise, probEnd, seed, game, pairs });
  }

  // Mirrors the parts of axelrod.ResultSet the app shows. Self-interactions
  // count in the payoff matrix but not in scores, wins or ranking.
  function buildResults(defs, interactions, settings) {
    const n = defs.length;
    const R = settings.repetitions;
    const game = settings.game;
    const grid = (fill) => Array.from({ length: n }, () => Array.from({ length: n }, fill));

    const payoffs = grid(() => new Array(R).fill(0)); // score per turn, per repetition
    const coopRate = grid(() => 0); // share of turns the row player cooperated
    const coopCount = grid(() => 0);
    const turnCount = grid(() => 0);
    const scoreDiff = grid(() => 0); // mean (row - column) score per turn
    const normalisedScores = Array.from({ length: n }, () => new Array(R).fill(0));
    const wins = Array.from({ length: n }, () => new Array(R).fill(0));
    const scores = Array.from({ length: n }, () => new Array(R).fill(0));

    for (let i = 0; i < n; i++) {
      for (let j = i; j < n; j++) {
        const reps = interactions.get(i * n + j);
        for (let r = 0; r < R; r++) {
          const { a, b } = reps[r];
          const len = a.length;
          const [sa, sb] = finalScores(a, b, game);
          let ca = 0;
          let cb = 0;
          for (let t = 0; t < len; t++) {
            if (a[t] === C) ca++;
            if (b[t] === C) cb++;
          }
          const spa = len ? sa / len : NaN;
          const spb = len ? sb / len : NaN;
          if (i === j) {
            payoffs[i][i][r] = (spa + spb) / 2;
            coopCount[i][i] += ca + cb;
            turnCount[i][i] += 2 * len;
            continue;
          }
          payoffs[i][j][r] = spa;
          payoffs[j][i][r] = spb;
          coopCount[i][j] += ca;
          coopCount[j][i] += cb;
          turnCount[i][j] += len;
          turnCount[j][i] += len;
          scoreDiff[i][j] += len ? (sa - sb) / len / R : 0;
          scoreDiff[j][i] += len ? (sb - sa) / len / R : 0;
          scores[i][r] += sa;
          scores[j][r] += sb;
          if (sa > sb) wins[i][r]++;
          else if (sb > sa) wins[j][r]++;
        }
      }
    }

    for (let i = 0; i < n; i++) {
      for (let r = 0; r < R; r++) {
        const againstOthers = [];
        for (let j = 0; j < n; j++) if (j !== i) againstOthers.push(payoffs[i][j][r]);
        normalisedScores[i][r] = n > 1 ? kahanSum(againstOthers) / (n - 1) : NaN;
      }
      for (let j = 0; j < n; j++) coopRate[i][j] = turnCount[i][j] ? coopCount[i][j] / turnCount[i][j] : NaN;
    }

    const payoffMatrix = payoffs.map((row) => row.map((cell) => mean(cell)));
    const medianScores = normalisedScores.map((row) => median(row));
    const ranking = Array.from({ length: n }, (_, i) => i).sort((x, y) => medianScores[y] - medianScores[x]);

    const cooperatingRating = defs.map((_, i) => {
      let coops = 0;
      let length = 0;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        coops += coopCount[i][j];
        length += turnCount[i][j];
      }
      return coops / Math.max(1, length);
    });

    return {
      defs,
      settings,
      interactions,
      payoffs,
      payoffMatrix,
      scoreDiff,
      coopRate,
      normalisedScores,
      medianScores,
      meanScores: normalisedScores.map((row) => mean(row)),
      scores,
      wins,
      medianWins: wins.map((row) => median(row)),
      cooperatingRating,
      ranking,
      // Moves of the (row, column) pairing in repetition r, row player first.
      interaction(rowIndex, colIndex, r) {
        const lo = Math.min(rowIndex, colIndex);
        const hi = Math.max(rowIndex, colIndex);
        const rep = interactions.get(lo * n + hi)[r];
        return rowIndex <= colIndex ? { a: rep.a, b: rep.b } : { a: rep.b, b: rep.a };
      },
    };
  }

  const Axl = {
    C,
    D,
    MT19937,
    RandomGenerator,
    Game,
    DEFAULT_GAME,
    Player,
    Match,
    last,
    detectCycle,
    finalScores,
    sampleLength,
    median,
    mean,
    runTournament,
    buildResults,
  };

  root.Axl = Object.assign(root.Axl || {}, Axl);
  if (typeof module !== "undefined" && module.exports) module.exports = root.Axl;
})(typeof globalThis !== "undefined" ? globalThis : this);
