/*
 * Replays the tournaments dumped by reference_tournament.py with the
 * JavaScript engine and reports every difference, then sanity-checks Mauk
 * (K78R), which has no library reference.
 *
 *   node tests/check_against_library.js tests/reference.json
 */
"use strict";

const fs = require("fs");
const path = require("path");
const Axl = require(path.join(__dirname, "..", "js", "engine.js"));
require(path.join(__dirname, "..", "js", "strategies.js"));

const { C, D, Game, Match } = Axl;
const toStr = (moves) => Array.from(moves, (m) => (m === C ? "C" : "D")).join("");
const close = (x, y) => Math.abs(x - y) <= 1e-9 * Math.max(1, Math.abs(x), Math.abs(y));

let failures = 0;
function fail(message) {
  failures++;
  if (failures <= 25) console.log("  FAIL " + message);
}

const reference = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const byLibClass = new Map(Axl.STRATEGIES.filter((s) => s.libClass).map((s) => [s.libClass, s]));
const roster = reference.roster.map((name) => {
  const def = byLibClass.get(name);
  if (!def) throw new Error(`No JavaScript strategy for ${name}`);
  return def;
});

console.log(`Reference: axelrod ${reference.axelrod_version}, ${roster.length} strategies`);

// Classifiers decide which players receive seeds, so they must agree.
for (const def of roster) {
  const lib = reference.classifiers[def.libClass];
  if (lib.stochastic !== def.stochastic) fail(`${def.libClass}: stochastic ${def.stochastic} vs library ${lib.stochastic}`);
  const depth = def.memory === Infinity ? null : def.memory;
  if (lib.memory_depth !== depth) fail(`${def.libClass}: memory depth ${depth} vs library ${lib.memory_depth}`);
}

async function main() {
  for (const ref of reference.tournaments) {
    const config = ref.config;
    const game = config.game ? new Game(...config.game) : Axl.DEFAULT_GAME;
    const before = failures;
    const results = await Axl.runTournament(
      roster,
      {
        turns: config.turns,
        repetitions: config.repetitions,
        noise: config.noise || 0,
        probEnd: config.prob_end || 0,
        seed: config.seed,
        game,
      },
      { yieldToHost: false },
    );

    let compared = 0;
    const n = roster.length;
    for (let i = 0; i < n; i++) {
      for (let j = i; j < n; j++) {
        for (let r = 0; r < config.repetitions; r++) {
          const { a, b } = results.interaction(i, j, r);
          let expectA;
          let expectB;
          if (i === j) [expectA, expectB] = ref.moves[`${i},${i},${r}`];
          else [expectA, expectB] = [ref.moves[`${i},${j},${r}`][0], ref.moves[`${j},${i},${r}`][0]];
          compared++;
          if (toStr(a) !== expectA || toStr(b) !== expectB) {
            fail(`${config.name}: ${roster[i].libClass} vs ${roster[j].libClass} rep ${r} differs`);
          }
        }
      }
    }

    for (let i = 0; i < n; i++) {
      for (let r = 0; r < config.repetitions; r++) {
        if (!close(results.normalisedScores[i][r], ref.normalised_scores[i][r])) {
          fail(`${config.name}: normalised score of ${roster[i].libClass} rep ${r}`);
        }
        if (results.wins[i][r] !== ref.wins[i][r]) fail(`${config.name}: wins of ${roster[i].libClass} rep ${r}`);
      }
      if (!close(results.cooperatingRating[i], ref.cooperating_rating[i])) {
        fail(`${config.name}: cooperating rating of ${roster[i].libClass}`);
      }
      for (let j = 0; j < n; j++) {
        if (!close(results.payoffMatrix[i][j], ref.payoff_matrix[i][j])) {
          fail(`${config.name}: payoff ${roster[i].libClass} vs ${roster[j].libClass}`);
        }
      }
    }
    if (results.ranking.join() !== ref.ranking.join()) fail(`${config.name}: ranking differs`);

    const status = failures === before ? "ok" : `${failures - before} problems`;
    console.log(`Tournament "${config.name}": ${compared} interactions compared, ${status}`);
  }

  for (const ref of reference.matches) {
    const defs = ref.players.map((name) => byLibClass.get(name));
    const match = new Match(defs, { turns: ref.turns, noise: ref.noise, seed: ref.seed });
    const { a, b } = match.play();
    const ok = toStr(a) === ref.a && toStr(b) === ref.b;
    if (!ok) fail(`Match ${ref.players.join(" vs ")} (seed ${ref.seed}) differs`);
    console.log(`Match ${ref.players.join(" vs ")}, seed ${ref.seed}: ${ok ? "ok" : "differs"}`);
  }

  checkMauk();

  console.log(failures ? `\n${failures} problem(s) found.` : "\nAll checks passed.");
  process.exit(failures ? 1 : 0);
}

// Mauk (K78R) is a translation of Fortran with no library counterpart, so
// check the behaviour the code's branches promise instead.
function checkMauk() {
  const mauk = Axl.strategy("mauk");
  const play = (opponentId, seed = 1, turns = 200) =>
    new Match([mauk, Axl.strategy(opponentId)], { turns, seed }).play();
  const check = (label, condition) => {
    if (!condition) fail(`Mauk: ${label}`);
    console.log(`Mauk: ${label}: ${condition ? "ok" : "FAILED"}`);
  };

  // Against Tit For Tat: probe on 51, echo until 56, recognise TFT on 57,
  // then mutual cooperation for the rest of the game.
  const vsTft = play("tft");
  const tftA = toStr(vsTft.a);
  check("plays TFT for 50 moves, then probes", tftA.slice(0, 50) === "C".repeat(50) && tftA[50] === "D");
  check("recognises Tit For Tat and settles into cooperation", tftA.slice(56) === "C".repeat(144));

  // Defector scores only 60 in 56 moves (one T, then P), under the 135 cut.
  const vsDefector = play("defector");
  check("defects for good against Defector", toStr(vsDefector.a).slice(1) === "D".repeat(199));

  // Random averages about 2.25 a move against Tit For Tat play, so its
  // 56-move score is usually at most 135.
  let defectsForGood = 0;
  for (let seed = 1; seed <= 50; seed++) {
    const a = toStr(play("random", seed).a);
    if (a.slice(56) === "D".repeat(144)) defectsForGood++;
  }
  check(`detects Random and defects for good (${defectsForGood}/50 seeds)`, defectsForGood >= 25);

  // Against Cooperator it falls into the random-defection branch: Tit For Tat
  // with one defection every 6 to 15 moves.
  const a = toStr(play("cooperator", 3, 400).a);
  const gaps = [];
  let previous = 50;
  for (let t = 57; t < a.length; t++) {
    if (a[t] === "D") {
      gaps.push(t - previous);
      previous = t;
    }
  }
  gaps.shift(); // the first gap is measured from move 51
  check(`random defections against Cooperator every 6-15 moves (${gaps.join(" ")})`, gaps.every((g) => g >= 6 && g <= 15));
}

main();
