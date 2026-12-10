/*
 * Checks the app's copy of a trained agent (and of Mauk) against Python.
 * `python -m rl.evaluate --tournament` plays the full random-end tournament,
 * 48 strategies plus the agent, with axelrod.Tournament and saves every move
 * to rl/out/evaluation.json (rl/out/ppo/evaluation.json with --agent ppo).
 * This replays it with the JavaScript engine.
 *
 *   node tests/check_agent_parity.js
 *   node tests/check_agent_parity.js rl/out/ppo/evaluation.json
 */
"use strict";

const fs = require("fs");
const path = require("path");
const Axl = require(path.join(__dirname, "..", "js", "engine.js"));
require(path.join(__dirname, "..", "js", "strategies.js"));

const file = process.argv[2] || path.join(__dirname, "..", "rl", "out", "evaluation.json");
const ref = JSON.parse(fs.readFileSync(file, "utf8")).tournament;
if (!ref) throw new Error(`${file} has no tournament; run python -m rl.evaluate --tournament`);

const toStr = (moves) => Array.from(moves, (m) => (m === Axl.C ? "C" : "D")).join("");
const defs = ref.ids.map((id) => {
  const def = Axl.strategy(id);
  if (!def) throw new Error(`The app has no strategy "${id}"`);
  return def;
});

(async () => {
  const res = await Axl.runTournament(defs, { probEnd: 0.00346, repetitions: ref.repetitions, seed: ref.seed }, { yieldToHost: false });
  const n = defs.length;
  let compared = 0;
  let differ = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      for (let r = 0; r < ref.repetitions; r++) {
        const { a, b } = res.interaction(i, j, r);
        const [ea, eb] = i === j ? ref.moves[`${i},${i},${r}`] : [ref.moves[`${i},${j},${r}`][0], ref.moves[`${j},${i},${r}`][0]];
        compared++;
        if (toStr(a) !== ea || toStr(b) !== eb) {
          differ++;
          if (differ <= 10) console.log(`  differs: ${ref.ids[i]} vs ${ref.ids[j]} rep ${r}`);
        }
      }
    }
  }
  const ranking = res.ranking.map((i) => ref.ids[i]);
  const sameRanking = ranking.join() === ref.ranking.join();
  console.log(`${compared} interactions compared, ${differ} differ; ranking ${sameRanking ? "identical" : "differs"}`);
  const agentId = ref.ids.find((id) => id === "rlagent" || id === "ppoagent");
  console.log(`${agentId} ranked ${ranking.indexOf(agentId) + 1} of ${n} (seed ${ref.seed})`);
  process.exit(differ || !sameRanking ? 1 : 0);
})();
