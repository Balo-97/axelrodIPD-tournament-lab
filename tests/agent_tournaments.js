/*
 * Ranks a trained agent in random-end tournaments over many seeds: all 48
 * strategies plus the agent, Axelrod's p = 0.00346, 5 repetitions. Uses the
 * app's engine, which plays the same matches as axelrod.Tournament (see
 * check_agent_parity.js), but runs in seconds instead of minutes per seed.
 *
 *   node tests/agent_tournaments.js [seeds=30] [first=1] [agent=rlagent|ppoagent]
 *
 * Writes robustness.json (or robustness-<first>.json when the seeds do not
 * start at 1) to rl/out/ for the Q-learning agent and rl/out/ppo/ for the PPO
 * agent; `python -m rl.report` and `python -m rl.paper` read them.
 */
"use strict";

const fs = require("fs");
const path = require("path");
const Axl = require(path.join(__dirname, "..", "js", "engine.js"));
require(path.join(__dirname, "..", "js", "strategies.js"));

const seeds = Number(process.argv[2] || 30);
const first = Number(process.argv[3] || 1);
const agentId = process.argv[4] || "rlagent";
// The field plus this agent only: the other agent stays out.
const defs = Axl.STRATEGIES.filter((d) => d.group !== "rl" || d.id === agentId);
const agent = defs.findIndex((d) => d.id === agentId);
if (agent < 0) throw new Error(`No trained agent "${agentId}": run python -m rl.train or python -m rl.ppo first.`);
const outDir = path.join(__dirname, "..", "rl", "out", agentId === "ppoagent" ? "ppo" : "");

(async () => {
  const rows = [];
  for (let seed = first; seed < first + seeds; seed++) {
    const res = await Axl.runTournament(defs, { probEnd: 0.00346, repetitions: 5, seed }, { yieldToHost: false });
    const rank = res.ranking.indexOf(agent) + 1;
    const best = res.ranking.find((i) => i !== agent);
    rows.push({
      seed,
      rank,
      agent: res.medianScores[agent],
      bestOther: defs[best].id,
      bestOtherScore: res.medianScores[best],
      top: res.ranking.slice(0, 5).map((i) => [defs[i].id, res.medianScores[i]]),
    });
    console.log(`seed ${seed}: agent ${rank} of ${defs.length} (${res.medianScores[agent].toFixed(3)}), best other ${defs[best].name} ${res.medianScores[best].toFixed(3)}`);
  }
  const wins = rows.filter((r) => r.rank === 1).length;
  const ranks = rows.map((r) => r.rank).sort((a, b) => a - b);
  const summary = { seeds, wins, medianRank: ranks[ranks.length >> 1], worstRank: ranks[ranks.length - 1], rows };
  const out = path.join(outDir, first === 1 ? "robustness.json" : `robustness-${first}.json`);
  fs.writeFileSync(out, JSON.stringify(summary, null, 1));
  console.log(`\nfirst in ${wins} of ${seeds} tournaments; median rank ${summary.medianRank}, worst ${summary.worstRank}. Wrote ${out}`);
})();
