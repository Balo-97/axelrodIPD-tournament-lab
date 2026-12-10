/*
 * Axelrod Tournament Lab: page logic.
 *
 * Tournament runner, match viewer and strategy notes, built on engine.js and
 * strategies.js. Everything is drawn with plain DOM and inline SVG so the page
 * works offline and straight from the file system.
 */
(function () {
  "use strict";

  const Axl = window.Axl;
  const { C } = Axl;
  const STRATS = Axl.STRATEGIES;
  const GROUPS = Axl.GROUPS;
  const DEFAULT_ROSTER = STRATS.filter((def) => !def.defaultOff).map((def) => def.id);

  // ---------------------------------------------------------------------------
  // DOM helpers
  // ---------------------------------------------------------------------------

  const $ = (selector, scope = document) => scope.querySelector(selector);
  const SVG_NS = "http://www.w3.org/2000/svg";

  function applyProps(node, props) {
    if (!props) return;
    for (const [key, value] of Object.entries(props)) {
      if (value == null || value === false) continue;
      if (key === "text") node.textContent = value;
      else if (key === "dataset") Object.assign(node.dataset, value);
      else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
  }

  function appendAll(node, children) {
    for (const child of children.flat(Infinity)) {
      if (child == null || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
  }

  function h(tag, props, ...children) {
    const node = document.createElement(tag);
    applyProps(node, props);
    appendAll(node, children);
    return node;
  }

  function s(tag, props, ...children) {
    const node = document.createElementNS(SVG_NS, tag);
    applyProps(node, props);
    appendAll(node, children);
    return node;
  }

  // ---------------------------------------------------------------------------
  // Formatting and labels
  // ---------------------------------------------------------------------------

  const fmt = (x, digits = 2) => (Number.isFinite(x) ? x.toFixed(digits) : "–");
  const pct = (x) => (Number.isFinite(x) ? `${Math.round(x * 100)}%` : "–");
  const number = (x) => (Number.isFinite(x) ? x.toLocaleString("en-US", { maximumFractionDigits: 2 }) : "–");
  const plural = (n, word, many = `${word}s`) => `${n.toLocaleString("en-US")} ${n === 1 ? word : many}`;
  const moveName = (move) => (move === C ? "C" : "D");

  function ordinal(n) {
    const suffix = ["th", "st", "nd", "rd"];
    const v = n % 100;
    return n + (suffix[(v - 20) % 10] || suffix[v] || suffix[0]);
  }

  const isAxelrodGroup = (groupId) => groupId === "axelrod2" || groupId === "axelrod2more";

  // Labels follow the strategy's main group: Tit For 2 Tats was also a 1980
  // entry, but it is listed with Stewart & Plotkin.
  function optionLabel(def) {
    if (isAxelrodGroup(def.group)) return `${def.a80.rank}. ${def.name}`;
    if (def.sp && def.sp.label.toUpperCase() !== def.name.toUpperCase()) return `${def.name} (${def.sp.label})`;
    return def.name;
  }

  function shortOrigin(def) {
    if (isAxelrodGroup(def.group)) return def.a80.code;
    if (def.sp) return def.sp.label;
    if (def.group === "rl") return "RL";
    return def.group === "gradual" ? "1997" : "";
  }

  function originLines(def) {
    const lines = [];
    if (def.a80) lines.push(`Axelrod 1980 · ranked ${ordinal(def.a80.rank)} · ${def.a80.code} · ${def.a80.author}`);
    if (def.group === "gradual") lines.push("Beaufils, Delahaye & Mathieu 1997");
    if (def.id === "rlagent") lines.push("Tabular Q-learning · trained in Python against all 48 strategies");
    if (def.id === "ppoagent") lines.push("Tabular PPO · trained in Python against all 48 strategies");
    if (def.sp) {
      const ranks = [];
      if (def.sp.scoreRank) ranks.push(`${ordinal(def.sp.scoreRank)} on score`);
      if (def.sp.winsRank) ranks.push(`${ordinal(def.sp.winsRank)} on wins`);
      lines.push(`Stewart & Plotkin 2012 · ${def.sp.label}${ranks.length ? " · " + ranks.join(", ") : ""}`);
    }
    return lines;
  }

  // Every rank a source reports for this strategy, e.g. "24th (1980), 3rd (2012)".
  function reportedRanks(def) {
    const ranks = [];
    if (def.a80) ranks.push(`${ordinal(def.a80.rank)} (1980)`);
    if (def.sp && def.sp.scoreRank) ranks.push(`${ordinal(def.sp.scoreRank)} (2012)`);
    return ranks.join(", ");
  }

  function memoryText(def) {
    if (def.memory === Infinity) return "Uses the whole history";
    if (def.memory === 0) return "Ignores history";
    return `Remembers ${plural(def.memory, "move")}`;
  }

  function diceIcon() {
    return s(
      "svg",
      { class: "dice", viewBox: "0 0 12 12", "aria-hidden": "true" },
      s("title", { text: "Stochastic: uses random numbers" }),
      s("rect", { x: 0.75, y: 0.75, width: 10.5, height: 10.5, rx: 2, fill: "none", stroke: "currentColor", "stroke-width": 1.2 }),
      s("circle", { cx: 3.6, cy: 3.6, r: 1, fill: "currentColor" }),
      s("circle", { cx: 6, cy: 6, r: 1, fill: "currentColor" }),
      s("circle", { cx: 8.4, cy: 8.4, r: 1, fill: "currentColor" }),
    );
  }

  function niceTicks(lo, hi, count) {
    if (!(hi > lo)) return [lo];
    const span = hi - lo;
    let step = Math.pow(10, Math.floor(Math.log10(span / count)));
    const err = (count * step) / span;
    if (err <= 0.15) step *= 10;
    else if (err <= 0.35) step *= 5;
    else if (err <= 0.75) step *= 2;
    const ticks = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) ticks.push(Math.round(v / step) * step);
    return ticks;
  }

  // Theme-aware colour: a blend of two CSS tokens, resolved by the browser.
  const blend = (fromVar, toVar, t) =>
    `color-mix(in oklab, var(${toVar}) ${Math.round(Math.min(1, Math.max(0, t)) * 100)}%, var(${fromVar}))`;

  // ---------------------------------------------------------------------------
  // Tooltip
  // ---------------------------------------------------------------------------

  const tip = $("#tip");

  function showTip(event, ...content) {
    tip.replaceChildren();
    appendAll(tip, content);
    tip.hidden = false;
    const pad = 14;
    const { innerWidth, innerHeight } = window;
    const rect = tip.getBoundingClientRect();
    let x = event.clientX + pad;
    let y = event.clientY + pad;
    if (x + rect.width > innerWidth - 8) x = event.clientX - rect.width - pad;
    if (y + rect.height > innerHeight - 8) y = event.clientY - rect.height - pad;
    tip.style.left = `${Math.max(8, x)}px`;
    tip.style.top = `${Math.max(8, y)}px`;
  }

  function hideTip() {
    tip.hidden = true;
  }

  // ---------------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------------

  const state = {
    view: "tournament",
    tour: {
      selected: new Set(DEFAULT_ROSTER),
      results: null,
      running: false,
      runToken: 0,
      heatMode: "payoff",
      compare: "a80",
    },
    match: {
      a: "champion",
      b: "zdextort2",
      turns: 200,
      noise: 0,
      seed: 1,
      source: null, // { results, row, col, rep } when showing a tournament match
      chartMode: "cumulative",
      analysis: null,
      playhead: null,
      playing: false,
      speed: 50,
      dirty: true,
      cells: null,
      sweepTimer: 0,
    },
  };

  function readNumber(selector, { min, max, integer = false, label }) {
    const input = $(selector);
    const value = Number(input.value);
    if (input.value.trim() === "" || !Number.isFinite(value) || value < min || value > max || (integer && !Number.isInteger(value))) {
      throw new Error(`${label} must be ${integer ? "a whole number" : "a number"} from ${min} to ${max}.`);
    }
    return value;
  }

  function readGame() {
    const read = (id, label) => readNumber(id, { min: -1000, max: 1000, label: `Payoff ${label}` });
    const game = new Axl.Game(read("#t-r", "R"), read("#t-s", "S"), read("#t-t", "T"), read("#t-p", "P"));
    const problems = game.validate();
    if (problems.length) throw new Error(problems.join(" "));
    return game;
  }

  let currentGame = Axl.DEFAULT_GAME;

  // ---------------------------------------------------------------------------
  // Views
  // ---------------------------------------------------------------------------

  const VIEWS = ["tournament", "match", "strategies"];

  function showView(view, { updateHash = true } = {}) {
    if (!VIEWS.includes(view)) view = "tournament";
    state.view = view;
    for (const name of VIEWS) {
      const active = name === view;
      const tab = $(`#tab-${name}`);
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      $(`#view-${name}`).hidden = !active;
    }
    if (updateHash && location.hash !== `#${view}`) {
      try {
        history.replaceState(null, "", `#${view}`);
      } catch (err) {
        // Some embedded viewers refuse history changes; the view still switches.
      }
    }
    if (view === "match" && state.match.dirty) renderMatch();
  }

  function bindTabs() {
    const tabs = VIEWS.map((name) => $(`#tab-${name}`));
    tabs.forEach((tab, index) => {
      tab.addEventListener("click", () => showView(VIEWS[index]));
      tab.addEventListener("keydown", (event) => {
        const step = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
        if (!step) return;
        event.preventDefault();
        const next = (index + step + tabs.length) % tabs.length;
        showView(VIEWS[next]);
        tabs[next].focus();
      });
    });
    window.addEventListener("hashchange", () => showView(location.hash.slice(1), { updateHash: false }));
  }

  // ---------------------------------------------------------------------------
  // Tournament: roster
  // ---------------------------------------------------------------------------

  const ALL_AXELROD = STRATS.filter((d) => d.groups.some(isAxelrodGroup)).map((d) => d.id);
  const PRESETS = [
    { label: `Default (${DEFAULT_ROSTER.length})`, ids: DEFAULT_ROSTER },
    { label: "Axelrod top 20", ids: STRATS.filter((d) => d.groups.includes("axelrod2")).map((d) => d.id) },
    { label: `Axelrod all ${ALL_AXELROD.length}`, ids: ALL_AXELROD },
    { label: "S&P 2012", ids: STRATS.filter((d) => d.groups.includes("sp2012")).map((d) => d.id) },
    { label: `All ${STRATS.length}`, ids: STRATS.map((d) => d.id) },
    { label: "Clear", ids: [] },
  ];

  function renderPresets() {
    $("#roster-presets").replaceChildren(
      ...PRESETS.map((preset) =>
        h("button", {
          type: "button",
          class: "ghost",
          text: preset.label,
          onclick: () => {
            state.tour.selected = new Set(preset.ids);
            renderRoster();
          },
        }),
      ),
    );
  }

  function renderRoster() {
    const selected = state.tour.selected;
    const list = $("#roster-list");
    const scroll = list.scrollTop;
    list.replaceChildren();
    for (const group of GROUPS) {
      const members = STRATS.filter((def) => def.groups.includes(group.id));
      if (isAxelrodGroup(group.id)) members.sort((p, q) => p.a80.rank - q.a80.rank);
      const onCount = members.filter((def) => selected.has(def.id)).length;
      const groupBox = h("input", {
        type: "checkbox",
        onchange: (event) => {
          for (const def of members) event.target.checked ? selected.add(def.id) : selected.delete(def.id);
          renderRoster();
        },
      });
      groupBox.checked = onCount === members.length;
      groupBox.indeterminate = onCount > 0 && onCount < members.length;
      list.append(
        h(
          "div",
          { class: "rgroup" },
          h(
            "div",
            { class: "rgroup-head" },
            h("label", { class: "rgroup-title" }, groupBox, h("span", { text: group.title })),
            h("span", { class: "hint", text: `${onCount}/${members.length}` }),
          ),
          h("p", { class: "rgroup-note", text: group.note }),
          members.map((def) => rosterItem(def, group)),
        ),
      );
    }
    list.scrollTop = scroll;
    $("#roster-count").textContent = `${selected.size} selected`;
    updateEstimate();
  }

  function rosterItem(def, group) {
    const id = `r-${group.id}-${def.id}`;
    const box = h("input", {
      type: "checkbox",
      id,
      onchange: (event) => {
        if (event.target.checked) state.tour.selected.add(def.id);
        else state.tour.selected.delete(def.id);
        renderRoster();
      },
    });
    box.checked = state.tour.selected.has(def.id);
    const inAxelrod = isAxelrodGroup(group.id) && def.a80;
    const tag = group.id === "sp2012" && def.sp ? def.sp.label : inAxelrod ? def.a80.code : "";
    return h(
      "label",
      { class: "ritem", for: id, title: def.description },
      box,
      h("span", { class: "rank", text: inAxelrod ? def.a80.rank : "" }),
      h("span", { class: "rname" }, h("span", { text: def.name }), def.stochastic ? diceIcon() : null),
      h("span", { class: "tag", text: tag }),
    );
  }

  function updateEstimate() {
    const n = state.tour.selected.size;
    const reps = Number($("#t-reps").value) || 0;
    const pairings = (n * (n + 1)) / 2;
    $("#t-estimate").textContent =
      n < 2 ? "Pick at least two strategies." : `${plural(n, "strategy", "strategies")} · ${plural(pairings, "pairing")} · ${plural(pairings * reps, "match", "matches")}`;
  }

  // ---------------------------------------------------------------------------
  // Tournament: running
  // ---------------------------------------------------------------------------

  function setTourError(message) {
    const node = $("#t-error");
    node.textContent = message || "";
    node.hidden = !message;
  }

  function setProgress(done, total) {
    const box = $("#t-progress");
    box.hidden = false;
    $(".bar span", box).style.width = `${total ? (100 * done) / total : 0}%`;
    $(".progress-text", box).textContent = `${done.toLocaleString("en-US")} / ${total.toLocaleString("en-US")} pairings`;
  }

  async function runTournament() {
    const tour = state.tour;
    if (tour.running) {
      tour.runToken++; // stop the current run
      return;
    }
    let options;
    try {
      const probMode = $("#t-length-prob").checked;
      options = {
        turns: readNumber("#t-turns", { min: 1, max: 5000, integer: true, label: "Turns" }),
        repetitions: readNumber("#t-reps", { min: 1, max: 100, integer: true, label: "Repetitions" }),
        noise: readNumber("#t-noise", { min: 0, max: 1, label: "Noise" }),
        seed: readNumber("#t-seed", { min: 0, max: 4294967295, integer: true, label: "Seed" }),
        probEnd: probMode ? readNumber("#t-probend", { min: 0.0001, max: 1, label: "End chance p" }) : 0,
        game: readGame(),
      };
    } catch (err) {
      setTourError(err.message);
      return;
    }
    const defs = STRATS.filter((def) => tour.selected.has(def.id));
    if (defs.length < 2) {
      setTourError("Pick at least two strategies in the roster.");
      return;
    }
    setTourError(null);
    currentGame = options.game;
    state.match.dirty = true;
    if (state.view === "match") renderMatch();

    const token = ++tour.runToken;
    tour.running = true;
    $("#t-run").textContent = "Stop";
    setProgress(0, (defs.length * (defs.length + 1)) / 2);
    const started = performance.now();
    let results = null;
    try {
      results = await Axl.runTournament(defs, options, {
        onProgress: (done, total) => {
          if (token === tour.runToken) setProgress(done, total);
        },
        isCancelled: () => token !== tour.runToken,
      });
    } catch (err) {
      setTourError(`The tournament could not run: ${err.message}`);
    }
    tour.running = false;
    $("#t-run").textContent = "Run tournament";
    $("#t-progress").hidden = true;
    if (!results) {
      if (token !== tour.runToken) setTourError("Stopped. The results below are from the previous run.");
      return;
    }
    results.elapsed = performance.now() - started;
    results.game = options.game;
    tour.results = results;
    renderResults();
  }

  // ---------------------------------------------------------------------------
  // Tournament: results
  // ---------------------------------------------------------------------------

  function renderResults() {
    const res = state.tour.results;
    const box = $("#tour-results");
    if (!res) {
      box.replaceChildren();
      return;
    }
    box.replaceChildren(renderSummary(res), renderRanking(res), renderHeatmap(res), renderComparison(res));
  }

  function renderSummary(res) {
    const top = res.ranking[0];
    const st = res.settings;
    const g = res.game;
    const length = st.probEnd ? `random length (p = ${st.probEnd})` : `${st.turns} turns`;
    return h(
      "div",
      { class: "summary" },
      h(
        "div",
        {},
        h("div", { class: "eyebrow", text: "Winner" }),
        h("div", { class: "winner" }, res.defs[top].name, h("span", { class: "score", text: `${fmt(res.medianScores[top], 3)} per turn` })),
      ),
      h("p", {
        class: "run-meta",
        text: `${res.defs.length} strategies · ${length} · ${plural(st.repetitions, "repetition")} · noise ${st.noise} · seed ${st.seed} · R ${g.r} S ${g.s} T ${g.t} P ${g.p} · ${(res.elapsed / 1000).toFixed(2)} s`,
      }),
    );
  }

  function rankingCsv(res) {
    const rows = [
      ["rank", "strategy", "library_class", "origin", "median_score_per_turn", "mean_score_per_turn", "min", "max", "median_wins", "cooperation_rate", "reported_rank"],
    ];
    res.ranking.forEach((idx, pos) => {
      const def = res.defs[idx];
      const scores = res.normalisedScores[idx];
      rows.push([
        pos + 1,
        def.name,
        def.libClass || "",
        originLines(def).join(" / "),
        res.medianScores[idx],
        res.meanScores[idx],
        Math.min(...scores),
        Math.max(...scores),
        res.medianWins[idx],
        res.cooperatingRating[idx],
        reportedRanks(def),
      ]);
    });
    return rows.map((row) => row.map((cell) => (/[",]/.test(String(cell)) ? `"${String(cell).replace(/"/g, '""')}"` : cell)).join(",")).join("\n");
  }

  function copyCsv(button, res, panel) {
    const text = rankingCsv(res);
    const done = (label) => {
      button.textContent = label;
      setTimeout(() => (button.textContent = "Copy as CSV"), 1600);
    };
    const fallback = () => {
      let area = $(".copy-area", panel);
      if (!area) {
        area = h("textarea", { class: "copy-area", readonly: true, "aria-label": "Ranking as CSV" });
        panel.append(area);
      }
      area.value = text;
      area.focus();
      area.select();
      done("Select and copy");
    };
    try {
      navigator.clipboard.writeText(text).then(() => done("Copied"), fallback);
    } catch (err) {
      fallback();
    }
  }

  function rangePlot(values, lo, hi) {
    const W = 120;
    const H = 14;
    const x = (v) => 3 + ((v - lo) / (hi - lo || 1)) * (W - 6);
    const med = Axl.median(values);
    return s(
      "svg",
      { class: "range", viewBox: `0 0 ${W} ${H}`, width: W, height: H, "aria-hidden": "true" },
      s("line", { class: "range-axis", x1: 3, x2: W - 3, y1: H / 2, y2: H / 2 }),
      s("line", { class: "range-line", x1: x(Math.min(...values)), x2: x(Math.max(...values)), y1: H / 2, y2: H / 2 }),
      values.map((v) => s("circle", { class: "range-dot", cx: x(v), cy: H / 2, r: 2 })),
      s("rect", { class: "range-med", x: x(med) - 1.5, y: 1, width: 3, height: H - 2, rx: 1 }),
    );
  }

  function renderRanking(res) {
    const all = res.normalisedScores.flat().filter(Number.isFinite);
    const lo = Math.floor(Math.min(...all) * 2) / 2;
    const hi = Math.ceil(Math.max(...all) * 2) / 2;
    const panel = h("section", { class: "panel", "aria-labelledby": "rank-title" });
    const copyButton = h("button", { type: "button", class: "ghost", text: "Copy as CSV", onclick: () => copyCsv(copyButton, res, panel) });
    const winsText = (w) => (Number.isInteger(w) ? String(w) : w.toFixed(1));
    const rows = res.ranking.map((idx, pos) => {
      const def = res.defs[idx];
      return h(
        "tr",
        { class: Math.floor(pos / 5) % 2 ? "band" : null },
        h("td", { class: "num pos", text: pos + 1 }),
        h(
          "td",
          {},
          h("span", { class: "name-cell" }, h("span", { class: "sname", text: def.name }), def.stochastic ? diceIcon() : null, h("span", { class: "origin", text: shortOrigin(def) })),
        ),
        h("td", { class: "num", text: fmt(res.medianScores[idx], 3) }),
        h("td", { title: res.normalisedScores[idx].map((v) => fmt(v, 3)).join(", ") }, rangePlot(res.normalisedScores[idx], lo, hi)),
        h("td", { class: "num", text: winsText(res.medianWins[idx]) }),
        h("td", { class: "num", text: pct(res.cooperatingRating[idx]) }),
        h("td", { class: "num", text: reportedRanks(def) || "–" }),
      );
    });
    panel.append(
      h(
        "div",
        { class: "panel-head" },
        h("h2", { id: "rank-title", text: "Ranking" }),
        h("p", { class: "hint", text: "Median score per turn over the repetitions, against every other strategy. Self-play is left out, as in the library." }),
        h("span", { style: "margin-left:auto" }, copyButton),
      ),
      h(
        "div",
        { class: "table-wrap" },
        h(
          "table",
          { class: "ranking" },
          h(
            "thead",
            {},
            h(
              "tr",
              {},
              h("th", { class: "num", text: "#" }),
              h("th", { text: "Strategy" }),
              h("th", { class: "num", text: "Score / turn" }),
              h("th", { text: `Spread ${fmt(lo, 1)}–${fmt(hi, 1)}` }),
              h("th", { class: "num", text: "Wins" }),
              h("th", { class: "num", text: "Cooperation" }),
              h("th", { class: "num", text: "Original rank" }),
            ),
          ),
          h("tbody", {}, rows),
        ),
      ),
    );
    return panel;
  }

  const HEAT_MODES = {
    payoff: {
      label: "Score per turn",
      value: (res, i, j) => res.payoffMatrix[i][j],
      describe: (v) => `${fmt(v, 3)} per turn`,
    },
    diff: {
      label: "Score gap",
      value: (res, i, j) => res.scoreDiff[i][j],
      describe: (v) => `${v >= 0 ? "+" : ""}${fmt(v, 3)} per turn over the column player`,
    },
    coop: {
      label: "Cooperation",
      value: (res, i, j) => res.coopRate[i][j],
      describe: (v) => `cooperates ${pct(v)} of the time`,
    },
  };

  function heatColour(mode, v, lo, hi) {
    if (!Number.isFinite(v)) return "var(--band)";
    if (mode === "payoff") return blend("--heat-lo", "--heat-hi", (v - lo) / (hi - lo || 1));
    if (mode === "coop") return v >= 0.5 ? blend("--sheet", "--coop", (v - 0.5) * 2) : blend("--sheet", "--defect", (0.5 - v) * 2);
    const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
    return v >= 0 ? blend("--sheet", "--pa", v / m) : blend("--sheet", "--pb", -v / m);
  }

  function renderHeatmap(res) {
    const mode = state.tour.heatMode;
    const spec = HEAT_MODES[mode];
    const order = res.ranking;
    const n = order.length;
    const cell = n > 30 ? 16 : n > 16 ? 19 : 24;
    const labelW = 170;
    const top = 22;
    const width = labelW + n * cell + 6;
    const height = top + n * cell + 6;
    const values = [];
    for (const i of order) for (const j of order) values.push(spec.value(res, i, j));
    const finite = values.filter(Number.isFinite);
    let lo = Math.min(...finite);
    let hi = Math.max(...finite);
    if (mode === "coop") {
      lo = 0;
      hi = 1;
    } else if (mode === "diff") {
      hi = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
      lo = -hi;
    }

    const svg = s("svg", { class: "heat", width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `${spec.label} for every pairing, ordered by rank` });
    order.forEach((idx, r) => {
      svg.append(
        s("text", { class: "rowlabel", x: labelW - 8, y: top + r * cell + cell / 2 + 4, "text-anchor": "end", text: `${r + 1}  ${res.defs[idx].name}` }),
        s("text", { x: labelW + r * cell + cell / 2, y: top - 8, "text-anchor": "middle", text: r + 1 }),
      );
    });
    order.forEach((row, r) => {
      order.forEach((col, c) => {
        const v = values[r * n + c];
        svg.append(
          s("rect", {
            class: "cell",
            x: labelW + c * cell,
            y: top + r * cell,
            width: cell - 1,
            height: cell - 1,
            rx: 1.5,
            style: `fill:${heatColour(mode, v, lo, hi)}`,
            dataset: { row, col },
          }),
        );
      });
    });
    svg.append(s("line", { class: "diag", x1: labelW, y1: top, x2: labelW + n * cell - 1, y2: top + n * cell - 1 }));

    svg.addEventListener("mousemove", (event) => {
      const target = event.target;
      if (!target.dataset || target.dataset.row == null) return hideTip();
      const i = Number(target.dataset.row);
      const j = Number(target.dataset.col);
      const v = spec.value(res, i, j);
      const other = res.payoffMatrix[j][i];
      showTip(
        event,
        h("strong", { text: `${res.defs[i].name} vs ${res.defs[j].name}` }),
        h("div", { text: `${res.defs[i].name} ${spec.describe(v)}` }),
        mode === "payoff" && i !== j ? h("div", { class: "mono", text: `opponent: ${fmt(other, 3)} per turn` }) : null,
        h("div", { class: "mono", text: "Click to watch this match" }),
      );
    });
    svg.addEventListener("mouseleave", hideTip);
    svg.addEventListener("click", (event) => {
      const target = event.target;
      if (!target.dataset || target.dataset.row == null) return;
      hideTip();
      openTournamentMatch(Number(target.dataset.row), Number(target.dataset.col));
    });

    const seg = h(
      "div",
      { class: "seg", role: "group", "aria-label": "Heatmap value" },
      Object.entries(HEAT_MODES).map(([key, item]) =>
        h("button", {
          type: "button",
          text: item.label,
          "aria-pressed": String(key === mode),
          onclick: () => {
            state.tour.heatMode = key;
            renderResults();
          },
        }),
      ),
    );
    const rampStyle =
      mode === "payoff"
        ? "background:linear-gradient(90deg,var(--heat-lo),var(--heat-hi))"
        : mode === "coop"
          ? "background:linear-gradient(90deg,var(--defect),var(--sheet),var(--coop))"
          : "background:linear-gradient(90deg,var(--pb),var(--sheet),var(--pa))";
    const scale = h(
      "div",
      { class: "scale" },
      h("span", { text: mode === "coop" ? "0%" : fmt(lo, 2) }),
      h("span", { class: "ramp", style: rampStyle }),
      h("span", { text: mode === "coop" ? "100%" : fmt(hi, 2) }),
    );
    return h(
      "section",
      { class: "panel", "aria-labelledby": "heat-title" },
      h("div", { class: "panel-head" }, h("h2", { id: "heat-title", text: "Every pairing" }), seg, scale),
      h("p", { class: "hint", style: "margin-bottom:10px", text: "Rows and columns follow the ranking; each cell is the row strategy against the column strategy, averaged over repetitions. Click any cell to watch that match." }),
      h("div", { class: "heat-wrap" }, svg),
    );
  }

  function renderComparison(res) {
    const mode = state.tour.compare;
    const pick = (def) => (mode === "a80" ? def.a80 && def.a80.rank : def.sp && def.sp.scoreRank);
    const entries = res.defs.map((def, i) => ({ def, i, reported: pick(def) })).filter((e) => e.reported);
    const seg = h(
      "div",
      { class: "seg", role: "group", "aria-label": "Compare with" },
      [
        ["a80", "Axelrod 1980"],
        ["sp", "Stewart & Plotkin 2012"],
      ].map(([key, label]) =>
        h("button", {
          type: "button",
          text: label,
          "aria-pressed": String(key === mode),
          onclick: () => {
            state.tour.compare = key;
            renderResults();
          },
        }),
      ),
    );
    const panel = h("section", { class: "panel", "aria-labelledby": "cmp-title" }, h("div", { class: "panel-head" }, h("h2", { id: "cmp-title", text: "Reported vs reproduced order" }), seg));
    if (entries.length < 2) {
      panel.append(h("p", { class: "hint", text: "Add at least two of these strategies to the roster to compare their order." }));
      return panel;
    }

    const overall = new Map(res.ranking.map((idx, pos) => [idx, pos]));
    const reported = [...entries].sort((p, q) => p.reported - q.reported);
    const reproduced = [...entries].sort((p, q) => overall.get(p.i) - overall.get(q.i));
    const leftPos = new Map(reported.map((e, pos) => [e.i, pos]));
    const rightPos = new Map(reproduced.map((e, pos) => [e.i, pos]));
    const k = entries.length;
    let d2 = 0;
    for (const e of entries) d2 += (leftPos.get(e.i) - rightPos.get(e.i)) ** 2;
    const rho = 1 - (6 * d2) / (k * (k * k - 1));

    const rowH = 22;
    const top = 30;
    const labelW = 200;
    const gap = 180;
    const width = labelW * 2 + gap;
    const height = top + k * rowH + 4;
    const xL = labelW;
    const xR = labelW + gap;
    const y = (pos) => top + pos * rowH + rowH / 2;
    const svg = s(
      "svg",
      { class: "slope", width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Reported order against the order in this run" },
      s("text", { class: "head", x: xL - 10, y: 14, "text-anchor": "end", text: mode === "a80" ? "AXELROD 1980B" : "STEWART & PLOTKIN 2012" }),
      s("text", { class: "head", x: xR + 10, y: 14, text: "THIS RUN (OVERALL RANK)" }),
    );
    for (const e of entries) {
      const l = leftPos.get(e.i);
      const r = rightPos.get(e.i);
      const cls = r < l ? "up" : r > l ? "down" : "same";
      svg.append(
        s("line", { class: `link ${cls}`, x1: xL, y1: y(l), x2: xR, y2: y(r) }),
        s("circle", { class: cls, cx: xL, cy: y(l), r: 2.6 }),
        s("circle", { class: cls, cx: xR, cy: y(r), r: 2.6 }),
        s("text", { class: "name", x: xL - 10, y: y(l) + 4, "text-anchor": "end", text: `${e.reported}. ${e.def.name}` }),
        s("text", { class: "name", x: xR + 10, y: y(r) + 4 }, `${r + 1}. ${e.def.name}`, s("tspan", { class: "runrank", text: `  (${overall.get(e.i) + 1})` })),
      );
    }
    const field = mode === "a80" ? "Axelrod's 63-entry field" : "Stewart & Plotkin's 19-strategy field";
    panel.append(
      h("p", { class: "stat-line", text: `Spearman's ρ = ${fmt(rho, 2)} across ${k} strategies` }),
      h("p", {
        class: "hint",
        style: "margin-bottom:10px",
        text: `Order among these ${k} strategies only. ${field} and match setup differed from this run, so ranks are expected to move. Teal lines rose, magenta lines fell.`,
      }),
      h("div", { class: "slope-wrap" }, svg),
    );
    return panel;
  }

  function openTournamentMatch(row, col) {
    const res = state.tour.results;
    const m = state.match;
    m.source = { results: res, row, col, rep: 0 };
    m.a = res.defs[row].id;
    m.b = res.defs[col].id;
    $("#m-a").value = m.a;
    $("#m-b").value = m.b;
    m.dirty = true;
    showView("match");
    window.scrollTo({ top: 0 });
  }

  // ---------------------------------------------------------------------------
  // Match: controls
  // ---------------------------------------------------------------------------

  function fillStrategySelect(select) {
    select.replaceChildren(
      ...GROUPS.map((group) =>
        h(
          "optgroup",
          { label: group.title },
          STRATS.filter((def) => def.group === group.id).map((def) => h("option", { value: def.id, text: optionLabel(def) })),
        ),
      ),
    );
  }

  function setMatchError(message) {
    const node = $("#m-error");
    node.textContent = message || "";
    node.hidden = !message;
  }

  function readMatchControls() {
    const m = state.match;
    m.a = $("#m-a").value;
    m.b = $("#m-b").value;
    m.turns = readNumber("#m-turns", { min: 1, max: 5000, integer: true, label: "Turns" });
    m.noise = readNumber("#m-noise", { min: 0, max: 1, label: "Noise" });
    m.seed = readNumber("#m-seed", { min: 0, max: 4294967295, integer: true, label: "Seed" });
  }

  function onMatchControlChange() {
    try {
      readMatchControls();
    } catch (err) {
      setMatchError(err.message);
      return;
    }
    state.match.source = null;
    renderMatch();
  }

  function bindMatchControls() {
    for (const id of ["#m-a", "#m-b", "#m-turns", "#m-noise", "#m-seed"]) $(id).addEventListener("change", onMatchControlChange);
    $("#match-form").addEventListener("submit", (event) => {
      event.preventDefault();
      onMatchControlChange();
    });
    $("#m-swap").addEventListener("click", () => {
      const a = $("#m-a").value;
      $("#m-a").value = $("#m-b").value;
      $("#m-b").value = a;
      onMatchControlChange();
    });
    $("#m-reseed").addEventListener("click", () => {
      $("#m-seed").value = Math.floor(Math.random() * 1e6);
      onMatchControlChange();
    });
    $("#m-play").addEventListener("click", () => (state.match.playing ? stopReplay() : startReplay()));
    $("#m-scrub").addEventListener("input", (event) => {
      stopReplay();
      setPlayhead(Number(event.target.value));
    });
    $("#m-speed").addEventListener("change", (event) => (state.match.speed = Number(event.target.value)));
    for (const button of document.querySelectorAll("#view-match .seg button")) {
      button.addEventListener("click", () => {
        state.match.chartMode = button.dataset.mode;
        for (const other of document.querySelectorAll("#view-match .seg button")) other.setAttribute("aria-pressed", String(other === button));
        renderChart();
      });
    }
  }

  // ---------------------------------------------------------------------------
  // Match: computing
  // ---------------------------------------------------------------------------

  function analyse(moves, game) {
    const { a, b } = moves;
    const n = a.length;
    const cumA = new Float64Array(n + 1);
    const cumB = new Float64Array(n + 1);
    const coopA = new Int32Array(n + 1);
    const coopB = new Int32Array(n + 1);
    const outcome = [0, 1, 2, 3].map(() => new Int32Array(n + 1));
    for (let t = 0; t < n; t++) {
      const pay = game.score(a[t], b[t]);
      cumA[t + 1] = cumA[t] + pay[0];
      cumB[t + 1] = cumB[t] + pay[1];
      coopA[t + 1] = coopA[t] + (a[t] === C ? 1 : 0);
      coopB[t + 1] = coopB[t] + (b[t] === C ? 1 : 0);
      const k = a[t] * 2 + b[t];
      for (let o = 0; o < 4; o++) outcome[o][t + 1] = outcome[o][t] + (o === k ? 1 : 0);
    }
    return { n, a, b, game, cumA, cumB, coopA, coopB, outcome };
  }

  function computeMatch() {
    const m = state.match;
    if (m.source) {
      const { results, row, col, rep } = m.source;
      return analyse(results.interaction(row, col, rep), results.game);
    }
    const defs = [Axl.strategy(m.a), Axl.strategy(m.b)];
    const moves = new Axl.Match(defs, { turns: m.turns, noise: m.noise, seed: m.seed, game: currentGame }).play();
    return analyse(moves, currentGame);
  }

  function renderMatch() {
    const m = state.match;
    if ($("#view-match").hidden) {
      m.dirty = true;
      return;
    }
    m.dirty = false;
    stopReplay();
    const g = m.source ? m.source.results.game : currentGame;
    $("#m-payoffs").textContent = `Payoffs R ${g.r}, S ${g.s}, T ${g.t}, P ${g.p}${m.source ? " (from the tournament)" : ", set under Tournament"}. The same seed plays the same moves as axelrod.Match(players, turns, noise, seed) in the Python library.`;
    try {
      m.analysis = computeMatch();
      setMatchError(null);
    } catch (err) {
      m.analysis = null;
      setMatchError(`This match cannot be played: ${err.message}`);
      for (const id of ["#m-score", "#m-tape", "#m-chart", "#m-sweep"]) $(id).replaceChildren();
      renderNotes();
      return;
    }
    m.playhead = null;
    renderBanner();
    renderScoreboard();
    renderTape();
    renderChart();
    renderReplayControls();
    renderNotes();
    renderSweep();
  }

  // ---------------------------------------------------------------------------
  // Match: banner, scoreboard, notes
  // ---------------------------------------------------------------------------

  function renderBanner() {
    const banner = $("#m-banner");
    const src = state.match.source;
    if (!src) {
      banner.hidden = true;
      banner.replaceChildren();
      return;
    }
    const reps = src.results.settings.repetitions;
    const select = h(
      "select",
      {
        id: "m-rep",
        "aria-label": "Repetition",
        onchange: (event) => {
          src.rep = Number(event.target.value);
          renderMatch();
        },
      },
      Array.from({ length: reps }, (_, r) => h("option", { value: r, text: r + 1, selected: r === src.rep })),
    );
    banner.replaceChildren(
      h("strong", { text: "From the tournament" }),
      h("span", {}, "Repetition ", select, ` of ${reps} · ${plural(state.match.analysis.n, "turn")}`),
      h("button", { type: "button", class: "ghost", text: "Back to results", onclick: () => showView("tournament") }),
      h("span", { class: "hint", text: "Changing a setting above plays a fresh match instead." }),
    );
    banner.hidden = false;
  }

  function visibleTurns() {
    const m = state.match;
    return m.playhead == null ? m.analysis.n : m.playhead;
  }

  function renderScoreboard() {
    const an = state.match.analysis;
    const t = visibleTurns();
    const defA = Axl.strategy(state.match.a);
    const defB = Axl.strategy(state.match.b);
    const sa = an.cumA[t];
    const sb = an.cumB[t];
    const card = (def, side, total, coops, verdict) =>
      h(
        "div",
        { class: `score-card ${side}` },
        h("div", { class: "who" }, h("span", { class: `swatch p${side}` }), h("span", { text: def.name })),
        h("div", { class: "total", text: number(total) }),
        h("div", { class: "meta", text: `${t ? fmt(total / t, 3) : "–"} per turn · cooperates ${t ? pct(coops / t) : "–"}` }),
        verdict ? h("div", { class: "verdict", text: verdict }) : null,
      );
    let verdictA = null;
    let verdictB = null;
    if (t) {
      if (sa > sb) verdictA = `Ahead by ${number(sa - sb)}`;
      else if (sb > sa) verdictB = `Ahead by ${number(sb - sa)}`;
      else verdictA = "Level";
    }
    $("#m-score").replaceChildren(card(defA, "a", sa, an.coopA[t], verdictA), card(defB, "b", sb, an.coopB[t], verdictB), outcomeMatrix(an, t));
  }

  // The four outcomes as a payoff matrix: A's move on rows, B's on columns.
  function outcomeMatrix(an, t) {
    const g = an.game;
    const counts = [0, 1, 2, 3].map((k) => an.outcome[k][t]);
    const max = Math.max(1, ...counts);
    const pays = [
      [g.r, g.r],
      [g.s, g.t],
      [g.t, g.s],
      [g.p, g.p],
    ];
    const glyph = (move) => h("span", { class: `cell-glyph ${move === C ? "c" : "d"}`, text: moveName(move) });
    const box = (k) =>
      h(
        "div",
        { class: "cellbox", style: `background:${blend("--sheet", "--accent", (0.32 * counts[k]) / max)}`, title: `${counts[k]} of ${t} turns` },
        h("span", { class: "count", text: counts[k] }),
        h("span", { class: "pay", text: `${pays[k][0]} / ${pays[k][1]}` }),
      );
    return h(
      "div",
      { class: "outcomes", role: "table", "aria-label": "Outcome counts" },
      h("span", { class: "head", text: "" }),
      h("span", { class: "head" }, "B ", glyph(0)),
      h("span", { class: "head" }, "B ", glyph(1)),
      h("span", { class: "head rowhead" }, "A ", glyph(0)),
      box(0),
      box(1),
      h("span", { class: "head rowhead" }, "A ", glyph(1)),
      box(2),
      box(3),
    );
  }

  function noteCard(def, side) {
    const chips = [h("span", { class: "chip" }, def.stochastic ? diceIcon() : null, def.stochastic ? "Stochastic" : "Deterministic"), h("span", { class: "chip", text: memoryText(def) })];
    return h(
      "article",
      { class: "panel note" },
      h("div", { class: "note-head" }, h("span", { class: `swatch p${side}` }), h("h3", { text: def.name }), h("div", { class: "chips" }, chips)),
      h("p", { class: "origin-line", text: originLines(def).join(" · ") }),
      h("p", { text: def.description }),
      h("p", { class: "lib" }, def.libClass ? ["Library class ", h("code", { text: `axelrod.${def.libClass}` })] : `Not in the Python library. Source: ${def.source}.`),
    );
  }

  function renderNotes() {
    const m = state.match;
    $("#m-notes").replaceChildren(noteCard(Axl.strategy(m.a), "a"), noteCard(Axl.strategy(m.b), "b"));
  }

  // ---------------------------------------------------------------------------
  // Match: move tape and replay
  // ---------------------------------------------------------------------------

  function renderTape() {
    const an = state.match.analysis;
    const tape = $("#m-tape");
    const width = tape.clientWidth || 800;
    const label = 16;
    const gap = 2;
    // Rows of 50, 40, 25, 20 or 10 turns, whichever is longest with cells of
    // at least 12px; cells then grow to fill the row, up to 22px.
    const cellFor = (count) => Math.floor((width - label - gap) / count) - gap;
    const perRow = [50, 40, 25, 20, 10].find((count) => cellFor(count) >= 12) || 10;
    const cell = Math.max(7, Math.min(22, cellFor(perRow)));
    tape.style.setProperty("--per-row", perRow);
    tape.style.setProperty("--cell", `${cell}px`);
    tape.classList.toggle("tiny", cell < 13);

    const cellsA = [];
    const cellsB = [];
    const frag = document.createDocumentFragment();
    for (let start = 0; start < an.n; start += perRow) {
      const block = h("div", { class: "tblock" }, h("span"));
      const end = Math.min(an.n, start + perRow);
      for (let t = start; t < start + perRow; t++) {
        const turn = t + 1;
        block.append(h("span", { class: "tick", text: turn <= an.n && (turn % 10 === 0 || t === start) ? turn : "" }));
      }
      block.append(h("span", { class: "lbl a", text: "A" }));
      for (let t = start; t < end; t++) {
        const cellNode = h("span", { class: `m ${an.a[t] === C ? "c" : "d"}`, text: moveName(an.a[t]), dataset: { t } });
        cellsA.push(cellNode);
        block.append(cellNode);
      }
      for (let t = end; t < start + perRow; t++) block.append(h("span"));
      block.append(h("span", { class: "lbl b", text: "B" }));
      for (let t = start; t < end; t++) {
        const cellNode = h("span", { class: `m ${an.b[t] === C ? "c" : "d"}`, text: moveName(an.b[t]), dataset: { t } });
        cellsB.push(cellNode);
        block.append(cellNode);
      }
      frag.append(block);
    }
    tape.replaceChildren(frag);
    tape.setAttribute("aria-label", `Moves for ${an.n} turns`);
    state.match.cells = { a: cellsA, b: cellsB, perRow, width };
  }

  function bindTapeHover() {
    const tape = $("#m-tape");
    tape.addEventListener("mousemove", (event) => {
      const target = event.target;
      if (!target.classList || !target.classList.contains("m")) return hideTip();
      const an = state.match.analysis;
      const t = Number(target.dataset.t);
      const pay = an.game.score(an.a[t], an.b[t]);
      showTip(
        event,
        h("strong", { text: `Turn ${t + 1}` }),
        h("div", { class: "mono", text: `A ${moveName(an.a[t])} +${pay[0]}   B ${moveName(an.b[t])} +${pay[1]}` }),
        h("div", { class: "mono", text: `Totals A ${number(an.cumA[t + 1])} · B ${number(an.cumB[t + 1])}` }),
      );
    });
    tape.addEventListener("mouseleave", hideTip);
  }

  function setPlayhead(t) {
    const m = state.match;
    const an = m.analysis;
    if (!an || !m.cells) return;
    const prev = m.playhead == null ? an.n : m.playhead;
    const next = t == null ? an.n : Math.max(0, Math.min(an.n, t));
    const { a, b } = m.cells;
    for (let i = Math.min(prev, next); i < Math.max(prev, next); i++) {
      a[i].classList.toggle("future", i >= next);
      b[i].classList.toggle("future", i >= next);
    }
    if (prev > 0 && prev <= an.n) {
      a[prev - 1].classList.remove("now");
      b[prev - 1].classList.remove("now");
    }
    m.playhead = t == null ? null : next;
    if (m.playhead != null && next > 0 && next < an.n) {
      a[next - 1].classList.add("now");
      b[next - 1].classList.add("now");
    }
    renderScoreboard();
    updateChartPlayhead();
    renderReplayControls();
  }

  function renderReplayControls() {
    const m = state.match;
    const an = m.analysis;
    if (!an) return;
    const t = visibleTurns();
    const scrub = $("#m-scrub");
    scrub.max = an.n;
    scrub.value = t;
    $("#m-turnlabel").textContent = `Turn ${t} / ${an.n}`;
    const playing = m.playing;
    const icon = playing
      ? s("svg", { viewBox: "0 0 12 12", "aria-hidden": "true" }, s("rect", { x: 2, y: 1.5, width: 3, height: 9, fill: "currentColor" }), s("rect", { x: 7, y: 1.5, width: 3, height: 9, fill: "currentColor" }))
      : s("svg", { viewBox: "0 0 12 12", "aria-hidden": "true" }, s("path", { d: "M3 1.5 L10.5 6 L3 10.5 Z", fill: "currentColor" }));
    $("#m-play").replaceChildren(icon, playing ? "Pause" : t >= an.n ? "Replay" : "Play");
  }

  function startReplay() {
    const m = state.match;
    if (!m.analysis) return;
    if (m.playhead == null || m.playhead >= m.analysis.n) setPlayhead(0);
    m.playing = true;
    m.lastFrame = performance.now();
    m.carry = 0;
    renderReplayControls();
    requestAnimationFrame(stepReplay);
  }

  function stepReplay(now) {
    const m = state.match;
    if (!m.playing) return;
    // Cap the step so a tab that was in the background does not jump ahead.
    m.carry += (Math.min(250, now - m.lastFrame) * m.speed) / 1000;
    m.lastFrame = now;
    const steps = Math.floor(m.carry);
    if (steps > 0) {
      m.carry -= steps;
      const next = Math.min(m.analysis.n, m.playhead + steps);
      if (next >= m.analysis.n) {
        m.playing = false;
        setPlayhead(null);
        return;
      }
      setPlayhead(next);
    }
    requestAnimationFrame(stepReplay);
  }

  function stopReplay() {
    const m = state.match;
    if (!m.playing) return;
    m.playing = false;
    renderReplayControls();
  }

  // ---------------------------------------------------------------------------
  // Match: chart
  // ---------------------------------------------------------------------------

  function rolling(prefix, window) {
    const out = new Float64Array(prefix.length);
    out[0] = NaN;
    for (let t = 1; t < prefix.length; t++) {
      const from = Math.max(0, t - window);
      out[t] = (prefix[t] - prefix[from]) / (t - from);
    }
    return out;
  }

  function renderChart() {
    const m = state.match;
    const an = m.analysis;
    const wrap = $("#m-chart");
    if (!an) return wrap.replaceChildren();
    const mode = m.chartMode;
    const W = Math.max(300, wrap.clientWidth || 800);
    const H = 250;
    const M = { l: 46, r: 78, t: 14, b: 30 };
    const n = an.n;
    const g = an.game;
    const x = (t) => M.l + (n ? t / n : 0) * (W - M.l - M.r);

    let series;
    let yMin = 0;
    let yMax;
    let yFormat = (v) => number(v);
    const refs = [];
    if (mode === "cumulative") {
      series = [
        { cls: "a", values: an.cumA },
        { cls: "b", values: an.cumB },
      ];
      yMax = Math.max(an.cumA[n], an.cumB[n], g.r * n, 1);
      refs.push({ slope: g.r, text: `all C · ${g.r}/turn` }, { slope: g.p, text: `all D · ${g.p}/turn` });
    } else if (mode === "difference") {
      const diff = Float64Array.from(an.cumA, (v, i) => v - an.cumB[i]);
      series = [{ cls: "diff", values: diff }];
      let extent = 5;
      for (const v of diff) extent = Math.max(extent, Math.abs(v));
      yMax = extent * 1.08;
      yMin = -yMax;
    } else {
      series = [
        { cls: "a", values: rolling(an.coopA, 10) },
        { cls: "b", values: rolling(an.coopB, 10) },
      ];
      yMax = 1;
      yFormat = pct;
    }
    const y = (v) => M.t + (1 - (v - yMin) / (yMax - yMin)) * (H - M.t - M.b);
    const path = (values) => {
      let d = "";
      for (let t = 0; t <= n; t++) {
        const v = values[t];
        if (!Number.isFinite(v)) continue;
        d += `${d ? "L" : "M"}${x(t).toFixed(1)} ${y(v).toFixed(1)}`;
      }
      return d;
    };

    const svg = s("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": "Match chart" });
    const clipW = x(visibleTurns()) - M.l + 2;
    svg.append(s("defs", {}, s("clipPath", { id: "m-clip" }, s("rect", { id: "m-clip-rect", x: M.l - 2, y: 0, width: Math.max(0, clipW), height: H }))));

    for (const tick of niceTicks(yMin, yMax, 5)) {
      svg.append(
        s("line", { class: tick === 0 && mode === "difference" ? "zero" : "grid", x1: M.l, x2: W - M.r, y1: y(tick), y2: y(tick) }),
        s("text", { x: M.l - 8, y: y(tick) + 3.5, "text-anchor": "end", text: yFormat(tick) }),
      );
    }
    for (const tick of niceTicks(0, n, Math.max(3, Math.floor((W - M.l - M.r) / 70)))) {
      if (!Number.isInteger(tick)) continue;
      svg.append(s("text", { x: x(tick), y: H - M.b + 16, "text-anchor": "middle", text: tick }));
    }
    svg.append(s("text", { x: W - M.r, y: H - 4, "text-anchor": "end", text: "turn" }));

    // Reference lines are labelled inside the plot, leaving the right margin
    // to the players' end labels.
    for (const ref of refs) {
      svg.append(
        s("line", { class: "ref", x1: x(0), y1: y(0), x2: x(n), y2: y(ref.slope * n) }),
        s("text", { x: x(n) - 4, y: y(ref.slope * n) - 6, "text-anchor": "end", text: ref.text }),
      );
    }

    const plot = s("g", { "clip-path": "url(#m-clip)" });
    if (mode === "difference") {
      const d = path(series[0].values);
      const zeroY = y(0);
      const area = `${d}L${x(n).toFixed(1)} ${zeroY.toFixed(1)}L${x(0).toFixed(1)} ${zeroY.toFixed(1)}Z`;
      svg.append(
        s(
          "defs",
          {},
          s("clipPath", { id: "m-above" }, s("rect", { x: 0, y: 0, width: W, height: zeroY })),
          s("clipPath", { id: "m-below" }, s("rect", { x: 0, y: zeroY, width: W, height: H - zeroY })),
        ),
      );
      plot.append(
        s("path", { class: "area-a", d: area, "clip-path": "url(#m-above)" }),
        s("path", { class: "area-b", d: area, "clip-path": "url(#m-below)" }),
        s("path", { class: "line-diff", d }),
      );
      svg.append(
        s("text", { class: "label-a", x: M.l + 6, y: M.t + 12, text: "A ahead" }),
        s("text", { class: "label-b", x: M.l + 6, y: H - M.b - 6, text: "B ahead" }),
      );
    } else {
      for (const line of series) plot.append(s("path", { class: `line-${line.cls}`, d: path(line.values) }));
    }
    svg.append(plot);

    const labels = s("g", { id: "m-end-labels" });
    svg.append(labels);
    svg.append(s("line", { id: "m-playhead", class: "playhead", x1: 0, x2: 0, y1: M.t, y2: H - M.b, visibility: "hidden" }));
    const guide = s("line", { class: "guide", x1: 0, x2: 0, y1: M.t, y2: H - M.b, visibility: "hidden" });
    svg.append(guide);
    const hit = s("rect", { class: "hit", x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b });
    svg.append(hit);

    hit.addEventListener("mousemove", (event) => {
      const box = svg.getBoundingClientRect();
      const px = ((event.clientX - box.left) / box.width) * W;
      const t = Math.max(1, Math.min(n, Math.round(((px - M.l) / (W - M.l - M.r)) * n)));
      guide.setAttribute("x1", x(t));
      guide.setAttribute("x2", x(t));
      guide.setAttribute("visibility", "visible");
      const pay = g.score(an.a[t - 1], an.b[t - 1]);
      const lines = [h("strong", { text: `Turn ${t}` }), h("div", { class: "mono", text: `A ${moveName(an.a[t - 1])} +${pay[0]}   B ${moveName(an.b[t - 1])} +${pay[1]}` })];
      if (mode === "cumulative") lines.push(h("div", { class: "mono", text: `Totals A ${number(an.cumA[t])} · B ${number(an.cumB[t])}` }));
      else if (mode === "difference") lines.push(h("div", { class: "mono", text: `Gap ${number(an.cumA[t] - an.cumB[t])} (A minus B)` }));
      else lines.push(h("div", { class: "mono", text: `Last 10: A ${pct(series[0].values[t])} · B ${pct(series[1].values[t])}` }));
      showTip(event, lines);
    });
    hit.addEventListener("mouseleave", () => {
      guide.setAttribute("visibility", "hidden");
      hideTip();
    });

    wrap.replaceChildren(svg);
    m.chart = { svg, x, y, series, mode, M, W, H };
    updateChartPlayhead();
  }

  function updateChartPlayhead() {
    const m = state.match;
    const chart = m.chart;
    if (!chart || !m.analysis) return;
    const t = visibleTurns();
    const clip = chart.svg.querySelector("#m-clip-rect");
    if (clip) clip.setAttribute("width", Math.max(0, chart.x(t) - chart.M.l + 2));
    const head = chart.svg.querySelector("#m-playhead");
    const showHead = m.playhead != null && t < m.analysis.n;
    head.setAttribute("visibility", showHead ? "visible" : "hidden");
    head.setAttribute("x1", chart.x(t));
    head.setAttribute("x2", chart.x(t));

    // End-of-line labels at the visible turn, nudged apart when they collide.
    const labels = chart.svg.querySelector("#m-end-labels");
    labels.replaceChildren();
    if (chart.mode === "difference") return;
    const items = chart.series.map((line) => ({ line, v: line.values[t] })).filter((item) => Number.isFinite(item.v));
    const ys = items.map((item) => chart.y(item.v));
    if (ys.length === 2 && Math.abs(ys[0] - ys[1]) < 12) {
      const mid = (ys[0] + ys[1]) / 2;
      const sign = ys[0] <= ys[1] ? -1 : 1;
      ys[0] = mid + sign * 6;
      ys[1] = mid - sign * 6;
    }
    items.forEach((item, k) => {
      const text = chart.mode === "cumulative" ? number(item.v) : pct(item.v);
      labels.append(s("text", { class: `label-${item.line.cls}`, x: chart.x(t) + 6, y: ys[k] + 3.5, text: `${item.line.cls.toUpperCase()} ${text}` }));
    });
  }

  // ---------------------------------------------------------------------------
  // Match: variation across seeds (or across tournament repetitions)
  // ---------------------------------------------------------------------------

  function renderSweep() {
    const m = state.match;
    const box = $("#m-sweep");
    clearTimeout(m.sweepTimer);
    if (m.source) return renderRepetitions(box);
    const defs = [Axl.strategy(m.a), Axl.strategy(m.b)];
    if (!defs[0].stochastic && !defs[1].stochastic && !m.noise) {
      box.replaceChildren(
        h("div", { class: "panel-head" }, h("h2", { id: "sweep-title", text: "Across seeds" })),
        h("p", { class: "hint", text: "Both strategies are deterministic and there is no noise, so every seed plays this exact match." }),
      );
      return;
    }
    box.replaceChildren(h("div", { class: "panel-head" }, h("h2", { id: "sweep-title", text: "Across seeds" })), h("p", { class: "hint", text: "Playing 200 seeds…" }));
    const settings = { a: m.a, b: m.b, turns: m.turns, noise: m.noise, seed: m.seed, game: currentGame };
    m.sweepTimer = setTimeout(() => {
      const count = 200;
      const perTurnA = [];
      const perTurnB = [];
      let winsA = 0;
      let winsB = 0;
      for (let k = 0; k < count; k++) {
        const moves = new Axl.Match(defs, { turns: settings.turns, noise: settings.noise, seed: (settings.seed + k) >>> 0, game: settings.game }).play();
        const [sa, sb] = Axl.finalScores(moves.a, moves.b, settings.game);
        perTurnA.push(sa / settings.turns);
        perTurnB.push(sb / settings.turns);
        if (sa > sb) winsA++;
        else if (sb > sa) winsB++;
      }
      const stillCurrent = state.match.a === settings.a && state.match.b === settings.b && state.match.turns === settings.turns && state.match.noise === settings.noise && state.match.seed === settings.seed && !state.match.source;
      if (!stillCurrent) return;
      const last = (settings.seed + count - 1) >>> 0;
      box.replaceChildren(
        h("div", { class: "panel-head" }, h("h2", { id: "sweep-title", text: "Across seeds" }), h("p", { class: "hint", text: `The same pairing with seeds ${settings.seed}–${last}.` })),
        sweepSummary(perTurnA, perTurnB, winsA, winsB, count),
      );
    }, 30);
  }

  function quantile(sorted, q) {
    const pos = (sorted.length - 1) * q;
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }

  function sweepSummary(perTurnA, perTurnB, winsA, winsB, count) {
    const draws = count - winsA - winsB;
    const share = (k) => `${(100 * k) / count}%`;
    const winbar = h(
      "div",
      { class: "winbar", role: "img", "aria-label": `A wins ${winsA}, draws ${draws}, B wins ${winsB} of ${count}` },
      winsA ? h("div", { class: "wa", style: `width:${share(winsA)}`, text: `A ${Math.round((100 * winsA) / count)}%` }) : null,
      draws ? h("div", { class: "wd", style: `width:${share(draws)}`, text: `draw ${Math.round((100 * draws) / count)}%` }) : null,
      winsB ? h("div", { class: "wb", style: `width:${share(winsB)}`, text: `B ${Math.round((100 * winsB) / count)}%` }) : null,
    );
    const stat = (values) => {
      const sorted = [...values].sort((p, q) => p - q);
      return [fmt(Axl.mean(values), 3), `${fmt(quantile(sorted, 0.05), 2)}–${fmt(quantile(sorted, 0.95), 2)}`];
    };
    const [meanA, bandA] = stat(perTurnA);
    const [meanB, bandB] = stat(perTurnB);
    const stats = h(
      "div",
      { class: "sweep-stats" },
      h("span", { class: "k", text: "" }),
      h("span", { class: "k", text: "Mean / turn" }),
      h("span", { class: "k", text: "Middle 90%" }),
      h("span", { class: "player-label" }, h("span", { class: "swatch pa" }), "A"),
      h("span", { text: meanA }),
      h("span", { text: bandA }),
      h("span", { class: "player-label" }, h("span", { class: "swatch pb" }), "B"),
      h("span", { text: meanB }),
      h("span", { text: bandB }),
    );
    return h("div", { class: "sweep-grid" }, h("div", {}, h("div", { class: "eyebrow", style: "margin-bottom:6px", text: "Match winner" }), winbar, stats), gapHistogram(perTurnA.map((v, i) => v - perTurnB[i])));
  }

  function gapHistogram(gaps) {
    const W = 420;
    const H = 96;
    const M = { l: 8, r: 8, t: 18, b: 20 };
    let lo = Math.min(...gaps);
    let hi = Math.max(...gaps);
    if (hi - lo < 0.2) {
      lo -= 0.1;
      hi += 0.1;
    }
    const bins = 24;
    const counts = new Array(bins).fill(0);
    for (const v of gaps) counts[Math.min(bins - 1, Math.floor(((v - lo) / (hi - lo)) * bins))]++;
    const max = Math.max(...counts);
    const bw = (W - M.l - M.r) / bins;
    const svg = s("svg", { class: "hist", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Distribution of the score gap per turn" });
    counts.forEach((c, k) => {
      if (!c) return;
      const mid = lo + ((k + 0.5) / bins) * (hi - lo);
      const bh = (c / max) * (H - M.t - M.b);
      svg.append(s("rect", { class: Math.abs(mid) < 1e-9 ? "bar-0" : mid > 0 ? "bar-a" : "bar-b", x: M.l + k * bw + 0.5, y: H - M.b - bh, width: Math.max(1, bw - 1), height: bh }));
    });
    svg.append(
      s("text", { x: M.l, y: H - 5, text: fmt(lo, 2) }),
      s("text", { x: W - M.r, y: H - 5, "text-anchor": "end", text: fmt(hi, 2) }),
      s("text", { x: M.l, y: 11, text: "Score gap per turn, A minus B" }),
    );
    return h("div", {}, svg);
  }

  function renderRepetitions(box) {
    const { results, row, col, rep } = state.match.source;
    const reps = results.settings.repetitions;
    const rows = [];
    for (let r = 0; r < reps; r++) {
      const moves = results.interaction(row, col, r);
      const [sa, sb] = Axl.finalScores(moves.a, moves.b, results.game);
      const len = moves.a.length;
      rows.push(
        h(
          "tr",
          { class: r === rep ? "current" : null },
          h("td", { text: r + 1 }),
          h("td", { text: len }),
          h("td", { text: fmt(sa / len, 3) }),
          h("td", { text: fmt(sb / len, 3) }),
          h("td", { text: sa > sb ? "A" : sb > sa ? "B" : "draw" }),
        ),
      );
    }
    box.replaceChildren(
      h("div", { class: "panel-head" }, h("h2", { id: "sweep-title", text: "Across repetitions" }), h("p", { class: "hint", text: "Every repetition of this pairing in the tournament run." })),
      h(
        "div",
        { class: "table-wrap" },
        h(
          "table",
          { class: "reps-table" },
          h("thead", {}, h("tr", {}, ["Rep", "Turns", "A / turn", "B / turn", "Winner"].map((label) => h("th", { text: label })))),
          h("tbody", {}, rows),
        ),
      ),
    );
  }

  // ---------------------------------------------------------------------------
  // Strategies view
  // ---------------------------------------------------------------------------

  function strategyCard(def) {
    const play = (side) => () => {
      $(side === "a" ? "#m-a" : "#m-b").value = def.id;
      onMatchControlChange();
      showView("match");
      window.scrollTo({ top: 0 });
    };
    return h(
      "article",
      { class: "panel scard" },
      h("div", { class: "top" }, h("h3", { text: def.name }), def.a80 ? h("span", { class: "rankno", text: `${ordinal(def.a80.rank)} in 1980` }) : null),
      originLines(def).map((line) => h("p", { class: "origin-line", text: line })),
      h("div", { class: "chips" }, h("span", { class: "chip" }, def.stochastic ? diceIcon() : null, def.stochastic ? "Stochastic" : "Deterministic"), h("span", { class: "chip", text: memoryText(def) })),
      h("p", { text: def.description }),
      h("p", { class: "lib" }, def.libClass ? ["Library class ", h("code", { text: `axelrod.${def.libClass}` })] : `Not in the Python library. Source: ${def.source}.`),
      h(
        "div",
        { class: "actions" },
        h("button", { type: "button", class: "ghost", text: "Watch as player A", onclick: play("a") }),
        h("button", { type: "button", class: "ghost", text: "Watch as player B", onclick: play("b") }),
      ),
    );
  }

  function renderStrategies() {
    const query = $("#s-search").value.trim().toLowerCase();
    const matches = (def) => !query || [def.name, def.libClass, def.description, ...originLines(def)].join(" ").toLowerCase().includes(query);
    const list = $("#strat-list");
    list.replaceChildren();
    let shown = 0;
    for (const group of GROUPS) {
      const members = STRATS.filter((def) => def.group === group.id && matches(def));
      if (!members.length) continue;
      shown += members.length;
      // Strategies listed under another group that also belong to this one.
      const shared = STRATS.filter((def) => def.alsoIn.includes(group.id) && matches(def)).map((def) => def.name);
      const names = shared.length > 1 ? `${shared.slice(0, -1).join(", ")} and ${shared[shared.length - 1]}` : shared[0];
      const extra = shared.length ? ` ${names}, listed under another group, also ${shared.length > 1 ? "belong" : "belongs"} here.` : "";
      list.append(h("div", { class: "sgroup" }, h("h2", { text: group.title }), h("p", { text: group.note + extra })), ...members.map(strategyCard));
    }
    $("#s-count").textContent = query ? plural(shown, "match", "matches") : `${STRATS.length} strategies`;
    if (!shown) list.append(h("p", { class: "hint", text: "No strategy matches that search." }));
  }

  // ---------------------------------------------------------------------------
  // Boot
  // ---------------------------------------------------------------------------

  function bindTournamentControls() {
    $("#tour-form").addEventListener("submit", (event) => {
      event.preventDefault();
      runTournament();
    });
    $("#t-reps").addEventListener("input", updateEstimate);
    $("#t-probend").addEventListener("focus", () => ($("#t-length-prob").checked = true));
    for (const id of ["#t-r", "#t-s", "#t-t", "#t-p"]) {
      $(id).addEventListener("change", () => {
        try {
          currentGame = readGame();
          setTourError(null);
        } catch (err) {
          setTourError(err.message);
          return;
        }
        state.match.dirty = true;
        if (state.view === "match" && !state.match.source) renderMatch();
      });
    }
  }

  function watchResize() {
    let lastWidth = 0;
    const observer = new ResizeObserver(() => {
      const width = $("#m-tape").clientWidth;
      if (!width || width === lastWidth || !state.match.analysis || state.view !== "match") return;
      lastWidth = width;
      const t = state.match.playhead;
      renderTape();
      renderChart();
      if (t != null) {
        state.match.playhead = null;
        setPlayhead(t);
      }
    });
    observer.observe($("#m-tape"));
  }

  function boot() {
    fillStrategySelect($("#m-a"));
    fillStrategySelect($("#m-b"));
    $("#m-a").value = state.match.a;
    $("#m-b").value = state.match.b;
    renderPresets();
    renderRoster();
    bindTabs();
    bindTournamentControls();
    bindMatchControls();
    bindTapeHover();
    $("#s-search").addEventListener("input", renderStrategies);
    renderStrategies();
    watchResize();
    showView(location.hash.slice(1) || "tournament", { updateHash: false });
    runTournament();
  }

  boot();
})();
