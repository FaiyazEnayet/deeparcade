import { DeepArcadeWasmArena } from "./narcade_wasm.js";

const ACTION_LABELS = ["Straight", "Left", "Right"];
const HEADING_DELTAS = [
  [-1, 0], // up
  [0, 1],  // right
  [1, 0],  // down
  [0, -1], // left
];

const DEFAULT_MAZE_12 = [
  [3, 3], [3, 4], [3, 5],
  [8, 6], [8, 7], [8, 8],
  [5, 2], [6, 2],
  [5, 9], [6, 9],
];

const els = {
  statusBadge: document.getElementById("statusBadge"),
  errorBanner: document.getElementById("errorBanner"),
  canvas: document.getElementById("boardCanvas"),
  statScore: document.getElementById("statScore"),
  statSteps: document.getElementById("statSteps"),
  statLatency: document.getElementById("statLatency"),
  statState: document.getElementById("statState"),
  btnPlay: document.getElementById("btnPlay"),
  btnPause: document.getElementById("btnPause"),
  btnStep: document.getElementById("btnStep"),
  btnReset: document.getElementById("btnReset"),
  btnMaze: document.getElementById("btnMaze"),
  agentSelect: document.getElementById("agentSelect"),
  agentNote: document.getElementById("agentNote"),
  simRange: document.getElementById("simRange"),
  simVal: document.getElementById("simVal"),
  cRange: document.getElementById("cRange"),
  cVal: document.getElementById("cVal"),
  seedInput: document.getElementById("seedInput"),
  dqnFile: document.getElementById("dqnFile"),
  vizTitle: document.getElementById("vizTitle"),
  visitBars: document.getElementById("visitBars"),
};

const ctx = els.canvas.getContext("2d");

let arena = null;
let lastSnap = null;
let timerId = null;
let mazeEnabled = false;
let searchCounter = 0;

function showError(message) {
  els.errorBanner.textContent = message;
  els.errorBanner.classList.add("visible");
}

function clearError() {
  els.errorBanner.textContent = "";
  els.errorBanner.classList.remove("visible");
}

function setControlsEnabled(enabled) {
  els.btnPlay.disabled = !enabled || timerId !== null;
  els.btnPause.disabled = !enabled || timerId === null;
  els.btnStep.disabled = !enabled;
  els.btnReset.disabled = !enabled;
  els.btnMaze.disabled = !enabled;
}

function renderBars(snap) {
  els.visitBars.innerHTML = "";
  const mode = els.agentSelect.value;

  if (mode === "dqn" && snap?.dqn?.valid) {
    els.vizTitle.textContent = "DQN Q-Value Logits";
    const logits = snap.dqn.logits;
    const minVal = Math.min(...logits);
    const maxVal = Math.max(...logits);
    const span = Math.max(maxVal - minVal, 1e-6);

    for (let a = 0; a < 3; a += 1) {
      const pct = ((logits[a] - minVal) / span) * 100;
      const item = document.createElement("div");
      item.className = "bar-item" + (snap.dqn.action === a ? " chosen" : "");
      item.innerHTML =
        `<div class="bar-head"><span>${ACTION_LABELS[a]}</span>` +
        `<span>Q=${logits[a].toFixed(3)}</span></div>` +
        `<div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>`;
      els.visitBars.appendChild(item);
    }
    return;
  }

  els.vizTitle.textContent = "Move Visit Counts (MCTS)";
  const mcts = snap?.mcts;
  const total = mcts ? Math.max(mcts.completed, 1) : 1;

  for (let a = 0; a < 3; a += 1) {
    const child = mcts?.children?.find((c) => c.action === a);
    const visits = child ? child.visits : 0;
    const mean = child ? child.meanValue : 0;
    const pct = mcts ? (visits / total) * 100 : 0;
    const chosen = mcts && mcts.action === a;
    const item = document.createElement("div");
    item.className = "bar-item" + (chosen ? " chosen" : "");
    item.innerHTML =
      `<div class="bar-head"><span>${ACTION_LABELS[a]}</span>` +
      `<span>${visits} visits (${pct.toFixed(0)}%) | v=${mean.toFixed(2)}</span></div>` +
      `<div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>`;
    els.visitBars.appendChild(item);
  }
}

function drawBoard(snap) {
  const size = els.canvas.width;
  const cellW = size / snap.width;
  const cellH = size / snap.height;

  ctx.fillStyle = "#080b10";
  ctx.fillRect(0, 0, size, size);

  ctx.strokeStyle = "#16202b";
  ctx.lineWidth = 1;
  for (let r = 0; r <= snap.height; r += 1) {
    ctx.beginPath();
    ctx.moveTo(0, r * cellH);
    ctx.lineTo(size, r * cellH);
    ctx.stroke();
  }
  for (let c = 0; c <= snap.width; c += 1) {
    ctx.beginPath();
    ctx.moveTo(c * cellW, 0);
    ctx.lineTo(c * cellW, size);
    ctx.stroke();
  }

  // Maze walls
  ctx.fillStyle = "#334155";
  for (const [r, c] of snap.walls) {
    ctx.fillRect(c * cellW + 1, r * cellH + 1, cellW - 2, cellH - 2);
  }

  // Food
  if (snap.food) {
    const [fr, fc] = snap.food;
    ctx.fillStyle = "#fb7185";
    ctx.beginPath();
    ctx.arc(
      (fc + 0.5) * cellW,
      (fr + 0.5) * cellH,
      Math.min(cellW, cellH) * 0.34,
      0,
      Math.PI * 2
    );
    ctx.fill();
  }

  // Snake body (tail first, head last)
  for (let i = 0; i < snap.body.length; i += 1) {
    const [r, c] = snap.body[i];
    const isHead = i === snap.body.length - 1;
    ctx.fillStyle = isHead ? "#38bdf8" : "#10b981";
    const pad = isHead ? 2 : 4;
    ctx.fillRect(c * cellW + pad, r * cellH + pad, cellW - 2 * pad, cellH - 2 * pad);

    if (isHead) {
      const [dr, dc] = HEADING_DELTAS[snap.heading] || [0, 1];
      ctx.fillStyle = "#082f49";
      ctx.beginPath();
      ctx.arc(
        (c + 0.5 + dc * 0.2) * cellW,
        (r + 0.5 + dr * 0.2) * cellH,
        Math.min(cellW, cellH) * 0.1,
        0,
        Math.PI * 2
      );
      ctx.fill();
    }
  }
}

function updateUI(snap, latencyMs = null) {
  lastSnap = snap;
  els.statScore.textContent = String(snap.score);
  els.statSteps.textContent = String(snap.steps);
  if (latencyMs !== null) {
    els.statLatency.textContent = latencyMs.toFixed(1);
  }
  els.statState.textContent = snap.done ? snap.reason || "done" : "Live";
  drawBoard(snap);
  renderBars(snap);
}

function pause() {
  if (timerId !== null) {
    clearTimeout(timerId);
    timerId = null;
  }
  setControlsEnabled(Boolean(arena));
}

function stepOnce(forcedAction = null) {
  if (!arena || !lastSnap || lastSnap.done) {
    pause();
    return;
  }
  clearError();
  try {
    const mode = els.agentSelect.value;
    const t0 = performance.now();
    let action = forcedAction;

    if (action === null) {
      if (mode === "mcts") {
        searchCounter += 1;
        const baseSeed = Number(els.seedInput.value) || 0;
        const res = arena.mctsSearch({
          simulations: Number(els.simRange.value),
          rolloutSteps: 60,
          explorationC: Number(els.cRange.value),
          seed: baseSeed + searchCounter,
        });
        action = res.action;
      } else if (mode === "dqn") {
        action = arena.dqnAct().action;
      } else {
        action = 0; // default straight in human step
      }
    }

    const snap = arena.step(action);
    const dt = performance.now() - t0;
    updateUI(snap, dt);
    if (snap.done) {
      pause();
    }
  } catch (err) {
    pause();
    showError(err instanceof Error ? err.message : String(err));
  }
}

function scheduleNextTick() {
  if (!arena || !lastSnap || lastSnap.done) {
    pause();
    return;
  }
  stepOnce();
  if (timerId !== null) {
    const delayMs = els.agentSelect.value === "human" ? 260 : 70;
    timerId = setTimeout(scheduleNextTick, delayMs);
  }
}

function play() {
  if (!arena || timerId !== null) return;
  if (lastSnap?.done) {
    resetArena();
  }
  timerId = setTimeout(scheduleNextTick, 30);
  setControlsEnabled(true);
}

function resetArena() {
  if (!arena) return;
  pause();
  clearError();
  searchCounter = 0;
  const seed = Number(els.seedInput.value) || 42;
  let snap = arena.reset(12, 12, seed);
  if (mazeEnabled) {
    snap = arena.setWalls(DEFAULT_MAZE_12);
  }
  updateUI(snap, 0);
}

function relativeActionFromTargetHeading(targetHeading) {
  if (!lastSnap) return 0;
  const cur = lastSnap.heading;
  if (targetHeading === cur) return 0;
  if ((cur + 3) % 4 === targetHeading) return 1;
  if ((cur + 1) % 4 === targetHeading) return 2;
  return 0; // ignore direct 180 reversal
}

function wireEvents() {
  els.btnPlay.addEventListener("click", play);
  els.btnPause.addEventListener("click", pause);
  els.btnStep.addEventListener("click", () => stepOnce());
  els.btnReset.addEventListener("click", resetArena);

  els.btnMaze.addEventListener("click", () => {
    if (!arena) return;
    mazeEnabled = !mazeEnabled;
    const snap = arena.setWalls(mazeEnabled ? DEFAULT_MAZE_12 : []);
    els.btnMaze.textContent = mazeEnabled ? "Clear Maze" : "Toggle Maze";
    updateUI(snap);
  });

  els.simRange.addEventListener("input", () => {
    els.simVal.textContent = els.simRange.value;
  });

  els.cRange.addEventListener("input", () => {
    els.cVal.textContent = Number(els.cRange.value).toFixed(1);
  });

  els.agentSelect.addEventListener("change", () => {
    const mode = els.agentSelect.value;
    els.agentNote.textContent = mode === "mcts" ? "UCT" : mode === "dqn" ? "MLP" : "Keys";
    if (lastSnap) renderBars(lastSnap);
  });

  els.dqnFile.addEventListener("change", async (ev) => {
    const file = ev.target.files?.[0];
    if (!file || !arena) return;
    try {
      const json = JSON.parse(await file.text());
      const snap = arena.loadDqnWeights(json);
      clearError();
      els.agentSelect.value = "dqn";
      els.agentNote.textContent = "MLP";
      updateUI(snap);
    } catch (err) {
      showError("Failed to load DQN JSON: " + (err instanceof Error ? err.message : String(err)));
    }
  });

  window.addEventListener("keydown", (ev) => {
    if (els.agentSelect.value !== "human" || !arena || !lastSnap || lastSnap.done) {
      return;
    }
    const keyMap = {
      ArrowUp: 0, w: 0, W: 0,
      ArrowRight: 1, d: 1, D: 1,
      ArrowDown: 2, s: 2, S: 2,
      ArrowLeft: 3, a: 3, A: 3,
    };
    if (ev.key in keyMap) {
      ev.preventDefault();
      stepOnce(relativeActionFromTargetHeading(keyMap[ev.key]));
    }
  });
}

async function init() {
  wireEvents();
  setControlsEnabled(false);
  try {
    arena = await DeepArcadeWasmArena.create({ width: 12, height: 12, seed: 42 });
    els.statusBadge.textContent = "WASM Ready";
    clearError();
    setControlsEnabled(true);
    updateUI(arena.snapshot(), 0);
  } catch (err) {
    els.statusBadge.textContent = "Module Not Built";
    showError(
      "WASM bundle not found. Build it with `bash native/wasm/build.sh` and serve over HTTP. " +
      `(${err instanceof Error ? err.message : String(err)})`
    );
  }
}

init();
