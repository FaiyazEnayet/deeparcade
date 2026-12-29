// ES6 JavaScript wrapper for the DeepArcade Emscripten WASM arena module.

function flatten2d(matrix) {
  const rows = matrix.length;
  const cols = rows > 0 ? matrix[0].length : 0;
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r += 1) {
    const row = matrix[r];
    if (row.length !== cols) {
      throw new Error("Inconsistent matrix row length in DQN weights");
    }
    for (let c = 0; c < cols; c += 1) {
      out[r * cols + c] = row[c];
    }
  }
  return out;
}

export class DeepArcadeWasmArena {
  constructor(module, handle) {
    this.module = module;
    this.handle = handle;
  }

  static async create({
    moduleUrl = "./narcade_arena.js",
    width = 12,
    height = 12,
    seed = 42,
  } = {}) {
    const imported = await import(moduleUrl);
    const factory = imported.default;
    if (typeof factory !== "function") {
      throw new Error("Expected ES6 default factory export from narcade_arena.js");
    }
    const module = await factory();
    const handle = module._narcade_arena_create(width, height, seed | 0);
    if (!handle) {
      throw new Error("Failed to create WASM arena handle (dimensions must be 4..32)");
    }
    return new DeepArcadeWasmArena(module, handle);
  }

  _requireHandle() {
    if (!this.handle) {
      throw new Error("Arena handle has been destroyed");
    }
  }

  _lastError() {
    const ptr = this.module._narcade_arena_last_error(this.handle);
    return this.module.UTF8ToString(ptr) || "unknown WASM arena error";
  }

  reset(width = 12, height = 12, seed = 42) {
    this._requireHandle();
    const rc = this.module._narcade_arena_reset(
      this.handle,
      width | 0,
      height | 0,
      seed | 0
    );
    if (rc !== 0) {
      throw new Error(this._lastError());
    }
    return this.snapshot();
  }

  step(action) {
    this._requireHandle();
    const rc = this.module._narcade_arena_step(this.handle, action | 0);
    if (rc !== 0) {
      throw new Error(this._lastError());
    }
    return this.snapshot();
  }

  setWalls(pairs) {
    this._requireHandle();
    const count = pairs.length;
    if (count === 0) {
      const rc = this.module._narcade_arena_set_walls(this.handle, 0, 0);
      if (rc !== 0) {
        throw new Error(this._lastError());
      }
      return this.snapshot();
    }
    const flat = new Int32Array(count * 2);
    for (let i = 0; i < count; i += 1) {
      flat[2 * i] = pairs[i][0] | 0;
      flat[2 * i + 1] = pairs[i][1] | 0;
    }
    const ptr = this.module._malloc(flat.byteLength);
    try {
      this.module.HEAP32.set(flat, ptr >> 2);
      const rc = this.module._narcade_arena_set_walls(this.handle, ptr, count | 0);
      if (rc !== 0) {
        throw new Error(this._lastError());
      }
    } finally {
      this.module._free(ptr);
    }
    return this.snapshot();
  }

  mctsSearch({
    simulations = 120,
    rolloutSteps = 60,
    explorationC = 1.0,
    seed = 7,
  } = {}) {
    this._requireHandle();
    const action = this.module._narcade_arena_mcts_search(
      this.handle,
      simulations | 0,
      rolloutSteps | 0,
      Number(explorationC),
      seed | 0
    );
    if (action < 0) {
      throw new Error(this._lastError());
    }
    return { action, snapshot: this.snapshot() };
  }

  loadDqnWeights(weightsJson) {
    this._requireHandle();
    if (!weightsJson || weightsJson.input_dim !== 436 || !Array.isArray(weightsJson.layers)) {
      throw new Error("Invalid DQN weights JSON schema");
    }
    if (weightsJson.layers.length !== 3) {
      throw new Error("Expected exactly 3 layers in DQN weights JSON");
    }
    const buffers = [
      flatten2d(weightsJson.layers[0].w),
      Float32Array.from(weightsJson.layers[0].b),
      flatten2d(weightsJson.layers[1].w),
      Float32Array.from(weightsJson.layers[1].b),
      flatten2d(weightsJson.layers[2].w),
      Float32Array.from(weightsJson.layers[2].b),
    ];
    const ptrs = [];
    try {
      for (const buf of buffers) {
        const ptr = this.module._malloc(buf.byteLength);
        this.module.HEAPF32.set(buf, ptr >> 2);
        ptrs.push(ptr);
      }
      const rc = this.module._narcade_arena_dqn_load(
        this.handle,
        ptrs[0],
        ptrs[1],
        ptrs[2],
        ptrs[3],
        ptrs[4],
        ptrs[5]
      );
      if (rc !== 0) {
        throw new Error(this._lastError());
      }
    } finally {
      for (const ptr of ptrs) {
        this.module._free(ptr);
      }
    }
    return this.snapshot();
  }

  dqnAct() {
    this._requireHandle();
    const action = this.module._narcade_arena_dqn_act(this.handle);
    if (action < 0) {
      throw new Error(this._lastError());
    }
    return { action, snapshot: this.snapshot() };
  }

  snapshot() {
    this._requireHandle();
    const ptr = this.module._narcade_arena_snapshot_json(this.handle);
    const raw = this.module.UTF8ToString(ptr);
    return JSON.parse(raw);
  }

  destroy() {
    if (this.handle) {
      this.module._narcade_arena_destroy(this.handle);
      this.handle = 0;
    }
  }
}
