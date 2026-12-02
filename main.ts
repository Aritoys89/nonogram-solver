// Nonogram solver: exact per-line DP + worklist propagation + probing search.
// Reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt for i001..i010.
// Deterministic: all search is bounded by counted work, never the clock.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";

// Cell encoding: 0 unknown, 1 filled, 2 empty.
const BUDGET = 1200; // propagations (fixpoint rounds) per puzzle, counted in work
const MAX_PLACEMENTS = 24; // placement-probing branch cap
const PUZZLE_SOLVE_CAP = 40000; // wall guards: counted line solves, per
const SET_SOLVE_CAP = 220000; // puzzle and over the whole set. The tiers
// that solve at all do so well under these; the caps only stop hopeless
// searches from eating the shared 60 s wall on a slower grader.

// ---- line automaton ------------------------------------------------------
// States (block j, run s): blocks 0..j-1 are placed and closed; s counts the
// filled cells of block j placed so far (s = 0: not inside block j).
interface Automaton {
  trans: [number, number][][]; // per state: [toState, isFill]
  flatTo: Int32Array; // transitions flattened, with per-state offsets
  flatFill: Uint8Array;
  flatOff: Int32Array;
  start: number;
  accepts: number[];
  size: number;
}

function buildAutomaton(clue: number[]): Automaton {
  const k = clue.length;
  const idx: number[][] = [];
  const sJ: number[] = [];
  const sS: number[] = [];
  for (let j = 0; j <= k; j++) {
    idx.push([]);
    const maxS = j < k ? clue[j] : 0;
    for (let s = 0; s <= maxS; s++) {
      idx[j][s] = sJ.length;
      sJ.push(j);
      sS.push(s);
    }
  }
  const trans: [number, number][][] = [];
  const flatTo: number[] = [];
  const flatFill: number[] = [];
  const flatOff: number[] = [];
  for (let st = 0; st < sJ.length; st++) {
    const j = sJ[st];
    const s = sS[st];
    const out: [number, number][] = [];
    if (s === 0) {
      out.push([idx[j][0], 0]); // cell empty, stay before block j
      if (j < k) out.push([idx[j][1], 1]); // start block j
    } else if (s < clue[j]) {
      out.push([idx[j][s + 1], 1]); // extend block j
    } else {
      out.push([idx[j + 1][0], 0]); // block j complete: separator cell
    }
    trans.push(out);
    flatOff.push(flatTo.length);
    for (const [to, isFill] of out) {
      flatTo.push(to);
      flatFill.push(isFill);
    }
  }
  flatOff.push(flatTo.length);
  const accepts = [idx[k][0]];
  if (k > 0) accepts.push(idx[k - 1][clue[k - 1]]);
  return {
    trans,
    flatTo: Int32Array.from(flatTo),
    flatFill: Uint8Array.from(flatFill),
    flatOff: Int32Array.from(flatOff),
    start: idx[0][0],
    accepts,
    size: sJ.length,
  };
}

// ---- exact line solver ---------------------------------------------------
// Forward/backward path counts over the automaton give, for every cell, in
// how many valid placements it is filled: forced cells, contradiction, fill
// probability, and the total number of placements. Scratch buffers are
// per-line and reused across calls.
interface LineScratch {
  fwd: Float64Array;
  bwd: Float64Array;
  reachF: Uint8Array;
  reachB: Uint8Array;
}

// Boolean variant for propagation: forward/backward reachability only.
// A cell is forced filled when every live edge at it is a fill edge, forced
// empty when every live edge is an empty edge; no live edge at some cell
// means the line contradicts its known cells. Same deductions as the
// counting solver, at a fraction of the cost.
function solveLineBool(auto: Automaton, vals: Int8Array, sc: LineScratch) {
  const n = vals.length;
  const S = auto.size;
  const rf = sc.reachF;
  const rb = sc.reachB;
  rf.fill(0);
  rb.fill(0);
  const off = auto.flatOff;
  const to = auto.flatTo;
  const isF = auto.flatFill;
  rf[auto.start] = 1;
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    const base = i * S;
    const next = (i + 1) * S;
    let any = 0;
    for (let st = 0; st < S; st++) {
      if (rf[base + st] === 0) continue;
      const e = off[st + 1];
      for (let t = off[st]; t < e; t++) {
        const f = isF[t];
        if (f === 1 && v === 2) continue;
        if (f === 0 && v === 1) continue;
        rf[next + to[t]] = 1;
        any = 1;
      }
    }
    if (any === 0) return null;
  }
  const last = n * S;
  let anyAccept = 0;
  for (const a of auto.accepts) {
    rb[last + a] = 1;
    if (rf[last + a] === 1) anyAccept = 1;
  }
  if (anyAccept === 0) return null;
  for (let i = n - 1; i >= 0; i--) {
    const v = vals[i];
    const base = i * S;
    const next = (i + 1) * S;
    for (let st = 0; st < S; st++) {
      const e = off[st + 1];
      for (let t = off[st]; t < e; t++) {
        const f = isF[t];
        if (f === 1 && v === 2) continue;
        if (f === 0 && v === 1) continue;
        if (rb[next + to[t]] === 1) {
          rb[base + st] = 1;
          break;
        }
      }
    }
  }
  const ded = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    const base = i * S;
    const next = (i + 1) * S;
    let canFill = 0;
    let canEmpty = 0;
    for (let st = 0; st < S; st++) {
      if (rf[base + st] === 0) continue;
      const e = off[st + 1];
      for (let t = off[st]; t < e; t++) {
        const f = isF[t];
        if (f === 1 && v === 2) continue;
        if (f === 0 && v === 1) continue;
        if (rb[next + to[t]] === 0) continue;
        if (f === 1) canFill = 1;
        else canEmpty = 1;
        if (canFill === 1 && canEmpty === 1) break;
      }
      if (canFill === 1 && canEmpty === 1) break;
    }
    if (canFill === 0 && canEmpty === 0) return null; // contradiction
    if (canFill === 1 && canEmpty === 0) ded[i] = 1;
    else if (canEmpty === 1 && canFill === 0) ded[i] = 2;
  }
  return { ded };
}

function solveLine(auto: Automaton, vals: Int8Array, sc: LineScratch) {
  const n = vals.length;
  const S = auto.size;
  const fwd = sc.fwd;
  const bwd = sc.bwd;
  fwd.fill(0);
  bwd.fill(0);
  const off = auto.flatOff;
  const to = auto.flatTo;
  const isF = auto.flatFill;
  fwd[auto.start] = 1;
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    const base = i * S;
    const next = (i + 1) * S;
    for (let st = 0; st < S; st++) {
      const c = fwd[base + st];
      if (c === 0) continue;
      const e = off[st + 1];
      for (let t = off[st]; t < e; t++) {
        const f = isF[t];
        if (f === 1 && v === 2) continue;
        if (f === 0 && v === 1) continue;
        fwd[next + to[t]] += c;
      }
    }
  }
  const last = n * S;
  for (const a of auto.accepts) bwd[last + a] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const v = vals[i];
    const base = i * S;
    const next = (i + 1) * S;
    for (let st = 0; st < S; st++) {
      let sum = 0;
      const e = off[st + 1];
      for (let t = off[st]; t < e; t++) {
        const f = isF[t];
        if (f === 1 && v === 2) continue;
        if (f === 0 && v === 1) continue;
        sum += bwd[next + to[t]];
      }
      bwd[base + st] = sum;
    }
  }
  let total = 0;
  for (const a of auto.accepts) total += fwd[last + a];
  if (total === 0) return null; // contradiction

  const ded = new Int8Array(n);
  const prob = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    const base = i * S;
    const next = (i + 1) * S;
    let tot = 0;
    let fill = 0;
    for (let st = 0; st < S; st++) {
      const c = fwd[base + st];
      if (c === 0) continue;
      const e = off[st + 1];
      for (let t = off[st]; t < e; t++) {
        const f = isF[t];
        if (f === 1 && v === 2) continue;
        if (f === 0 && v === 1) continue;
        const w = c * bwd[next + to[t]];
        tot += w;
        if (f === 1) fill += w;
      }
    }
    prob[i] = fill / tot;
    if (fill === tot) ded[i] = 1;
    else if (fill === 0) ded[i] = 2;
  }
  return { ded, prob, total };
}

// Enumerate every placement of a line consistent with its known cells.
// Returns null when there are more than cap placements.
function enumeratePlacements(auto: Automaton, vals: Int8Array, cap: number) {
  const n = vals.length;
  const out: Int8Array[] = [];
  const acc = new Int8Array(n);
  const acceptSet = new Set(auto.accepts);
  const walk = (i: number, st: number): boolean => {
    if (out.length > cap) return false;
    if (i === n) {
      if (acceptSet.has(st)) out.push(Int8Array.from(acc));
      return true;
    }
    const v = vals[i];
    for (const [toState, isFill] of auto.trans[st]) {
      if (isFill === 1 && v === 2) continue;
      if (isFill === 0 && v === 1) continue;
      acc[i] = isFill === 1 ? 1 : 2;
      if (!walk(i + 1, toState)) return false;
    }
    return true;
  };
  walk(0, auto.start);
  return out.length > cap ? null : out;
}

// ---- puzzle --------------------------------------------------------------
interface Line {
  clue: number[];
  cells: number[]; // indices into the grid array
  auto: Automaton;
  scratch: LineScratch;
}

function buildLines(W: number, H: number, rowClues: number[][], colClues: number[][]) {
  const lines: Line[] = [];
  const mk = (clue: number[], cells: number[]): Line => ({
    clue,
    cells,
    auto: buildAutomaton(clue),
    scratch: {
      fwd: new Float64Array((cells.length + 1) * 128),
      bwd: new Float64Array((cells.length + 1) * 128),
      reachF: new Uint8Array((cells.length + 1) * 128),
      reachB: new Uint8Array((cells.length + 1) * 128),
    },
  });
  for (let r = 0; r < H; r++) {
    const cells: number[] = [];
    for (let c = 0; c < W; c++) cells.push(r * W + c);
    lines.push(mk(rowClues[r], cells));
  }
  for (let c = 0; c < W; c++) {
    const cells: number[] = [];
    for (let r = 0; r < H; r++) cells.push(r * W + c);
    lines.push(mk(colClues[c], cells));
  }
  // size the scratch exactly (automaton size known only after build)
  for (const line of lines) {
    const need = (line.cells.length + 1) * line.auto.size;
    if (line.scratch.fwd.length < need) {
      line.scratch.fwd = new Float64Array(need);
      line.scratch.bwd = new Float64Array(need);
      line.scratch.reachF = new Uint8Array(need);
      line.scratch.reachB = new Uint8Array(need);
    }
  }
  return lines;
}

// cross index: for each cell, the two lines through it (row line, col line)
function buildCross(W: number, H: number) {
  const cross: number[][] = [];
  for (let r = 0; r < H; r++)
    for (let c = 0; c < W; c++) cross.push([r, H + c]);
  return cross;
}

// ---- work accounting -----------------------------------------------------
// rounds: propagations (fixpoint rounds), the design budget. solves: raw
// line solves, a deterministic wall guard per puzzle and over the set.
interface Work {
  rounds: number;
  budget: number;
  solves: number;
  solveCap: number;
  setSolves: { n: number; cap: number };
}

// ---- propagation ---------------------------------------------------------
// Worklist propagation to a fixpoint. Seeds are the lines to (re)check
// first; lines whose cells change enqueue their crossing lines, so the
// fixpoint is the same as a full sweep. Returns "ok", "contra", or "budget".
function propagate(
  grid: Int8Array,
  lines: Line[],
  cross: number[][],
  work: Work,
  seeds?: number[]
): string {
  if (work.rounds >= work.budget) return "budget";
  work.rounds++;
  const inq = new Uint8Array(lines.length);
  const stack: number[] = [];
  if (seeds === undefined) {
    for (let i = lines.length - 1; i >= 0; i--) {
      stack.push(i);
      inq[i] = 1;
    }
  } else {
    for (const li of seeds) {
      if (inq[li] === 0) {
        stack.push(li);
        inq[li] = 1;
      }
    }
  }
  const vals = new Int8Array(128);
  while (stack.length > 0) {
    const li = stack.pop() as number;
    inq[li] = 0;
    if (work.solves >= work.solveCap || work.setSolves.n >= work.setSolves.cap)
      return "budget";
    work.solves++;
    work.setSolves.n++;
    const line = lines[li];
    const n = line.cells.length;
    for (let p = 0; p < n; p++) vals[p] = grid[line.cells[p]];
    const res = solveLineBool(line.auto, vals.subarray(0, n), line.scratch);
    if (res === null) return "contra";
    for (let p = 0; p < n; p++) {
      const d = res.ded[p];
      const ci = line.cells[p];
      if (d !== 0 && grid[ci] === 0) {
        grid[ci] = d;
        for (const other of cross[ci]) {
          if (other !== li && inq[other] === 0) {
            stack.push(other);
            inq[other] = 1;
          }
        }
      }
    }
  }
  return "ok";
}

function isSolved(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return false;
  return true;
}

// ---- probing search ------------------------------------------------------
// Combine the surviving branches of a probe: a single survivor is forced;
// several survivors give up their agreements; when a probe agreed on
// nothing, recurse into the survivors one by one.
function combineBranches(
  branches: Int8Array[],
  grid: Int8Array,
  lines: Line[],
  cross: number[][],
  work: Work
): Int8Array | null {
  if (branches.length === 0) return null;
  if (branches.length === 1) return search(branches[0], lines, cross, work);
  const merged = Int8Array.from(grid);
  const seeds = new Set<number>();
  let changed = false;
  for (let i = 0; i < grid.length; i++) {
    if (merged[i] !== 0) continue;
    const v = branches[0][i];
    if (v === 0) continue;
    let agree = true;
    for (let b = 1; b < branches.length; b++) {
      if (branches[b][i] !== v) {
        agree = false;
        break;
      }
    }
    if (agree) {
      merged[i] = v;
      changed = true;
      for (const li of cross[i]) seeds.add(li);
    }
  }
  if (changed) {
    const st = propagate(merged, lines, cross, work, [...seeds]);
    if (st !== "contra") return search(merged, lines, cross, work);
  }
  for (const b of branches) {
    const r = search(b, lines, cross, work);
    if (r !== null && isSolved(r)) return r;
    if (work.rounds >= work.budget) return r !== null ? r : b;
  }
  return branches[0];
}

// Probe: branch over every placement of the tightest line when it has few,
// otherwise over both values of its most balanced unknown cell. Drop the
// branches that contradict, merge the survivors' agreements, and recurse
// only when a probe agreed on nothing. Assumes a propagation fixpoint.
function search(
  grid: Int8Array,
  lines: Line[],
  cross: number[][],
  work: Work
): Int8Array | null {
  if (isSolved(grid)) return grid;
  if (work.rounds >= work.budget) return grid;

  // tightest line: fewest unknown cells (but at least one)
  let bestLine = -1;
  let bestUnknown = Infinity;
  for (let li = 0; li < lines.length; li++) {
    let u = 0;
    for (const ci of lines[li].cells) if (grid[ci] === 0) u++;
    if (u > 0 && u < bestUnknown) {
      bestUnknown = u;
      bestLine = li;
    }
  }
  if (bestLine < 0) return grid;
  const line = lines[bestLine];
  const n = line.cells.length;
  const vals = new Int8Array(n);
  for (let p = 0; p < n; p++) vals[p] = grid[line.cells[p]];
  work.solves++;
  work.setSolves.n++;
  const res = solveLine(line.auto, vals, line.scratch);
  if (res === null) return null;

  const branches: Int8Array[] = [];
  if (res.total > 1 && res.total <= MAX_PLACEMENTS) {
    // placement probing on the tightest line
    const placements = enumeratePlacements(line.auto, vals, MAX_PLACEMENTS);
    if (placements !== null && placements.length > 1) {
      const seeds = new Set<number>();
      for (const ci of line.cells) {
        for (const li of cross[ci]) if (li !== bestLine) seeds.add(li);
      }
      const seedList = [...seeds];
      for (const pl of placements) {
        const g = Int8Array.from(grid);
        for (let p = 0; p < n; p++) g[line.cells[p]] = pl[p];
        const st = propagate(g, lines, cross, work, seedList);
        if (st === "contra") continue;
        branches.push(g);
        if (work.rounds >= work.budget) break;
      }
    }
  }
  if (branches.length === 0) {
    // cell probing: most balanced unknown cell of the tightest line
    let probePos = -1;
    let probeScore = Infinity;
    for (let p = 0; p < n; p++) {
      if (vals[p] !== 0) continue;
      const score = Math.abs(res.prob[p] - 0.5);
      if (score < probeScore) {
        probeScore = score;
        probePos = p;
      }
    }
    if (probePos < 0) return grid;
    const probeCell = line.cells[probePos];
    for (const v of [1, 2]) {
      const g = Int8Array.from(grid);
      g[probeCell] = v;
      const st = propagate(g, lines, cross, work, cross[probeCell]);
      if (st === "contra") continue;
      branches.push(g);
      if (work.rounds >= work.budget) break;
    }
  }
  return combineBranches(branches, grid, lines, cross, work);
}

// ---- driver --------------------------------------------------------------
function parsePuzzle(text: string) {
  const rows = text.split("\n");
  const head = rows[0].trim().split(/\s+/).map(Number);
  const W = head[0];
  const H = head[1];
  const clue = (s: string) => {
    const t = (s || "").trim();
    if (t === "" || t === "0") return [] as number[];
    return t.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  for (let r = 0; r < H; r++) rowClues.push(clue(rows[1 + r]));
  const colClues: number[][] = [];
  for (let c = 0; c < W; c++) colClues.push(clue(rows[1 + H + c]));
  return { W, H, rowClues, colClues };
}

function solvePuzzle(text: string, setSolves: { n: number; cap: number }): string {
  const { W, H, rowClues, colClues } = parsePuzzle(text);
  const lines = buildLines(W, H, rowClues, colClues);
  const cross = buildCross(W, H);
  const grid = new Int8Array(W * H);
  const work: Work = {
    rounds: 0,
    budget: BUDGET,
    solves: 0,
    solveCap: PUZZLE_SOLVE_CAP,
    setSolves,
  };
  const st = propagate(grid, lines, cross, work);
  let out = grid;
  if (st !== "contra" && !isSolved(grid)) {
    const r = search(grid, lines, cross, work);
    if (r !== null) out = r;
  }
  const rowsOut: string[] = [];
  for (let r = 0; r < H; r++) {
    let s = "";
    for (let c = 0; c < W; c++) s += out[r * W + c] === 1 ? "#" : ".";
    rowsOut.push(s);
  }
  return rowsOut.join("\n") + "\n";
}

const setSolves = { n: 0, cap: SET_SOLVE_CAP };
for (let t = 1; t <= 10; t++) {
  const id = "i" + String(t).padStart(3, "0");
  let text: string;
  try {
    text = readFileSync("/input/" + id + "/puzzle.txt", "utf8");
  } catch {
    continue;
  }
  const answer = solvePuzzle(text, setSolves);
  mkdirSync("/output/" + id, { recursive: true });
  writeFileSync("/output/" + id + "/solution.txt", answer);
}
