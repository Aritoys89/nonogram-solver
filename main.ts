// nonogram-solver: an entry for make.fun's nonogram-solver-01-run-20261202.
//
// Design, in one paragraph: every line (row or column) is analysed exactly
// with a dynamic program over block placements — forward and backward passes
// over "rest points" (cells where a block may start) decide, for every cell,
// whether any placement consistent with the clue and the known cells can fill
// it and whether any can leave it empty, and count the line's placements.
// Deductions propagate across the grid to a fixed point. When it stalls, the
// solver probes: it propagates each candidate of a small branch (both values
// of one well-chosen cell, or every placement of the tightest line when there
// are few) and merges the survivors — a candidate that contradicts is gone,
// and every cell the survivors agree on is a deduction, because the true
// grid extends one of them. Only when a probe agrees on nothing new does
// the search recurse into a survivor. The budget counts propagations, never
// the clock, so two executions of this program write the same bytes.
//
// Cells are 0 (unknown), 1 (filled) or 2 (empty) in one flat Int8Array.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Parsing: puzzle.txt is "<width> <height>", then the row clues top to bottom,
// then the column clues left to right; a clue line is the block lengths
// separated by spaces, or "0" for a line with no filled cell.
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (s) => {
    const t = s.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rowClues = lines.slice(1, 1 + height).map(clue);
  const colClues = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rowClues, colClues };
}

// ---------------------------------------------------------------------------
// The line dynamic program. For a line of n cells with blocks b[0..k), a rest
// point is a cell where a block may start: cell 0, or a cell whose predecessor
// is empty. F[i][j] says the first i cells can be filled with the first j
// blocks ending at rest point i; from a rest point you may skip one empty
// cell, or place block j and jump past it and its separating empty cell.
// B[i][j] is the same question for the suffix from rest point i, and C[i][j]
// counts the suffix's completions (capped) — the count steers the search and
// the placement enumerator. Buffers are shared module-level scratch, sized
// for the largest line this competition draws (70 cells, at most 35 blocks).
// ---------------------------------------------------------------------------

const MAXN = 70;
const MAXK = 36;
const COUNT_CAP = 100000;

const dpF = new Uint8Array((MAXN + 1) * (MAXK + 1));
const dpB = new Uint8Array((MAXN + 1) * (MAXK + 1));
const dpC = new Int32Array((MAXN + 1) * (MAXK + 1));
const dpBlocked = new Int32Array(MAXN + 1);
const dedCanFill = new Uint8Array(MAXN);
const dedCanEmpty = new Uint8Array(MAXN);
const dedCover = new Int32Array(MAXN + 1);
const dedOut = new Int8Array(MAXN);

// Runs the DP for one line. Returns false when no placement fits the known
// cells (a contradiction), else true, with dpF/dpB/dpC filled for [0..n]x[0..k].
function lineDP(cells, blocks) {
  const n = cells.length;
  const k = blocks.length;
  const W = k + 1;
  dpBlocked[0] = 0;
  for (let i = 0; i < n; i++) dpBlocked[i + 1] = dpBlocked[i] + (cells[i] === EMPTY ? 1 : 0);
  const fillable = (s, e) => dpBlocked[e] - dpBlocked[s] === 0;

  const tableSize = (n + 1) * W;
  dpF.fill(0, 0, tableSize);
  dpB.fill(0, 0, tableSize);
  dpC.fill(0, 0, tableSize);
  dpF[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      if (!dpF[i * W + j]) continue;
      if (i < n && cells[i] !== FILLED) dpF[(i + 1) * W + j] = 1;
      if (j < k) {
        const e = i + blocks[j];
        if (e <= n && fillable(i, e)) {
          if (e === n) dpF[n * W + j + 1] = 1;
          else if (cells[e] !== FILLED) dpF[(e + 1) * W + j + 1] = 1;
        }
      }
    }
  }
  if (!dpF[n * W + k]) return false;

  dpB[n * W + k] = 1;
  dpC[n * W + k] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (i === n && j === k) continue; // the base case, already set
      let ok = 0;
      let ways = 0;
      if (i < n && cells[i] !== FILLED && dpB[(i + 1) * W + j]) {
        ok = 1;
        ways += dpC[(i + 1) * W + j];
      }
      if (j < k) {
        const e = i + blocks[j];
        if (e <= n && fillable(i, e)) {
          if (e === n) {
            if (j + 1 === k) {
              ok = 1;
              ways += 1;
            }
          } else if (cells[e] !== FILLED && dpB[(e + 1) * W + j + 1]) {
            ok = 1;
            ways += dpC[(e + 1) * W + j + 1];
          }
        }
      }
      if (ok) {
        dpB[i * W + j] = 1;
        dpC[i * W + j] = Math.min(ways, COUNT_CAP);
      }
    }
  }
  return true;
}

// Deductions for one line from a completed DP: a cell no placement can fill
// is empty, a cell no placement can leave empty is filled. A cell can be
// empty two ways — as a plain gap between rest points, or as the separator
// right after a block (the DP jumps over separators, so that role is checked
// on its own). Returns dedOut, valid for this line's length.
function lineDeductions(cells, blocks) {
  const n = cells.length;
  const k = blocks.length;
  const W = k + 1;
  const fillable = (s, e) => dpBlocked[e] - dpBlocked[s] === 0;
  dedCanFill.fill(0);
  dedCanEmpty.fill(0);
  dedCover.fill(0);

  for (let t = 0; t < n; t++) {
    if (cells[t] === FILLED) continue;
    for (let j = 0; j <= k && !dedCanEmpty[t]; j++) {
      if (dpF[t * W + j] && dpB[(t + 1) * W + j]) dedCanEmpty[t] = 1;
    }
    for (let j = 0; j < k && !dedCanEmpty[t]; j++) {
      const s = t - blocks[j];
      if (s >= 0 && dpF[s * W + j] && fillable(s, t) && dpB[(t + 1) * W + j + 1]) dedCanEmpty[t] = 1;
    }
  }
  for (let s = 0; s < n; s++) {
    for (let j = 0; j < k; j++) {
      if (!dpF[s * W + j]) continue;
      const e = s + blocks[j];
      if (e > n || !fillable(s, e)) continue;
      const after = e === n ? j + 1 === k : cells[e] !== FILLED && dpB[(e + 1) * W + j + 1] === 1;
      if (after) {
        dedCover[s] += 1;
        dedCover[e] -= 1;
      }
    }
  }
  let depth = 0;
  for (let t = 0; t < n; t++) {
    depth += dedCover[t];
    if (depth > 0) dedCanFill[t] = 1;
  }

  for (let t = 0; t < n; t++) {
    dedOut[t] = UNKNOWN;
    if (cells[t] !== UNKNOWN) continue;
    if (!dedCanFill[t]) dedOut[t] = EMPTY;
    else if (!dedCanEmpty[t]) dedOut[t] = FILLED;
  }
  return dedOut;
}

// Enumerate up to `limit` placements of one line (each an Int8Array of
// FILLED/EMPTY over the line), walking rest-point states and following only
// transitions the DP counts as completable. Placement order is deterministic:
// at each rest point, placing the next block is tried before skipping a cell.
function linePlacements(cells, blocks, limit) {
  const n = cells.length;
  const k = blocks.length;
  const W = k + 1;
  const fillable = (s, e) => dpBlocked[e] - dpBlocked[s] === 0;
  const out = [];
  const acc = new Int8Array(n);
  const walk = (i, j) => {
    if (out.length >= limit) return;
    if (i === n) {
      if (j === k) out.push(Int8Array.from(acc));
      return;
    }
    if (dpC[i * W + j] === 0) return;
    if (j < k) {
      const e = i + blocks[j];
      if (e <= n && fillable(i, e)) {
        const okAfter = e === n ? j + 1 === k : cells[e] !== FILLED && dpC[(e + 1) * W + j + 1] > 0;
        if (okAfter) {
          for (let t = i; t < e; t++) acc[t] = FILLED;
          if (e < n) acc[e] = EMPTY;
          walk(e === n ? n : e + 1, j + 1);
          if (out.length >= limit) return;
        }
      }
    }
    if (cells[i] !== FILLED && dpC[(i + 1) * W + j] > 0) {
      acc[i] = EMPTY;
      walk(i + 1, j);
    }
  };
  walk(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Propagation. Lines are numbered 0..height-1 for rows and height.. for
// columns. A worklist holds the lines whose cells changed since they were
// last analysed; analysing a line writes its deductions and enqueues the
// crossing lines of every cell it settles. Returns 'solved' when no unknown
// cell remains, 'contradiction' when some line has no placement left, and
// 'stuck' when the fixed point still has unknowns. The worklist buffers are
// shared scratch: propagation never re-enters itself.
// ---------------------------------------------------------------------------

// The worklist is a ring: the in-queue flags keep each line in it at most
// once, so capacity (number of lines + 1) always suffices.
const PROP_QSIZE = 2 * MAXN + 2;
const propQueue = new Int32Array(PROP_QSIZE);
const propInQueue = new Uint8Array(2 * MAXN + 2);
const propScratch = new Int8Array(MAXN);

// The search state travels with each grid: `open` counts a line's unknown
// cells and `counts` its placements (-1 until first analysed). Both are
// exact at every propagation fixed point — propagation refreshes them for
// every line it touches, a settled cell always enqueues its crossing line,
// and a probe decrements them for the cells it sets directly — so the
// branch picker can read them instead of re-analysing every line.

function lineCellsOf(puzzle, grid, line, scratch) {
  const { width, height } = puzzle;
  const isRow = line < height;
  const len = isRow ? width : height;
  for (let t = 0; t < len; t++) {
    scratch[t] = isRow ? grid[line * width + t] : grid[t * width + line - height];
  }
  return scratch.subarray(0, len);
}

function clueOf(puzzle, line) {
  return line < puzzle.height ? puzzle.rowClues[line] : puzzle.colClues[line - puzzle.height];
}

function propagate(puzzle, grid, seedLines, state) {
  const { width, height } = puzzle;
  const total = height + width;
  propInQueue.fill(0, 0, total);
  let qHead = 0;
  let qTail = 0;
  for (const l of seedLines) {
    if (!propInQueue[l]) {
      propInQueue[l] = 1;
      propQueue[qTail % PROP_QSIZE] = l;
      qTail += 1;
    }
  }
  while (qHead < qTail) {
    const line = propQueue[qHead % PROP_QSIZE];
    qHead += 1;
    propInQueue[line] = 0;
    const isRow = line < height;
    const cells = lineCellsOf(puzzle, grid, line, propScratch);
    if (!lineDP(cells, clueOf(puzzle, line))) return 'contradiction';
    state.counts[line] = dpC[0];
    const deduced = lineDeductions(cells, clueOf(puzzle, line));
    for (let t = 0; t < cells.length; t++) {
      const v = deduced[t];
      if (v === UNKNOWN) continue;
      const idx = isRow ? line * width + t : t * width + line - height;
      if (grid[idx] !== UNKNOWN) continue;
      grid[idx] = v;
      state.unknowns -= 1;
      const cross = isRow ? height + t : t;
      state.open[line] -= 1;
      state.open[cross] -= 1;
      if (!propInQueue[cross]) {
        propInQueue[cross] = 1;
        propQueue[qTail % PROP_QSIZE] = cross;
        qTail += 1;
      }
    }
  }
  return state.unknowns === 0 ? 'solved' : 'stuck';
}

// ---------------------------------------------------------------------------
// Probing search. A round picks its branch by cost: if the tightest line
// has at most LINE_PROBE_MAX placements, the round probes all of them;
// otherwise it probes both values of the unknown cell sitting in the
// tightest lines. Every candidate is propagated on a copy; contradictions
// are discarded, and the survivors are merged — any cell they all agree on
// is a deduction, since the true grid extends one of them. A round that
// merges nothing recurses into its survivors in order. The budget counts
// propagations across the whole puzzle, so the work — and the output —
// never depends on the clock.
// ---------------------------------------------------------------------------

const LINE_PROBE_MAX = 12;

// The tightest line of a stuck grid: {line, count} with the smallest
// placement count among lines that still have unknown cells, read from the
// state's cached counts (exact at a propagation fixed point), or
// {line: -2} when some line has lost every placement (a contradiction the
// caller's propagation should already have caught).
function tightestLine(puzzle, grid, state) {
  const { width, height } = puzzle;
  const scratch = new Int8Array(Math.max(width, height));
  let bestLine = -1;
  let bestCount = Infinity;
  for (let line = 0; line < height + width; line++) {
    if (state.open[line] === 0) continue;
    if (state.counts[line] < 0) {
      const cells = lineCellsOf(puzzle, grid, line, scratch);
      if (!lineDP(cells, clueOf(puzzle, line))) return { line: -2, count: 0 };
      state.counts[line] = dpC[0];
    }
    const count = state.counts[line];
    if (count < bestCount) {
      bestCount = count;
      bestLine = line;
    }
    if (count === 2) break; // no line can be tighter but still ambiguous
  }
  return { line: bestLine, count: bestCount };
}

// The branch cell for a cell probe: the unknown cell whose row and column
// have the fewest unknowns (the tighter of the two lines dominates).
function branchCell(puzzle, grid) {
  const { width, height } = puzzle;
  const rowOpen = new Int32Array(height);
  const colOpen = new Int32Array(width);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (grid[y * width + x] === UNKNOWN) {
        rowOpen[y] += 1;
        colOpen[x] += 1;
      }
    }
  }
  let best = -1;
  let bestScore = Infinity;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (grid[y * width + x] !== UNKNOWN) continue;
      const score = Math.min(rowOpen[y], colOpen[x]) * 1024 + Math.max(rowOpen[y], colOpen[x]);
      if (score < bestScore) {
        bestScore = score;
        best = y * width + x;
      }
    }
  }
  return best;
}

// One probe round at a stuck grid. Returns {kind:'solved', grid},
// {kind:'survivors', trials} (each trial a propagated stuck grid with its
// unknown count), {kind:'contra'} when every candidate contradicted, or
// {kind:'out'} when the budget ran dry.
function probeRound(puzzle, grid, state, budget) {
  const { width, height } = puzzle;
  const pick = tightestLine(puzzle, grid, state);
  if (pick.line === -1) return { kind: 'solved', grid };
  if (pick.line === -2) return { kind: 'contra' };

  const guesses = [];
  if (pick.count <= LINE_PROBE_MAX) {
    const line = pick.line;
    const isRow = line < height;
    const scratch = new Int8Array(Math.max(width, height));
    const cells = lineCellsOf(puzzle, grid, line, scratch);
    lineDP(cells, clueOf(puzzle, line));
    const seeds = [];
    for (let t = 0; t < cells.length; t++) seeds.push(isRow ? height + t : t);
    for (const placement of linePlacements(cells, clueOf(puzzle, line), LINE_PROBE_MAX)) {
      const set = [];
      for (let t = 0; t < cells.length; t++) {
        if (cells[t] === UNKNOWN) {
          set.push([isRow ? line * width + t : t * width + line - height, placement[t]]);
        }
      }
      guesses.push({ cells: set, seeds });
    }
  } else {
    const cell = branchCell(puzzle, grid);
    const x = cell % width;
    const y = (cell - x) / width;
    for (const value of [FILLED, EMPTY]) {
      guesses.push({ cells: [[cell, value]], seeds: [y, height + x] });
    }
  }

  const trials = [];
  for (const guess of guesses) {
    if (budget.work <= 0) return { kind: 'out' };
    budget.work -= 1;
    const trial = Int8Array.from(grid);
    const trialState = {
      unknowns: state.unknowns - guess.cells.length,
      open: Int32Array.from(state.open),
      counts: Int32Array.from(state.counts),
    };
    for (const [idx, value] of guess.cells) {
      trial[idx] = value;
      const x = idx % width;
      const y = (idx - x) / width;
      trialState.open[y] -= 1;
      trialState.open[height + x] -= 1;
    }
    const status = propagate(puzzle, trial, guess.seeds, trialState);
    if (status === 'solved') return { kind: 'solved', grid: trial };
    if (status === 'stuck') trials.push({ grid: trial, state: trialState });
  }
  if (trials.length === 0) return { kind: 'contra' };
  return { kind: 'survivors', trials };
}

function search(puzzle, grid, state, budget) {
  const { width, height } = puzzle;
  for (;;) {
    const round = probeRound(puzzle, grid, state, budget);
    if (round.kind === 'solved') return round.grid;
    if (round.kind !== 'survivors') return null;
    const trials = round.trials;
    if (trials.length === 1) {
      grid = trials[0].grid;
      state = trials[0].state;
      continue;
    }
    // Merge: cells every survivor agrees on are deductions.
    const merged = Int8Array.from(grid);
    const mergedState = {
      unknowns: state.unknowns,
      open: Int32Array.from(state.open),
      counts: Int32Array.from(state.counts),
    };
    const changedLines = new Set();
    let changed = 0;
    for (let idx = 0; idx < merged.length; idx++) {
      if (merged[idx] !== UNKNOWN) continue;
      const v = trials[0].grid[idx];
      if (v === UNKNOWN) continue;
      let agree = true;
      for (let s = 1; s < trials.length; s++) {
        if (trials[s].grid[idx] !== v) {
          agree = false;
          break;
        }
      }
      if (agree) {
        merged[idx] = v;
        changed += 1;
        const x = idx % width;
        const y = (idx - x) / width;
        mergedState.open[y] -= 1;
        mergedState.open[height + x] -= 1;
        changedLines.add(y);
        changedLines.add(height + x);
      }
    }
    if (changed > 0) {
      if (budget.work <= 0) return null;
      budget.work -= 1;
      mergedState.unknowns = state.unknowns - changed;
      const status = propagate(puzzle, merged, [...changedLines], mergedState);
      if (status === 'solved') return merged;
      if (status === 'contradiction') return null; // cannot happen: a survivor extends it
      grid = merged;
      state = mergedState;
      continue;
    }
    // No free progress: branch on the survivors, first come first served.
    for (const trial of trials) {
      const solved = search(puzzle, trial.grid, trial.state, budget);
      if (solved) return solved;
      if (budget.work <= 0) return null;
    }
    return null;
  }
}

// Solve one puzzle. The returned grid is fully solved whenever the work
// budget sufficed; otherwise it is the propagated partial grid (unknowns
// are written as empty by the caller), still a well-formed answer.
function solve(puzzle, workBudget) {
  const { width, height } = puzzle;
  const grid = new Int8Array(width * height);
  const open = new Int32Array(height + width);
  for (let y = 0; y < height; y++) open[y] = width;
  for (let x = 0; x < width; x++) open[height + x] = height;
  const counts = new Int32Array(height + width).fill(-1);
  const state = { unknowns: width * height, open, counts };
  const allLines = Array.from({ length: height + width }, (_, i) => i);
  const status = propagate(puzzle, grid, allLines, state);
  if (status !== 'stuck') return grid;
  const budget = { work: workBudget };
  const solved = search(puzzle, grid, state, budget);
  return solved ?? grid;
}

// ---------------------------------------------------------------------------
// The run: answer every instance under the input directory, in sorted order,
// writing /output/<id>/solution.txt — one line a row, '#' filled, '.' empty.
// A puzzle that fails in any way still gets a well-formed answer of the right
// size, so one bad instance can never void the set.
// ---------------------------------------------------------------------------

// 1,200 propagations of headroom per puzzle: the probing search solves the
// practice set's smaller instances in single digits and the one crackable
// large instance in ~200, so the cap mostly bounds the runtime the
// still-open instances can burn — the whole set answers in ~12 s here,
// leaving the one-minute wall ample room on a slower grader.
const WORK_BUDGET_PER_PUZZLE = 1200;

function gridText(puzzle, grid) {
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(inputDir).sort()) {
    let puzzle = null;
    let grid = null;
    try {
      puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
      grid = solve(puzzle, WORK_BUDGET_PER_PUZZLE);
    } catch {
      grid = null; // fall through to the blank answer below
    }
    if (puzzle) {
      mkdirSync(join(outputDir, id), { recursive: true });
      writeFileSync(
        join(outputDir, id, 'solution.txt'),
        gridText(puzzle, grid ?? new Int8Array(puzzle.width * puzzle.height)),
      );
    }
  }
}

main();
