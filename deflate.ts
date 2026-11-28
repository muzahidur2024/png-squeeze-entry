// An optimal-parsing DEFLATE encoder (zlib-wrapped), written for this entry.
// 1. Match finding: hash chains over the whole input; for every position we keep, per match length,
//    the shortest distance reaching it (as (length, distance) breakpoints).
// 2. Parsing: shortest-path DP over positions with a bit-cost model; the model is re-estimated from the
//    previous parse's symbol statistics and the DP rerun (a few iterations).
// 3. Blocks: the symbol stream is split recursively where separate Huffman tables pay for themselves,
//    then each block is re-parsed against its own statistics.
// Everything is a fixed amount of work: no clock, no randomness.

// ---------- static tables ----------
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

const LEN_SYM = new Uint16Array(259); // length -> symbol index 0..28
for (let c = 0; c < 29; c++) {
  const hi = c === 28 ? 258 : c === 27 ? 257 : LEN_BASE[c + 1] - 1;
  for (let l = LEN_BASE[c]; l <= hi && l <= 258; l++) LEN_SYM[l] = c;
}
LEN_SYM[258] = 28;
function distSym(d: number): number {
  if (d <= 4) return d - 1;
  // position of highest bit
  const b = 31 - Math.clz32(d - 1);
  return 2 * b + (((d - 1) >> (b - 1)) & 1);
}

// ---------- Huffman ----------
/** Length-limited Huffman code lengths: plain Huffman, then the length counts are rebalanced (JPEG Annex K.3)
 *  and handed out to symbols in order of frequency. */
export function codeLengths(freq: ArrayLike<number>, limit: number): Uint8Array {
  const n = freq.length;
  const out = new Uint8Array(n);
  const syms: number[] = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) syms.push(i);
  if (syms.length === 0) return out;
  if (syms.length === 1) { out[syms[0]] = 1; return out; }
  // Huffman via two sorted queues
  syms.sort((a, b) => freq[a] - freq[b] || a - b);
  const m = syms.length;
  const w = new Float64Array(2 * m), parent = new Int32Array(2 * m);
  for (let i = 0; i < m; i++) w[i] = freq[syms[i]];
  let leaf = 0, node = m, made = m;
  const pick = () => (leaf < m && (node >= made || w[leaf] <= w[node]) ? leaf++ : node++);
  for (let k = 0; k < m - 1; k++) {
    const x = pick(), y = pick();
    w[made] = w[x] + w[y];
    parent[x] = made; parent[y] = made;
    made++;
  }
  const depth = new Int32Array(2 * m);
  depth[made - 1] = 0;
  for (let i = made - 2; i >= 0; i--) depth[i] = depth[parent[i]] + 1;
  const MAXD = 64;
  const count = new Int32Array(MAXD + 1);
  for (let i = 0; i < m; i++) count[Math.min(depth[i], MAXD)]++;
  for (let i = MAXD; i > limit; i--) {
    while (count[i] > 0) {
      let j = i - 2;
      while (count[j] === 0) j--;
      count[i] -= 2;
      count[i - 1]++;
      count[j + 1] += 2;
      count[j]--;
    }
  }
  // most frequent symbols get the shortest lengths
  let k = m - 1;
  for (let len = 1; len <= limit; len++) for (let c = 0; c < count[len]; c++) out[syms[k--]] = len;
  return out;
}

function canonical(lengths: Uint8Array): Uint16Array {
  const maxLen = 16;
  const blCount = new Uint16Array(maxLen);
  for (const l of lengths) if (l) blCount[l]++;
  const next = new Uint16Array(maxLen);
  let code = 0;
  for (let b = 1; b < maxLen; b++) { code = (code + blCount[b - 1]) << 1; next[b] = code; }
  const codes = new Uint16Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    const l = lengths[i];
    if (l) {
      // reverse bits for LSB-first writing
      let c = next[l]++, r = 0;
      for (let k = 0; k < l; k++) { r = (r << 1) | (c & 1); c >>= 1; }
      codes[i] = r;
    }
  }
  return codes;
}

// ---------- bit writer ----------
class Bits {
  buf: Uint8Array;
  pos = 0;
  acc = 0;
  n = 0;
  constructor(cap: number) { this.buf = new Uint8Array(cap); }
  put(v: number, len: number) {
    this.acc |= v << this.n;
    this.n += len;
    while (this.n >= 8) {
      if (this.pos >= this.buf.length) { const b = new Uint8Array(this.buf.length * 2); b.set(this.buf); this.buf = b; }
      this.buf[this.pos++] = this.acc & 255;
      this.acc >>>= 8;
      this.n -= 8;
    }
  }
  flush(): Uint8Array {
    if (this.n > 0) { this.put(0, 8 - this.n); }
    return this.buf.subarray(0, this.pos);
  }
}

// ---------- match finding ----------
let NICE = 258;
let HASH4 = true;
export function setHash4(v: boolean) { HASH4 = v; }
export function setNice(v: number) { NICE = v; }
interface Matches { off: Int32Array; len: Uint16Array; dist: Uint16Array; max: Uint16Array }

function findMatches(data: Uint8Array, maxChain: number, extra: number[]): Matches {
  const n = data.length;
  const HBITS = 16, HSIZE = 1 << HBITS;
  const head = new Int32Array(HSIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const off = new Int32Array(n + 1);
  let cap = Math.max(1024, n);
  let L = new Uint16Array(cap), D = new Uint16Array(cap);
  let cnt = 0;
  const max = new Uint16Array(n);
  const exLen = new Int32Array(extra.length);
  const push = (l: number, d: number) => {
    if (cnt >= cap) {
      cap *= 2;
      const nl = new Uint16Array(cap); nl.set(L); L = nl;
      const nd = new Uint16Array(cap); nd.set(D); D = nd;
    }
    L[cnt] = l; D[cnt] = d; cnt++;
  };
  const hash = HASH4
    ? (i: number) => Math.imul(data[i] | (data[i + 1] << 8) | (data[i + 2] << 16) | (data[i + 3] << 24), 0x9e3779b1) >>> (32 - HBITS)
    : (i: number) => (((data[i] << 10) ^ (data[i + 1] << 5) ^ data[i + 2]) * 2654435761) >>> (32 - HBITS);
  // run-skip: inside a long match continuing from i-1 with the same distance, matches are derived cheaply
  let carryDist = 0, carryLen = 0;
  for (let i = 0; i < n; i++) {
    off[i] = cnt;
    if (i + 3 < n) {
      const h = hash(i);
      const limit = Math.min(258, n - i);
      if (false as boolean) {
        // previous position had a match of length carryLen at carryDist; here it is at least carryLen-1
        // When the previous match was maximal (258) it is likely still long: verify extension cheaply.
        let l = carryLen - 1;
        while (l < limit && data[i + l] === data[i + l - carryDist]) l++;
        if (l >= 200) {
          // long run: record only the maximal match (and its distance) to save time
          push(l, carryDist);
          max[i] = l;
          carryLen = l;
          prev[i] = head[h]; head[h] = i;
          continue;
        }
      }
      let best = 2;
      let p = head[h];
      let chain = maxChain;
      let bestD = 0;
      // fixed candidate distances (row above, two rows above) are measured after the chain walk
      while (p >= 0 && chain-- > 0) {
        const d = i - p;
        if (d > 32768) break;
        if (data[p + best] === data[i + best] || best < 3) {
          // the previous position matched carryLen bytes at carryDist: here that distance is known to match carryLen-1
          let l = d === carryDist && carryLen > 1 ? Math.min(carryLen - 1, limit) : 0;
          while (l < limit && data[p + l] === data[i + l]) l++;
          if (l > best) {
            best = l;
            bestD = d;
            push(l, d); // lengths in (previous best, l] are reachable at distance d
            if (l >= limit || l >= NICE) break;
          }
        }
        p = prev[p];
      }
      // fixed distances: lengths carried from the previous position (known to match one byte shorter), then
      // extended; a candidate is added only where it reaches further than everything found so far
      for (let e = 0; e < extra.length; e++) {
        const dd = extra[e];
        if (dd > i || dd > 32768) { exLen[e] = 0; continue; }
        let l = exLen[e] > 1 ? Math.min(exLen[e] - 1, limit) : 0;
        while (l < limit && data[i - dd + l] === data[i + l]) l++;
        exLen[e] = l;
        if (l > best && l >= 3) { push(l, dd); best = l; bestD = dd; }
      }
      max[i] = best >= 3 ? best : 0;
      carryLen = best >= 3 ? best : 0;
      carryDist = bestD;
      prev[i] = head[h];
      head[h] = i;
    } else {
      carryLen = 0;
    }
  }
  off[n] = cnt;
  return { off, len: L.subarray(0, cnt), dist: D.subarray(0, cnt), max };
}

// ---------- cost model ----------
interface Costs { lit: Float64Array; lenc: Float64Array; distc: Float64Array }

function costsFromStats(ll: Uint32Array, dd: Uint32Array): Costs {
  const lit = new Float64Array(286);
  const distc = new Float64Array(30);
  const entropy = (f: Uint32Array, out: Float64Array, size: number) => {
    let sum = 0;
    for (let i = 0; i < size; i++) sum += f[i];
    const log2sum = Math.log2(sum || 1);
    for (let i = 0; i < size; i++) out[i] = f[i] ? log2sum - Math.log2(f[i]) : log2sum + 2;
  };
  entropy(ll, lit, 286);
  entropy(dd, distc, 30);
  const lenc = new Float64Array(259);
  for (let l = 3; l <= 258; l++) lenc[l] = lit[257 + LEN_SYM[l]] + LEN_EXTRA[LEN_SYM[l]];
  const dx = new Float64Array(30);
  for (let s = 0; s < 30; s++) dx[s] = distc[s] + DIST_EXTRA[s];
  return { lit, lenc, distc: dx };
}

function initialCosts(): Costs {
  const lit = new Float64Array(286).fill(8);
  lit[256] = 7;
  for (let s = 257; s < 286; s++) lit[s] = 7;
  const lenc = new Float64Array(259);
  for (let l = 3; l <= 258; l++) lenc[l] = 7 + LEN_EXTRA[LEN_SYM[l]];
  const distc = new Float64Array(30);
  for (let s = 0; s < 30; s++) distc[s] = 5 + DIST_EXTRA[s];
  return { lit, lenc, distc };
}

// ---------- greedy parse (longest match, lazy by one) for block splitting ----------
let GREEDY = true;
export function setGreedy(v: boolean) { GREEDY = v; }
function greedy(m: Matches, n: number): { lens: Uint16Array; dists: Uint16Array; count: number } {
  const lens = new Uint16Array(n), dists = new Uint16Array(n);
  let count = 0;
  const { off, len: ML, dist: MD } = m;
  for (let i = 0; i < n;) {
    const a = off[i], b = off[i + 1];
    let l = 1, d = 0;
    if (b > a) { l = Math.min(ML[b - 1], n - i); d = MD[b - 1]; }
    if (l >= 3 && i + 1 < n) {
      const a2 = off[i + 1], b2 = off[i + 2] ?? a2;
      if (b2 > a2 && ML[b2 - 1] > l + 1) { l = 1; d = 0; }
    }
    if (l < 3) { l = 1; d = 0; }
    lens[count] = l; dists[count] = d; count++;
    i += l;
  }
  return { lens: lens.subarray(0, count), dists: dists.subarray(0, count), count };
}

// ---------- optimal parse (shortest path) ----------
let LONG = 32;
const BUCKET_END: number[] = [];
for (let l = 3; l < 258; l++) if (LEN_SYM[l + 1] !== LEN_SYM[l]) BUCKET_END.push(l);
export function setLong(v: number) { LONG = v; }
/** Returns the parse as arrays: for each emitted item, length (1 = literal) and distance. */
function parse(data: Uint8Array, m: Matches, start: number, end: number, c: Costs): { lens: Uint16Array; dists: Uint16Array; count: number } {
  const n = end - start;
  const cost = new Float32Array(n + 1).fill(Infinity);
  const fromLen = new Uint16Array(n + 1);
  const fromDist = new Uint16Array(n + 1);
  cost[0] = 0;
  const { off, len: ML, dist: MD } = m;
  const lit = c.lit, lenc = c.lenc, dc = c.distc;
  for (let k = 0; k < n; k++) {
    const base = cost[k];
    if (base === Infinity) continue;
    const i = start + k;
    // literal
    const lc = base + lit[data[i]];
    if (lc < cost[k + 1]) { cost[k + 1] = lc; fromLen[k + 1] = 1; fromDist[k + 1] = 0; }
    const a = off[i], b = off[i + 1];
    if (a === b) continue;
    const room = n - k;
    let lo = 3;
    for (let j = a; j < b; j++) {
      let hi = ML[j];
      const d = MD[j];
      if (hi > room) hi = room;
      const dcost = base + dc[distSym(d)];
      if (hi - lo > LONG) {
        // wide range: every length up to lo+15, then the last length of each length-code bucket (the furthest
        // reach at each cost) and the maximal one
        for (let l = lo; l < lo + 16; l++) {
          const t = dcost + lenc[l];
          if (t < cost[k + l]) { cost[k + l] = t; fromLen[k + l] = l; fromDist[k + l] = d; }
        }
        for (let e = 0; e < BUCKET_END.length; e++) {
          const l = BUCKET_END[e];
          if (l < lo + 16) continue;
          if (l >= hi) break;
          const t = dcost + lenc[l];
          if (t < cost[k + l]) { cost[k + l] = t; fromLen[k + l] = l; fromDist[k + l] = d; }
        }
        const t = dcost + lenc[hi];
        if (t < cost[k + hi]) { cost[k + hi] = t; fromLen[k + hi] = hi; fromDist[k + hi] = d; }
      } else {
        for (let l = lo; l <= hi; l++) {
          const t = dcost + lenc[l];
          if (t < cost[k + l]) { cost[k + l] = t; fromLen[k + l] = l; fromDist[k + l] = d; }
        }
      }
      lo = hi + 1;
      if (lo > room) break;
    }
  }
  // backtrack
  let count = 0;
  for (let k = n; k > 0; k -= fromLen[k]) count++;
  const lens = new Uint16Array(count), dists = new Uint16Array(count);
  let q = count;
  for (let k = n; k > 0; k -= fromLen[k]) { q--; lens[q] = fromLen[k]; dists[q] = fromDist[k]; }
  return { lens, dists, count };
}

function stats(data: Uint8Array, start: number, lens: Uint16Array, dists: Uint16Array, from: number, to: number) {
  const ll = new Uint32Array(286), dd = new Uint32Array(30);
  let p = start;
  for (let i = 0; i < from; i++) p += lens[i];
  for (let i = from; i < to; i++) {
    if (lens[i] === 1) ll[data[p]]++;
    else { ll[257 + LEN_SYM[lens[i]]]++; dd[distSym(dists[i])]++; }
    p += lens[i];
  }
  ll[256] = 1;
  return { ll, dd };
}

// ---------- block cost & writing ----------
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

function rleLengths(lens: Uint8Array): { sym: number[]; extra: number[] } {
  const sym: number[] = [], extra: number[] = [];
  let i = 0;
  while (i < lens.length) {
    const v = lens[i];
    let run = 1;
    while (i + run < lens.length && lens[i + run] === v) run++;
    if (v === 0 && run >= 3) {
      let r = run;
      while (r >= 3) {
        if (r >= 11) { const t = Math.min(138, r); sym.push(18); extra.push(t - 11); r -= t; }
        else { sym.push(17); extra.push(r - 3); r -= r; }
      }
      for (let k = 0; k < r; k++) { sym.push(0); extra.push(0); }
    } else if (v !== 0 && run >= 4) {
      sym.push(v); extra.push(0);
      let r = run - 1;
      while (r >= 3) { const t = Math.min(6, r); sym.push(16); extra.push(t - 3); r -= t; }
      for (let k = 0; k < r; k++) { sym.push(v); extra.push(0); }
    } else {
      for (let k = 0; k < run; k++) { sym.push(v); extra.push(0); }
    }
    i += run;
  }
  return { sym, extra };
}

interface Header { llLen: Uint8Array; dLen: Uint8Array; hlit: number; hdist: number; hclen: number; clLen: Uint8Array; rle: { sym: number[]; extra: number[] }; bits: number }

function header(ll: Uint32Array, dd: Uint32Array): Header {
  const llLen = codeLengths(ll, 15);
  let dLen = codeLengths(dd, 15);
  let nd = 0;
  for (let i = 0; i < 30; i++) if (dLen[i]) nd++;
  if (nd === 0) { dLen = new Uint8Array(30); dLen[0] = 1; }
  let hlit = 286; while (hlit > 257 && llLen[hlit - 1] === 0) hlit--;
  let hdist = 30; while (hdist > 1 && dLen[hdist - 1] === 0) hdist--;
  const all = new Uint8Array(hlit + hdist);
  all.set(llLen.subarray(0, hlit), 0);
  all.set(dLen.subarray(0, hdist), hlit);
  const rle = rleLengths(all);
  const clf = new Uint32Array(19);
  for (const s of rle.sym) clf[s]++;
  const clLen = codeLengths(clf, 7);
  let hclen = 19; while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  let bits = 14 + 3 * hclen;
  for (let i = 0; i < rle.sym.length; i++) {
    const s = rle.sym[i];
    bits += clLen[s] + (s === 16 ? 2 : s === 17 ? 3 : s === 18 ? 7 : 0);
  }
  return { llLen, dLen, hlit, hdist, hclen, clLen, rle, bits };
}

function blockBits(ll: Uint32Array, dd: Uint32Array): number {
  const h = header(ll, dd);
  let bits = 3 + h.bits;
  for (let s = 0; s < 286; s++) if (ll[s]) bits += ll[s] * (h.llLen[s] + (s > 256 ? LEN_EXTRA[s - 257] : 0));
  for (let s = 0; s < 30; s++) if (dd[s]) bits += dd[s] * (h.dLen[s] + DIST_EXTRA[s]);
  return bits;
}

function writeBlock(w: Bits, data: Uint8Array, pos: number, lens: Uint16Array, dists: Uint16Array, from: number, to: number, final: boolean): number {
  const { ll, dd } = statsFrom(data, pos, lens, dists, from, to);
  const h = header(ll, dd);
  w.put(final ? 1 : 0, 1);
  w.put(2, 2);
  w.put(h.hlit - 257, 5);
  w.put(h.hdist - 1, 5);
  w.put(h.hclen - 4, 4);
  for (let i = 0; i < h.hclen; i++) w.put(h.clLen[CL_ORDER[i]], 3);
  const clCodes = canonical(h.clLen);
  for (let i = 0; i < h.rle.sym.length; i++) {
    const s = h.rle.sym[i];
    w.put(clCodes[s], h.clLen[s]);
    if (s === 16) w.put(h.rle.extra[i], 2);
    else if (s === 17) w.put(h.rle.extra[i], 3);
    else if (s === 18) w.put(h.rle.extra[i], 7);
  }
  const llc = canonical(h.llLen), dcd = canonical(h.dLen);
  let p = pos;
  for (let i = from; i < to; i++) {
    const l = lens[i];
    if (l === 1) { w.put(llc[data[p]], h.llLen[data[p]]); }
    else {
      const ls = LEN_SYM[l];
      w.put(llc[257 + ls], h.llLen[257 + ls]);
      if (LEN_EXTRA[ls]) w.put(l - LEN_BASE[ls], LEN_EXTRA[ls]);
      const d = dists[i];
      const ds = distSym(d);
      w.put(dcd[ds], h.dLen[ds]);
      if (DIST_EXTRA[ds]) w.put(d - DIST_BASE[ds], DIST_EXTRA[ds]);
    }
    p += l;
  }
  w.put(llc[256], h.llLen[256]);
  return p;
}

function statsFrom(data: Uint8Array, pos: number, lens: Uint16Array, dists: Uint16Array, from: number, to: number) {
  const ll = new Uint32Array(286), dd = new Uint32Array(30);
  let p = pos;
  for (let i = from; i < to; i++) {
    if (lens[i] === 1) ll[data[p]]++;
    else { ll[257 + LEN_SYM[lens[i]]]++; dd[distSym(dists[i])]++; }
    p += lens[i];
  }
  ll[256]++;
  return { ll, dd };
}

// ---------- block splitting over a parse ----------
/** Prefix-stat arrays so any [from,to) range's stats are cheap: sampled at points. */
function splitPoints(data: Uint8Array, lens: Uint16Array, dists: Uint16Array, count: number, maxBlocks: number): number[] {
  // byte position of each item
  const posOf = new Int32Array(count + 1);
  for (let i = 0; i < count; i++) posOf[i + 1] = posOf[i] + lens[i];
  const cost = (a: number, b: number) => { const s = statsFrom(data, posOf[a], lens, dists, a, b); return blockBits(s.ll, s.dd); };
  let blocks: [number, number][] = [[0, count]];
  const done = new Set<string>();
  let progress = true;
  while (progress && blocks.length < maxBlocks) {
    progress = false;
    const next: [number, number][] = [];
    for (const [a, b] of blocks) {
      const key = a + ':' + b;
      if (done.has(key) || b - a < 2000 || next.length + 1 >= maxBlocks + 1) { next.push([a, b]); continue; }
      const whole = cost(a, b);
      // coarse search over 9 candidate cut points, then refine around the best
      let lo = a + 1, hi = b - 1, bestCut = -1, bestCost = whole;
      for (let round = 0; round < 3 && hi - lo > 50; round++) {
        let roundBest = -1, roundCost = Infinity;
        for (let k = 1; k <= 9; k++) {
          const cut = lo + Math.floor(((hi - lo) * k) / 10);
          const c = cost(a, cut) + cost(cut, b);
          if (c < roundCost) { roundCost = c; roundBest = cut; }
        }
        if (roundCost < bestCost) { bestCost = roundCost; bestCut = roundBest; }
        const span = Math.floor((hi - lo) / 10);
        lo = Math.max(a + 1, roundBest - span);
        hi = Math.min(b - 1, roundBest + span);
      }
      if (bestCut > 0 && bestCost < whole - 64) {
        next.push([a, bestCut], [bestCut, b]);
        progress = true;
      } else {
        done.add(key);
        next.push([a, b]);
      }
    }
    blocks = next;
  }
  return blocks.map(([a, b]) => posOf[b]).slice(0, -1); // byte boundaries
}

// ---------- adler32 ----------
function adler32(d: Uint8Array): number {
  let a = 1, b = 0;
  for (let i = 0; i < d.length;) {
    const end = Math.min(d.length, i + 5552);
    for (; i < end; i++) { a += d[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

export interface Options { chain: number; iterations: number; maxBlocks: number; extra?: number[] }

/** zlib stream of `data`, optimally parsed. */
export function zopfliZlib(data: Uint8Array, opt: Options): Uint8Array {
  const n = data.length;
  const m = findMatches(data, opt.chain, opt.extra ?? []);
  // pass 1: whole-stream parse with a generic model, then iterate globally once to get a decent parse for splitting
  let c = initialCosts();
  const p = GREEDY ? greedy(m, n) : parse(data, m, 0, n, c);
  {
    const s = stats(data, 0, p.lens, p.dists, 0, p.count);
    c = costsFromStats(s.ll, s.dd);
  }
  const cuts = splitPoints(data, p.lens, p.dists, p.count, opt.maxBlocks);
  const bounds = [0, ...cuts, n];
  const w = new Bits(Math.max(1024, n >> 2));
  w.put(0x78, 8); w.put(0xda, 8);
  for (let bi = 0; bi + 1 < bounds.length; bi++) {
    const a = bounds[bi], b = bounds[bi + 1];
    // iterate this block's own parse against its own statistics; keep the best by real block size
    let cc = c;
    let best: { lens: Uint16Array; dists: Uint16Array; count: number } | null = null;
    let bestBits = Infinity;
    for (let it = 0; it < opt.iterations; it++) {
      const q = parse(data, m, a, b, cc);
      const s = statsFrom(data, a, q.lens, q.dists, 0, q.count);
      const bits = blockBits(s.ll, s.dd);
      if (bits < bestBits) { bestBits = bits; best = q; }
      cc = costsFromStats(s.ll, s.dd);
    }
    writeBlock(w, data, a, best!.lens, best!.dists, 0, best!.count, bi + 2 === bounds.length);
  }
  const body = w.flush();
  const out = new Uint8Array(body.length + 4);
  out.set(body);
  const ad = adler32(data);
  out[body.length] = ad >>> 24; out[body.length + 1] = (ad >>> 16) & 255; out[body.length + 2] = (ad >>> 8) & 255; out[body.length + 3] = ad & 255;
  return out;
}
