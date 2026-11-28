// png-squeeze entry: rewrites each stored RGBA screenshot as the smallest lossless PNG it finds.
// Pipeline per image: decode -> pick the leanest colour type (palette, grey, grey+alpha, RGB, RGBA)
// -> try several row-filter strategies -> deflate each with a few zlib settings -> keep the smallest.
// Deterministic: the set of trials is fixed by the image content, never by the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync, inflateSync, constants as Z } from 'node:zlib';
import { zopfliZlib } from './deflate.ts';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- PNG container ----------
const CRC = new Int32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  CRC[n] = c;
}
function crc32(b: Uint8Array): number {
  let c = -1;
  for (let i = 0; i < b.length; i++) c = CRC[(c ^ b[i]) & 255] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}
function chunk(type: string, data: Uint8Array): Buffer {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, 'latin1');
  out.set(data, 8);
  out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
  return out;
}
const SIG = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
function png(w: number, h: number, ct: number, idat: Uint8Array, plte?: Uint8Array, trns?: Uint8Array): Buffer {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8;
  ihdr[9] = ct;
  const parts = [SIG, chunk('IHDR', ihdr)];
  if (plte) parts.push(chunk('PLTE', plte));
  if (trns && trns.length) parts.push(chunk('tRNS', trns));
  parts.push(chunk('IDAT', idat), chunk('IEND', new Uint8Array(0)));
  return Buffer.concat(parts);
}

// Input is a stored RGBA PNG with unfiltered rows, but decode filters anyway to be safe.
function decode(buf: Buffer): { w: number; h: number; rgba: Uint8Array } {
  let p = 8;
  let w = 0, h = 0, ct = 6;
  const idats: Buffer[] = [];
  while (p < buf.length) {
    const len = buf.readUInt32BE(p);
    const type = buf.toString('latin1', p + 4, p + 8);
    const data = buf.subarray(p + 8, p + 8 + len);
    if (type === 'IHDR') { w = data.readUInt32BE(0); h = data.readUInt32BE(4); ct = data[9]; }
    else if (type === 'IDAT') idats.push(data);
    p += 12 + len;
  }
  if (ct !== 6) throw new Error('expected RGBA input');
  const raw = inflateSync(Buffer.concat(idats));
  const stride = w * 4;
  const rgba = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const dst = y * stride;
    for (let x = 0; x < stride; x++) {
      const a = x >= 4 ? rgba[dst + x - 4] : 0;
      const b = y > 0 ? rgba[dst - stride + x] : 0;
      const c = x >= 4 && y > 0 ? rgba[dst - stride + x - 4] : 0;
      let v = raw[src + x];
      if (f === 1) v += a;
      else if (f === 2) v += b;
      else if (f === 3) v += (a + b) >> 1;
      else if (f === 4) v += paeth(a, b, c);
      rgba[dst + x] = v & 255;
    }
  }
  return { w, h, rgba };
}

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

// ---------- colour-type reduction ----------
interface Plan { ct: number; bpp: number; samples: Uint8Array; plte?: Uint8Array; trns?: Uint8Array; tag: string }

function reductions(w: number, h: number, rgba: Uint8Array): Plan[] {
  const n = w * h;
  let opaque = true, grey = true;
  for (let i = 0; i < n; i++) {
    const r = rgba[i * 4], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2], a = rgba[i * 4 + 3];
    if (a !== 255) opaque = false;
    if (r !== g || g !== b) grey = false;
  }
  // colour count (stop past 256)
  const index = new Map<number, number>();
  const colours: number[] = [];
  const counts: number[] = [];
  const view = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  const idx = new Uint8Array(n);
  let paletteOk = true;
  for (let i = 0; i < n; i++) {
    const v = view[i];
    let k = index.get(v);
    if (k === undefined) {
      if (colours.length === 256) { paletteOk = false; break; }
      k = colours.length;
      index.set(v, k);
      colours.push(v);
      counts.push(0);
    }
    counts[k]++;
    idx[i] = k;
  }

  const plans: Plan[] = [];
  if (paletteOk) {
    // Several palette orders; index image is remapped for each. Transparent entries first so tRNS is short.
    const orders: [string, number[]][] = [];
    const ids = colours.map((_, i) => i);
    const alphaOf = (v: number) => (v >>> 24) & 255;
    const lum = (v: number) => 299 * (v & 255) + 587 * ((v >>> 8) & 255) + 114 * ((v >>> 16) & 255);
    const transFirst = (a: number, b: number) => (alphaOf(a) === 255 ? 1 : 0) - (alphaOf(b) === 255 ? 1 : 0);
    orders.push(['pal-freq', [...ids].sort((a, b) => transFirst(colours[a], colours[b]) || counts[b] - counts[a] || a - b)]);
    orders.push(['pal-lum', [...ids].sort((a, b) => transFirst(colours[a], colours[b]) || lum(colours[a]) - lum(colours[b]) || a - b)]);
    orders.push(['pal-first', [...ids].sort((a, b) => transFirst(colours[a], colours[b]) || a - b)]);
    for (const [tag, order] of orders) {
      const remap = new Uint8Array(256);
      order.forEach((old, neu) => { remap[old] = neu; });
      const samples = new Uint8Array(n);
      for (let i = 0; i < n; i++) samples[i] = remap[idx[i]];
      const plte = new Uint8Array(order.length * 3);
      let lastTrans = -1;
      const alphas = new Uint8Array(order.length);
      order.forEach((old, neu) => {
        const v = colours[old];
        plte[neu * 3] = v & 255; plte[neu * 3 + 1] = (v >>> 8) & 255; plte[neu * 3 + 2] = (v >>> 16) & 255;
        alphas[neu] = alphaOf(v);
        if (alphas[neu] !== 255) lastTrans = neu;
      });
      plans.push({ ct: 3, bpp: 1, samples, plte, trns: alphas.subarray(0, lastTrans + 1), tag });
    }
  }
  if (grey && opaque) {
    const s = new Uint8Array(n);
    for (let i = 0; i < n; i++) s[i] = rgba[i * 4];
    plans.push({ ct: 0, bpp: 1, samples: s, tag: 'grey' });
  } else if (grey) {
    const s = new Uint8Array(n * 2);
    for (let i = 0; i < n; i++) { s[i * 2] = rgba[i * 4]; s[i * 2 + 1] = rgba[i * 4 + 3]; }
    plans.push({ ct: 4, bpp: 2, samples: s, tag: 'grey-alpha' });
  }
  if (opaque && !grey) {
    const s = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) { s[i * 3] = rgba[i * 4]; s[i * 3 + 1] = rgba[i * 4 + 1]; s[i * 3 + 2] = rgba[i * 4 + 2]; }
    plans.push({ ct: 2, bpp: 3, samples: s, tag: 'rgb' });
  }
  if (!opaque && !grey) plans.push({ ct: 6, bpp: 4, samples: rgba, tag: 'rgba' });
  return plans;
}

// ---------- filtering ----------
function filterRow(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array, o: number) {
  const len = cur.length;
  out[o] = type;
  for (let x = 0; x < len; x++) {
    const a = x >= bpp ? cur[x - bpp] : 0;
    const b = prev ? prev[x] : 0;
    const c = prev && x >= bpp ? prev[x - bpp] : 0;
    let v = cur[x];
    if (type === 1) v -= a;
    else if (type === 2) v -= b;
    else if (type === 3) v -= (a + b) >> 1;
    else if (type === 4) v -= paeth(a, b, c);
    out[o + 1 + x] = v & 255;
  }
}

type Chooser = 'none' | 'sub' | 'up' | 'avg' | 'paeth' | 'minsum' | 'entropy' | 'bigrams' | 'brute';

function filtered(p: Plan, w: number, h: number, how: Chooser): Uint8Array {
  const stride = w * p.bpp;
  const out = new Uint8Array(h * (stride + 1));
  const trial = new Uint8Array(stride + 1);
  const hist = new Uint32Array(256);
  const seen = new Uint8Array(65536);
  for (let y = 0; y < h; y++) {
    const cur = p.samples.subarray(y * stride, (y + 1) * stride);
    const prev = y > 0 ? p.samples.subarray((y - 1) * stride, y * stride) : null;
    const o = y * (stride + 1);
    const fixed = { none: 0, sub: 1, up: 2, avg: 3, paeth: 4 } as Record<string, number>;
    if (how in fixed) { filterRow(fixed[how], cur, prev, p.bpp, out, o); continue; }
    if (how === 'brute') {
      // each row's filter by what zlib spends on it after the last 8 KiB already written
      const dict = out.subarray(Math.max(0, o - 8192), o);
      let bt = 0, bs = Infinity;
      for (let t = 0; t < 5; t++) {
        filterRow(t, cur, prev, p.bpp, trial, 0);
        const sz = deflateSync(trial, dict.length ? { level: 1, memLevel: 9, dictionary: dict } : { level: 1, memLevel: 9 }).length;
        if (sz < bs) { bs = sz; bt = t; }
      }
      filterRow(bt, cur, prev, p.bpp, out, o);
      continue;
    }
    let best = -1, bestCost = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, p.bpp, trial, 0);
      let cost = 0;
      if (how === 'minsum') {
        for (let x = 1; x <= stride; x++) { const v = trial[x]; cost += v < 128 ? v : 256 - v; }
      } else if (how === 'entropy') {
        hist.fill(0);
        for (let x = 1; x <= stride; x++) hist[trial[x]]++;
        for (let k = 0; k < 256; k++) if (hist[k]) cost -= hist[k] * Math.log2(hist[k] / stride);
      } else {
        // distinct byte pairs: proxy for how many new LZ77 contexts a row introduces
        let distinct = 0;
        const touched: number[] = [];
        for (let x = 2; x <= stride; x++) {
          const k = (trial[x - 1] << 8) | trial[x];
          if (!seen[k]) { seen[k] = 1; distinct++; touched.push(k); }
        }
        for (const k of touched) seen[k] = 0;
        cost = distinct;
      }
      if (cost < bestCost) { bestCost = cost; best = t; }
    }
    filterRow(best, cur, prev, p.bpp, out, o);
  }
  return out;
}

// ---------- search ----------
function z(data: Uint8Array, strategy: number, level = 9): Buffer {
  return deflateSync(data, { level, memLevel: 9, windowBits: 15, strategy });
}

const CHAIN = 128;
const ITERS = 3;
const RANK_LEVEL = 6;
const TOPK = 1;

function squeeze(rgba: Uint8Array, w: number, h: number): Buffer {
  const plans = reductions(w, h, rgba);
  // stage 1: rank (plan, filter) candidates by zlib size
  const cands: { p: Plan; data: Uint8Array; size: number; idat: Buffer }[] = [];
  for (const p of plans) {
    // palettes always won unfiltered in testing; channel forms try three row-filter strategies
    const choosers: Chooser[] = p.ct === 3 ? ['none'] : ['none', 'bigrams', 'brute'];
    for (const how of choosers) {
      const data = filtered(p, w, h, how);
      const idat = z(data, Z.Z_DEFAULT_STRATEGY, RANK_LEVEL);
      cands.push({ p, data, size: idat.length, idat });
    }
  }
  cands.sort((x, y) => x.size - y.size);
  let best = png(w, h, cands[0].p.ct, cands[0].idat, cands[0].p.plte, cands[0].p.trns);
  // stage 2: optimal-parse deflate on the best few; verified by inflating before use
  for (const c of cands.slice(0, TOPK)) {
    // fixed candidate distances: the same byte 1 to 4 rows above
    const st = w * c.p.bpp + 1;
    const zz = zopfliZlib(c.data, { chain: CHAIN, iterations: ITERS, maxBlocks: 16, extra: [st, 2 * st, 3 * st, 4 * st] });
    let ok = false;
    try { ok = Buffer.compare(inflateSync(zz), Buffer.from(c.data.buffer, c.data.byteOffset, c.data.length)) === 0; } catch { ok = false; }
    if (!ok) continue;
    const file = png(w, h, c.p.ct, zz, c.p.plte, c.p.trns);
    if (file.length < best.length) best = file;
  }
  return best;
}

for (const id of readdirSync(I).sort()) {
  const { w, h, rgba } = decode(readFileSync(join(I, id, 'image.png')));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), squeeze(rgba, w, h));
}
