// The whole tracking step in the browser on WebGPU: onnxruntime-web runs the networks and the
// image-side glue graphs (tools/export_onnx.py); the WGSL kernels below are the tile renderer of
// tiles.py (canvas, per-shape pooled flow moments and visible weight, exact removal cost) and the
// nearest-shape search of net.knn. Per-shape arithmetic (affine fit, features, corrections,
// candidate decoding, keep rules) runs in JS on small tables. Shapes: rect (0) and ellipse (1).
// Shape layout as in the Python code: 13 floats [type, cx, cy, rx, ry, ang, 0, 0, 0, r, g, b, a];
// clip rectangles 4 floats [x0, y0, x1, y1] in 512-px units.
// TRACKER_BEGIN
const TR = (() => {
const S = 512, W13 = 13, T = 16;

const COV = /* wgsl */ `
fn cov(s0: vec4f, s1: vec4f, s3: vec4f, X: vec2f, sc: f32) -> f32 {
  let d = X - s0.yz;
  let cs = s3.z; let sn = s3.w;   // cos and sin of the angle, from JS (exact float32)
  let l = vec2f(d.x * cs + d.y * sn, -d.x * sn + d.y * cs);
  if (s0.x < 0.5) {
    let q = l * sc; let h = vec2f(s0.w, s1.x) * sc;
    let ov = clamp(min(h, q + 0.5) - max(-h, q - 0.5), vec2f(0.0), vec2f(1.0));
    return ov.x * ov.y;
  }
  let r = vec2f(s0.w, s1.x);
  let a = l / r;
  let k1 = length(a); let k2 = length(a / r);
  var dd = -min(r.x, r.y);
  if (k2 > 1e-8) { dd = (k1 - 1.0) * k1 / k2; }
  let thin = min(2.0 * r.x * sc, 1.0) * min(2.0 * r.y * sc, 1.0);
  return clamp(0.5 - dd * sc, 0.0, 1.0) * thin;
}
fn weight(sid: u32, X: vec2f, sc: f32) -> f32 {
  let s0 = shp[sid * 4u]; let s1 = shp[sid * 4u + 1u]; let s2 = shp[sid * 4u + 2u]; let s3 = shp[sid * 4u + 3u];
  if (X.x < s2.z || X.x >= s3.x || X.y < s2.w || X.y >= s3.y) { return 0.0; }
  return cov(s0, s1, s3, X, sc) * s2.y;
}
fn colour(sid: u32) -> vec3f { let s1 = shp[sid * 4u + 1u]; let s2 = shp[sid * 4u + 2u]; return vec3f(s1.z, s1.w, s2.x); }
`;
const HEAD = /* wgsl */ `
struct Prm { res: u32, nt: u32, bgMode: u32, nch: u32 }
@group(0) @binding(0) var<uniform> prm: Prm;
@group(0) @binding(1) var<storage, read> shp: array<vec4f>;
@group(0) @binding(2) var<storage, read> tstart: array<u32>;
@group(0) @binding(3) var<storage, read> pairs: array<u32>;
`;
const SH_CANVAS = HEAD + /* wgsl */ `
@group(0) @binding(4) var<storage, read> bg: array<f32>;
@group(0) @binding(5) var<storage, read_write> outc: array<f32>;
` + COV + /* wgsl */ `
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) li: vec3u) {
  let res = prm.res; let tile = wg.y * prm.nt + wg.x;
  let px = wg.x * 16u + li.x; let py = wg.y * 16u + li.y;
  let sc = f32(res) / 512.0; let st = 512.0 / f32(res);
  let X = vec2f((f32(px) + 0.5) * st, (f32(py) + 0.5) * st);
  let pl = res * res; let p = py * res + px;
  var acc = vec3f(1.0);
  if (prm.bgMode == 1u) { acc = vec3f(bg[p], bg[pl + p], bg[2u * pl + p]); }
  for (var i = tstart[tile]; i < tstart[tile + 1u]; i++) {
    let sid = pairs[i]; let w = weight(sid, X, sc);
    acc = acc * (1.0 - w) + colour(sid) * w;
  }
  outc[p] = acc.x; outc[pl + p] = acc.y; outc[2u * pl + p] = acc.z;
}`;
// per pair: sum over the tile's pixels of contrib * field_k, contrib = w * transmittance above.
// fields: nch 1 -> [1]; nch 12 -> [1 x y xx xy yy u v xu yu xv yv] (warp.flow_moments)
const SH_POOL = (nch) => HEAD + /* wgsl */ `
@group(0) @binding(4) var<storage, read> flow: array<f32>;
@group(0) @binding(5) var<storage, read_write> outp: array<f32>;
var<workgroup> red: array<f32, ${256 * nch}>;
var<workgroup> rng: vec2u;
` + COV + /* wgsl */ `
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) li: vec3u, @builtin(local_invocation_index) lx: u32) {
  let res = prm.res; let tile = wg.y * prm.nt + wg.x;
  let px = wg.x * 16u + li.x; let py = wg.y * 16u + li.y;
  let sc = f32(res) / 512.0; let st = 512.0 / f32(res);
  let X = vec2f((f32(px) + 0.5) * st, (f32(py) + 0.5) * st);
  let pl = res * res; let p = py * res + px;
  if (lx == 0u) { rng = vec2u(tstart[tile], tstart[tile + 1u]); }
  let r = workgroupUniformLoad(&rng);
  var f: array<f32, ${nch}>;
  f[0] = 1.0;
  ${nch === 12 ? `let u = flow[p]; let v = flow[pl + p];
  f[1] = X.x; f[2] = X.y; f[3] = X.x * X.x; f[4] = X.x * X.y; f[5] = X.y * X.y;
  f[6] = u; f[7] = v; f[8] = X.x * u; f[9] = X.y * u; f[10] = X.x * v; f[11] = X.y * v;` : ``}
  var Tr = 1.0;
  var i = r.y;
  loop {
    if (i <= r.x) { break; }
    i = i - 1u;
    let w = weight(pairs[i], X, sc);
    let c = w * Tr; Tr = Tr * (1.0 - w);
    for (var k = 0u; k < ${nch}u; k++) { red[lx * ${nch}u + k] = c * f[k]; }
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
      if (lx < s) { for (var k = 0u; k < ${nch}u; k++) { red[lx * ${nch}u + k] += red[(lx + s) * ${nch}u + k]; } }
      workgroupBarrier();
    }
    if (lx == 0u) { for (var k = 0u; k < ${nch}u; k++) { outp[i * ${nch}u + k] = red[k]; } }
    workgroupBarrier();
  }
}`;
// exact leave-one-out removal cost (tiles.removal_cost) and visible weight per pair
const SH_COST = HEAD + /* wgsl */ `
@group(0) @binding(4) var<storage, read> tgt: array<f32>;
@group(0) @binding(5) var<storage, read_write> scr: array<f32>;
@group(0) @binding(6) var<storage, read_write> outp: array<f32>;
var<workgroup> red: array<f32, 512>;
var<workgroup> rng: vec2u;
` + COV + /* wgsl */ `
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) li: vec3u, @builtin(local_invocation_index) lx: u32) {
  let res = prm.res; let tile = wg.y * prm.nt + wg.x;
  let px = wg.x * 16u + li.x; let py = wg.y * 16u + li.y;
  let sc = f32(res) / 512.0; let st = 512.0 / f32(res);
  let X = vec2f((f32(px) + 0.5) * st, (f32(py) + 0.5) * st);
  let pl = res * res; let p = py * res + px;
  if (lx == 0u) { rng = vec2u(tstart[tile], tstart[tile + 1u]); }
  let r = workgroupUniformLoad(&rng);
  var acc = vec3f(1.0);
  for (var i = r.x; i < r.y; i++) {          // bottom to top: U = composite below each slot
    let b = (i * 256u + lx) * 3u;
    scr[b] = acc.x; scr[b + 1u] = acc.y; scr[b + 2u] = acc.z;
    let sid = pairs[i]; let w = weight(sid, X, sc);
    acc = acc * (1.0 - w) + colour(sid) * w;
  }
  let res3 = acc - vec3f(tgt[p], tgt[pl + p], tgt[2u * pl + p]);
  var Tr = 1.0;
  var i = r.y;
  loop {                                      // top to bottom: contribution and cost
    if (i <= r.x) { break; }
    i = i - 1u;
    let sid = pairs[i]; let w = weight(sid, X, sc);
    let c = w * Tr; Tr = Tr * (1.0 - w);
    let b = (i * 256u + lx) * 3u;
    let d = c * (colour(sid) - vec3f(scr[b], scr[b + 1u], scr[b + 2u]));
    red[lx * 2u] = dot(d, d) - 2.0 * dot(d, res3);
    red[lx * 2u + 1u] = c;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
      if (lx < s) { red[lx * 2u] += red[(lx + s) * 2u]; red[lx * 2u + 1u] += red[(lx + s) * 2u + 1u]; }
      workgroupBarrier();
    }
    if (lx == 0u) { outp[i * 2u] = red[0]; outp[i * 2u + 1u] = red[1]; }
    workgroupBarrier();
  }
}`;
// render-error gradient per shape (net.grad_features): d mean((render - tgt)^2) / d params, by the same
// autograd path as tiles._composite (log-space transmittance clamped at 1 - 1e-6). Also writes the canvas.
const SH_GRAD = HEAD + /* wgsl */ `
@group(0) @binding(4) var<storage, read> tgt: array<f32>;
@group(0) @binding(5) var<storage, read_write> scr: array<f32>;
@group(0) @binding(6) var<storage, read_write> outp: array<f32>;
@group(0) @binding(7) var<storage, read_write> outc: array<f32>;
var<workgroup> red: array<f32, 2304>;
var<workgroup> rng: vec2u;
` + COV + /* wgsl */ `
struct CG { c: f32, g0: vec4f, g1: f32 }
fn covg(s0: vec4f, s1: vec4f, s3: vec4f, X: vec2f, sc: f32) -> CG {
  var o: CG; o.c = 0.0; o.g0 = vec4f(0.0); o.g1 = 0.0;
  let dx = X.x - s0.y; let dy = X.y - s0.z;
  let cs = s3.z; let sn = s3.w;
  let rx = s0.w; let ry = s1.x;
  if (s0.x < 0.5) {
    let lx = (dx * cs + dy * sn) * sc; let ly = (-dx * sn + dy * cs) * sc;
    let hw = rx * sc; let hh = ry * sc;
    let ix = min(hw, lx + 0.5) - max(-hw, lx - 0.5);
    let iy = min(hh, ly + 0.5) - max(-hh, ly - 0.5);
    let ox = clamp(ix, 0.0, 1.0); let oy = clamp(iy, 0.0, 1.0);
    o.c = ox * oy;
    let px = select(0.0, 1.0, ix >= 0.0 && ix <= 1.0); let py = select(0.0, 1.0, iy >= 0.0 && iy <= 1.0);
    let dxl = select(0.0, 1.0, lx + 0.5 < hw) - select(0.0, 1.0, lx - 0.5 > -hw);
    let dxh = select(0.0, 1.0, hw < lx + 0.5) + select(0.0, 1.0, -hw > lx - 0.5);
    let dyl = select(0.0, 1.0, ly + 0.5 < hh) - select(0.0, 1.0, ly - 0.5 > -hh);
    let dyh = select(0.0, 1.0, hh < ly + 0.5) + select(0.0, 1.0, -hh > ly - 0.5);
    let gl = oy * px * dxl; let gh = oy * px * dxh; let kl = ox * py * dyl; let kh = ox * py * dyh;
    o.g0 = vec4f(gl * (-cs * sc) + kl * (sn * sc), gl * (-sn * sc) + kl * (-cs * sc), gh * sc, kh * sc);
    o.g1 = gl * ly + kl * (-lx);
    return o;
  }
  let u = (dx * cs + dy * sn) / rx; let v = (-dx * sn + dy * cs) / ry;
  let k1 = sqrt(u * u + v * v); let k2 = sqrt(u * u / (rx * rx) + v * v / (ry * ry));
  var d = -min(rx, ry);
  if (k2 > 1e-8) { d = (k1 - 1.0) * k1 / k2; }
  let A = min(2.0 * rx * sc, 1.0); let B = min(2.0 * ry * sc, 1.0);
  let e = 0.5 - d * sc; let ce = clamp(e, 0.0, 1.0);
  o.c = ce * A * B;
  var dcd = 0.0;
  if (e >= 0.0 && e <= 1.0) { dcd = -sc * A * B; }
  if (k2 > 1e-8 && k1 > 0.0) {
    let d1 = (2.0 * k1 - 1.0) / k2; let d2 = -(k1 * k1 - k1) / (k2 * k2);
    let du = d1 * u / k1 + d2 * (u / (rx * rx)) / k2;
    let dv = d1 * v / k1 + d2 * (v / (ry * ry)) / k2;
    let erx = d2 * (-(u * u) / (rx * rx * rx)) / k2; let ery = d2 * (-(v * v) / (ry * ry * ry)) / k2;
    o.g0 = vec4f(du * (-cs / rx) + dv * (sn / ry), du * (-sn / rx) + dv * (-cs / ry), du * (-u / rx) + erx, dv * (-v / ry) + ery) * dcd;
    o.g1 = (du * (v * ry / rx) + dv * (-u * rx / ry)) * dcd;
  }
  if (2.0 * rx * sc <= 1.0) { o.g0.z += ce * B * 2.0 * sc; }
  if (2.0 * ry * sc <= 1.0) { o.g0.w += ce * A * 2.0 * sc; }
  return o;
}
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) li: vec3u, @builtin(local_invocation_index) lx: u32) {
  let res = prm.res; let tile = wg.y * prm.nt + wg.x;
  let px = wg.x * 16u + li.x; let py = wg.y * 16u + li.y;
  let sc = f32(res) / 512.0; let st = 512.0 / f32(res);
  let X = vec2f((f32(px) + 0.5) * st, (f32(py) + 0.5) * st);
  let pl = res * res; let p = py * res + px;
  if (lx == 0u) { rng = vec2u(tstart[tile], tstart[tile + 1u]); }
  let r = workgroupUniformLoad(&rng);
  var acc = vec3f(1.0);
  for (var i = r.x; i < r.y; i++) {
    let b = (i * 256u + lx) * 3u;
    scr[b] = acc.x; scr[b + 1u] = acc.y; scr[b + 2u] = acc.z;
    let sid = pairs[i]; let w = weight(sid, X, sc);
    acc = acc * (1.0 - w) + colour(sid) * w;
  }
  outc[p] = acc.x; outc[pl + p] = acc.y; outc[2u * pl + p] = acc.z;
  let rr = acc - vec3f(tgt[p], tgt[pl + p], tgt[2u * pl + p]);
  var Tc = 1.0;
  var i = r.y;
  loop {
    if (i <= r.x) { break; }
    i = i - 1u;
    let sid = pairs[i];
    let s0 = shp[sid * 4u]; let s1 = shp[sid * 4u + 1u]; let s2 = shp[sid * 4u + 2u]; let s3 = shp[sid * 4u + 3u];
    var ins = 1.0;
    if (X.x < s2.z || X.x >= s3.x || X.y < s2.w || X.y >= s3.y) { ins = 0.0; }
    let cg = covg(s0, s1, s3, X, sc);
    let al = s2.y;
    let w = cg.c * al * ins; let wc = min(w, 1.0 - 1e-6);
    let col = vec3f(s1.z, s1.w, s2.x);
    let b = (i * 256u + lx) * 3u;
    let U = vec3f(scr[b], scr[b + 1u], scr[b + 2u]);
    let ctb = w * Tc;
    var gw = Tc * dot(rr, col);
    if (w < 1.0 - 1e-6) { gw = Tc * dot(rr, col - U); }
    let gg = gw * al * ins;
    let q = lx * 9u;
    red[q] = gg * cg.g0.x; red[q + 1u] = gg * cg.g0.y; red[q + 2u] = gg * cg.g0.z; red[q + 3u] = gg * cg.g0.w; red[q + 4u] = gg * cg.g1;
    red[q + 5u] = gw * cg.c * ins; red[q + 6u] = rr.x * ctb; red[q + 7u] = rr.y * ctb; red[q + 8u] = rr.z * ctb;
    Tc = Tc * (1.0 - wc);
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
      if (lx < s) { for (var k = 0u; k < 9u; k++) { red[lx * 9u + k] += red[(lx + s) * 9u + k]; } }
      workgroupBarrier();
    }
    if (lx == 0u) { for (var k = 0u; k < 9u; k++) { outp[i * 9u + k] = red[k]; } }
    workgroupBarrier();
  }
}`;
// each shape's K nearest shapes by edge distance |c_i - c_j| - r_i - r_j (itself first)
const SH_KNN = /* wgsl */ `
struct Prm { n: u32, k: u32, a: u32, b: u32 }
@group(0) @binding(0) var<uniform> prm: Prm;
@group(0) @binding(1) var<storage, read> cr: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> outi: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; let n = prm.n; let K = prm.k;
  if (i >= n) { return; }
  var bd: array<f32, 32>; var bi: array<i32, 32>;
  for (var q = 0u; q < 32u; q++) { bd[q] = 3.0e38; bi[q] = 0; }
  let ci = cr[i];
  for (var j = 0u; j < n; j++) {
    let cj = cr[j];
    var d = distance(ci.xy, cj.xy) - ci.z - cj.z;
    if (j == i) { d = -1.0e9; }
    if (d < bd[K - 1u]) {
      var q = K - 1u;
      loop { if (q == 0u || bd[q - 1u] <= d) { break; } bd[q] = bd[q - 1u]; bi[q] = bi[q - 1u]; q = q - 1u; }
      bd[q] = d; bi[q] = i32(j);
    }
  }
  for (var q = 0u; q < K; q++) { outi[i * K + q] = bi[q]; }
}`;

// ---------------------------------------------------------------- shared tile planner & CPU renderer
function planTiles(C, clip, n, res) {
  const g = new Float32Array(Math.max(1, n) * 16);
  const nt = res / T, px = res / S;
  const t0x = new Int32Array(n), t0y = new Int32Array(n), t1x = new Int32Array(n), t1y = new Int32Array(n);
  const bx0 = new Int32Array(n), by0 = new Int32Array(n), bx1 = new Int32Array(n), by1 = new Int32Array(n);
  const cnt = new Uint32Array(nt * nt + 1);
  for (let i = 0; i < n; i++) {
    const o = i * W13, q = i * 16, c = i * 4;
    const ty = C[o], cx = C[o + 1], cy = C[o + 2], rx = C[o + 3], ry = C[o + 4];
    g[q] = ty; g[q + 1] = cx; g[q + 2] = cy; g[q + 3] = rx; g[q + 4] = ry; g[q + 5] = C[o + 5];
    g[q + 6] = C[o + 9]; g[q + 7] = C[o + 10]; g[q + 8] = C[o + 11]; g[q + 9] = C[o + 12];
    g[q + 10] = clip[c]; g[q + 11] = clip[c + 1]; g[q + 12] = clip[c + 2]; g[q + 13] = clip[c + 3];
    g[q + 14] = Math.cos(C[o + 5]); g[q + 15] = Math.sin(C[o + 5]);
    const r = ty < 0.5 ? Math.hypot(rx, ry) : Math.max(Math.abs(rx), Math.abs(ry));
    const lox = Math.max(cx - r, clip[c]) * px - 2, loy = Math.max(cy - r, clip[c + 1]) * px - 2;
    const hix = Math.min(cx + r, clip[c + 2]) * px + 2, hiy = Math.min(cy + r, clip[c + 3]) * px + 2;
    const a = Math.min(nt - 1, Math.max(0, Math.floor(lox / T))), b = Math.min(nt - 1, Math.max(0, Math.floor(loy / T)));
    const e = Math.min(nt - 1, Math.max(0, Math.ceil(hix / T) - 1)), f = Math.min(nt - 1, Math.max(0, Math.ceil(hiy / T) - 1));
    if (!(hix > lox && hiy > loy && e >= a && f >= b)) { t0x[i] = 1; t1x[i] = 0; bx0[i] = 1; bx1[i] = 0; continue; }
    t0x[i] = a; t0y[i] = b; t1x[i] = e; t1y[i] = f;
    bx0[i] = Math.max(0, Math.floor(lox)); by0[i] = Math.max(0, Math.floor(loy));
    bx1[i] = Math.min(res - 1, Math.ceil(hix)); by1[i] = Math.min(res - 1, Math.ceil(hiy));
    for (let y = b; y <= f; y++) for (let x = a; x <= e; x++) cnt[y * nt + x + 1]++;
  }
  for (let k = 0; k < nt * nt; k++) cnt[k + 1] += cnt[k];
  const P = cnt[nt * nt], pairs = new Uint32Array(Math.max(1, P)), fill = cnt.slice(0, nt * nt), sidOf = new Uint32Array(Math.max(1, P));
  for (let i = 0; i < n; i++) for (let y = t0y[i]; y <= t1y[i]; y++) for (let x = t0x[i]; x <= t1x[i]; x++) { const k = fill[y * nt + x]++; pairs[k] = i; }
  sidOf.set(pairs.subarray(0, P));
  return { res, nt, P, n, g, cnt, pairs, sidOf, bx0, by0, bx1, by1 };
}

function covCpu(g, q, Xx, Xy, sc) {
  const dx = Xx - g[q + 1], dy = Xy - g[q + 2], cs = g[q + 14], sn = g[q + 15], rx = g[q + 3], ry = g[q + 4];
  const lx = dx * cs + dy * sn, ly = -dx * sn + dy * cs;
  if (g[q] < 0.5) {
    const qx = lx * sc, hx = rx * sc;
    const ox = Math.min(1, Math.max(0, Math.min(hx, qx + 0.5) - Math.max(-hx, qx - 0.5)));
    if (ox <= 0) return 0;
    const qy = ly * sc, hy = ry * sc;
    const oy = Math.min(1, Math.max(0, Math.min(hy, qy + 0.5) - Math.max(-hy, qy - 0.5)));
    return ox * oy;
  }
  const ax = lx / rx, ay = ly / ry;
  const k1 = Math.hypot(ax, ay), k2 = Math.hypot(ax / rx, ay / ry);
  const dd = k2 > 1e-8 ? (k1 - 1) * k1 / k2 : -Math.min(rx, ry);
  const c = Math.min(1, Math.max(0, 0.5 - dd * sc));
  if (c <= 0) return 0;
  return c * Math.min(2 * rx * sc, 1) * Math.min(2 * ry * sc, 1);
}

class CpuRender {
  tmp(b) { return b; }
  freeTmp() {}
  async read(b) { return b; }
  prepare(C, clip, n, res) { return planTiles(C, clip, n, res); }
  canvas(pl, bg) {
    const res = pl.res, nt = pl.nt, pLen = res * res, sc = res / S, st = S / res;
    const out = new Float32Array(3 * pLen);
    if (bg) out.set(bg); else out.fill(1);
    const { g, cnt, pairs, bx0, by0, bx1, by1 } = pl;
    for (let ty = 0; ty < nt; ty++) {
      const ty0 = ty * T, ty1 = ty0 + T - 1;
      for (let tx = 0; tx < nt; tx++) {
        const tx0 = tx * T, tx1 = tx0 + T - 1, tile = ty * nt + tx, r0 = cnt[tile], r1 = cnt[tile + 1];
        for (let i = r0; i < r1; i++) {
          const sid = pairs[i], q = sid * 16, al = g[q + 9];
          if (al <= 0) continue;
          const x0 = Math.max(tx0, bx0[sid]), x1 = Math.min(tx1, bx1[sid]);
          const y0 = Math.max(ty0, by0[sid]), y1 = Math.min(ty1, by1[sid]);
          if (x1 < x0 || y1 < y0) continue;
          const cr = g[q + 6], cg = g[q + 7], cb = g[q + 8];
          const clx0 = g[q + 10], cly0 = g[q + 11], clx1 = g[q + 12], cly1 = g[q + 13];
          for (let py = y0; py <= y1; py++) {
            const Xy = (py + 0.5) * st;
            if (Xy < cly0 || Xy >= cly1) continue;
            const row = py * res;
            for (let px = x0; px <= x1; px++) {
              const Xx = (px + 0.5) * st;
              if (Xx < clx0 || Xx >= clx1) continue;
              const w = covCpu(g, q, Xx, Xy, sc) * al;
              if (w <= 0) continue;
              const p = row + px, iw = 1 - w;
              out[p] = out[p] * iw + cr * w;
              out[pLen + p] = out[pLen + p] * iw + cg * w;
              out[2 * pLen + p] = out[2 * pLen + p] * iw + cb * w;
            }
          }
        }
      }
    }
    return out;
  }
  async pooled(pl, flowBuf) {
    const res = pl.res, nt = pl.nt, pLen = res * res, sc = res / S, st = S / res;
    const nch = flowBuf ? 12 : 1, m = new Float32Array(pl.n * nch), Tr = new Float32Array(256);
    const { g, cnt, pairs, bx0, by0, bx1, by1 } = pl;
    for (let ty = 0; ty < nt; ty++) {
      const ty0 = ty * T, ty1 = ty0 + T - 1;
      for (let tx = 0; tx < nt; tx++) {
        const tx0 = tx * T, tx1 = tx0 + T - 1, tile = ty * nt + tx, r0 = cnt[tile], r1 = cnt[tile + 1];
        if (r0 >= r1) continue;
        Tr.fill(1);
        for (let i = r1 - 1; i >= r0; i--) {
          const sid = pairs[i], q = sid * 16, al = g[q + 9];
          if (al <= 0) continue;
          const x0 = Math.max(tx0, bx0[sid]), x1 = Math.min(tx1, bx1[sid]);
          const y0 = Math.max(ty0, by0[sid]), y1 = Math.min(ty1, by1[sid]);
          if (x1 < x0 || y1 < y0) continue;
          const clx0 = g[q + 10], cly0 = g[q + 11], clx1 = g[q + 12], cly1 = g[q + 13];
          const mo = sid * nch;
          if (nch === 1) {
            let s0 = 0;
            for (let py = y0; py <= y1; py++) {
              const Xy = (py + 0.5) * st;
              if (Xy < cly0 || Xy >= cly1) continue;
              const lrow = (py - ty0) * T;
              for (let px = x0; px <= x1; px++) {
                const Xx = (px + 0.5) * st;
                if (Xx < clx0 || Xx >= clx1) continue;
                const w = covCpu(g, q, Xx, Xy, sc) * al;
                if (w <= 0) continue;
                const pix = lrow + (px - tx0), tr = Tr[pix];
                s0 += w * tr; Tr[pix] = tr * (1 - w);
              }
            }
            m[mo] += s0;
          } else {
            let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0, s8 = 0, s9 = 0, s10 = 0, s11 = 0;
            for (let py = y0; py <= y1; py++) {
              const Xy = (py + 0.5) * st;
              if (Xy < cly0 || Xy >= cly1) continue;
              const lrow = (py - ty0) * T, grow = py * res;
              for (let px = x0; px <= x1; px++) {
                const Xx = (px + 0.5) * st;
                if (Xx < clx0 || Xx >= clx1) continue;
                const w = covCpu(g, q, Xx, Xy, sc) * al;
                if (w <= 0) continue;
                const pix = lrow + (px - tx0), tr = Tr[pix], c = w * tr;
                Tr[pix] = tr * (1 - w);
                const p = grow + px, u = flowBuf[p], v = flowBuf[pLen + p];
                s0 += c; s1 += c * Xx; s2 += c * Xy;
                s3 += c * Xx * Xx; s4 += c * Xx * Xy; s5 += c * Xy * Xy;
                s6 += c * u; s7 += c * v;
                s8 += c * Xx * u; s9 += c * Xy * u; s10 += c * Xx * v; s11 += c * Xy * v;
              }
            }
            m[mo] += s0; m[mo + 1] += s1; m[mo + 2] += s2; m[mo + 3] += s3; m[mo + 4] += s4; m[mo + 5] += s5;
            m[mo + 6] += s6; m[mo + 7] += s7; m[mo + 8] += s8; m[mo + 9] += s9; m[mo + 10] += s10; m[mo + 11] += s11;
          }
        }
      }
    }
    if (nch === 1) { const kk = (S / res) ** 2; for (let i = 0; i < pl.n; i++) m[i] *= kk; }
    return m;
  }
  async cost(pl, tgtBuf) {
    const res = pl.res, nt = pl.nt, pLen = res * res, sc = res / S, st = S / res, kk = (S / res) ** 2;
    const cost = new Float32Array(pl.n), vis = new Float32Array(pl.n);
    const acc = new Float32Array(256 * 3), res3 = new Float32Array(256 * 3), Tr = new Float32Array(256);
    let scr = new Float32Array(256 * 3 * 32);
    const { g, cnt, pairs, bx0, by0, bx1, by1 } = pl;
    for (let ty = 0; ty < nt; ty++) {
      const ty0 = ty * T, ty1 = ty0 + T - 1;
      for (let tx = 0; tx < nt; tx++) {
        const tx0 = tx * T, tx1 = tx0 + T - 1, tile = ty * nt + tx, r0 = cnt[tile], r1 = cnt[tile + 1], cntTile = r1 - r0;
        if (cntTile <= 0) continue;
        if (scr.length < cntTile * 256 * 3) scr = new Float32Array(cntTile * 256 * 3);
        acc.fill(1);
        for (let k = 0; k < cntTile; k++) {
          const sid = pairs[r0 + k], q = sid * 16, al = g[q + 9];
          const x0 = Math.max(tx0, bx0[sid]), x1 = Math.min(tx1, bx1[sid]);
          const y0 = Math.max(ty0, by0[sid]), y1 = Math.min(ty1, by1[sid]);
          if (x1 < x0 || y1 < y0) continue;
          const cr = g[q + 6], cg = g[q + 7], cb = g[q + 8];
          const clx0 = g[q + 10], cly0 = g[q + 11], clx1 = g[q + 12], cly1 = g[q + 13];
          const base = k * 768;
          for (let py = y0; py <= y1; py++) {
            const Xy = (py + 0.5) * st, lrow = (py - ty0) * T, insY = Xy >= cly0 && Xy < cly1;
            for (let px = x0; px <= x1; px++) {
              const pix = lrow + (px - tx0), ap = pix * 3, sp = base + ap;
              const a0 = acc[ap], a1 = acc[ap + 1], a2 = acc[ap + 2];
              scr[sp] = a0; scr[sp + 1] = a1; scr[sp + 2] = a2;
              if (!insY || al <= 0) continue;
              const Xx = (px + 0.5) * st;
              if (Xx < clx0 || Xx >= clx1) continue;
              const w = covCpu(g, q, Xx, Xy, sc) * al;
              if (w <= 0) continue;
              const iw = 1 - w;
              acc[ap] = a0 * iw + cr * w; acc[ap + 1] = a1 * iw + cg * w; acc[ap + 2] = a2 * iw + cb * w;
            }
          }
        }
        for (let ly = 0; ly < T; ly++) {
          const grow = (ty0 + ly) * res + tx0, lrow = ly * T;
          for (let lx = 0; lx < T; lx++) {
            const pix = lrow + lx, p = grow + lx, ap = pix * 3;
            res3[ap] = acc[ap] - tgtBuf[p];
            res3[ap + 1] = acc[ap + 1] - tgtBuf[pLen + p];
            res3[ap + 2] = acc[ap + 2] - tgtBuf[2 * pLen + p];
          }
        }
        Tr.fill(1);
        for (let k = cntTile - 1; k >= 0; k--) {
          const sid = pairs[r0 + k], q = sid * 16, al = g[q + 9];
          if (al <= 0) continue;
          const x0 = Math.max(tx0, bx0[sid]), x1 = Math.min(tx1, bx1[sid]);
          const y0 = Math.max(ty0, by0[sid]), y1 = Math.min(ty1, by1[sid]);
          if (x1 < x0 || y1 < y0) continue;
          const cr = g[q + 6], cg = g[q + 7], cb = g[q + 8];
          const clx0 = g[q + 10], cly0 = g[q + 11], clx1 = g[q + 12], cly1 = g[q + 13];
          const base = k * 768;
          let csum = 0, vsum = 0;
          for (let py = y0; py <= y1; py++) {
            const Xy = (py + 0.5) * st;
            if (Xy < cly0 || Xy >= cly1) continue;
            const lrow = (py - ty0) * T;
            for (let px = x0; px <= x1; px++) {
              const Xx = (px + 0.5) * st;
              if (Xx < clx0 || Xx >= clx1) continue;
              const w = covCpu(g, q, Xx, Xy, sc) * al;
              if (w <= 0) continue;
              const pix = lrow + (px - tx0), ap = pix * 3, sp = base + ap;
              const tr = Tr[pix], c = w * tr;
              Tr[pix] = tr * (1 - w);
              const d0 = c * (cr - scr[sp]), d1 = c * (cg - scr[sp + 1]), d2 = c * (cb - scr[sp + 2]);
              csum += (d0 * d0 + d1 * d1 + d2 * d2) - 2 * (d0 * res3[ap] + d1 * res3[ap + 1] + d2 * res3[ap + 2]);
              vsum += c;
            }
          }
          cost[sid] += csum * kk;
          vis[sid] += vsum * kk;
        }
      }
    }
    return { cost, vis };
  }
  async grad(pl, tgtBuf) {
    const res = pl.res, nt = pl.nt, pLen = res * res, sc = res / S, st = S / res, n = pl.n;
    const canvas = new Float32Array(3 * pLen), gOut = new Float32Array(n * 12);
    const acc = new Float32Array(256 * 3), rr = new Float32Array(256 * 3), Tc = new Float32Array(256);
    let scr = new Float32Array(256 * 3 * 32);
    const { g, cnt, pairs, bx0, by0, bx1, by1 } = pl;
    for (let ty = 0; ty < nt; ty++) {
      const ty0 = ty * T, ty1 = ty0 + T - 1;
      for (let tx = 0; tx < nt; tx++) {
        const tx0 = tx * T, tx1 = tx0 + T - 1, tile = ty * nt + tx, r0 = cnt[tile], r1 = cnt[tile + 1], cntTile = r1 - r0;
        acc.fill(1);
        if (cntTile > 0 && scr.length < cntTile * 256 * 3) scr = new Float32Array(cntTile * 256 * 3);
        for (let k = 0; k < cntTile; k++) {
          const sid = pairs[r0 + k], q = sid * 16, al = g[q + 9];
          const x0 = Math.max(tx0, bx0[sid]), x1 = Math.min(tx1, bx1[sid]);
          const y0 = Math.max(ty0, by0[sid]), y1 = Math.min(ty1, by1[sid]);
          if (x1 < x0 || y1 < y0) continue;
          const cr = g[q + 6], cg = g[q + 7], cb = g[q + 8];
          const clx0 = g[q + 10], cly0 = g[q + 11], clx1 = g[q + 12], cly1 = g[q + 13];
          const base = k * 768;
          for (let py = y0; py <= y1; py++) {
            const Xy = (py + 0.5) * st, lrow = (py - ty0) * T, insY = Xy >= cly0 && Xy < cly1;
            for (let px = x0; px <= x1; px++) {
              const pix = lrow + (px - tx0), ap = pix * 3, sp = base + ap;
              const a0 = acc[ap], a1 = acc[ap + 1], a2 = acc[ap + 2];
              scr[sp] = a0; scr[sp + 1] = a1; scr[sp + 2] = a2;
              if (!insY || al <= 0) continue;
              const Xx = (px + 0.5) * st;
              if (Xx < clx0 || Xx >= clx1) continue;
              const w = covCpu(g, q, Xx, Xy, sc) * al;
              if (w <= 0) continue;
              const iw = 1 - w;
              acc[ap] = a0 * iw + cr * w; acc[ap + 1] = a1 * iw + cg * w; acc[ap + 2] = a2 * iw + cb * w;
            }
          }
        }
        for (let ly = 0; ly < T; ly++) {
          const grow = (ty0 + ly) * res + tx0, lrow = ly * T;
          for (let lx = 0; lx < T; lx++) {
            const pix = lrow + lx, p = grow + lx, ap = pix * 3;
            const a0 = acc[ap], a1 = acc[ap + 1], a2 = acc[ap + 2];
            canvas[p] = a0; canvas[pLen + p] = a1; canvas[2 * pLen + p] = a2;
            rr[ap] = a0 - tgtBuf[p]; rr[ap + 1] = a1 - tgtBuf[pLen + p]; rr[ap + 2] = a2 - tgtBuf[2 * pLen + p];
          }
        }
        if (cntTile <= 0) continue;
        Tc.fill(1);
        for (let k = cntTile - 1; k >= 0; k--) {
          const sid = pairs[r0 + k], q = sid * 16;
          const x0 = Math.max(tx0, bx0[sid]), x1 = Math.min(tx1, bx1[sid]);
          const y0 = Math.max(ty0, by0[sid]), y1 = Math.min(ty1, by1[sid]);
          if (x1 < x0 || y1 < y0) continue;
          const shpTy = g[q], cx = g[q + 1], cy = g[q + 2], rx = g[q + 3], ry = g[q + 4];
          const cr = g[q + 6], cgCol = g[q + 7], cb = g[q + 8], al = g[q + 9];
          const clx0 = g[q + 10], cly0 = g[q + 11], clx1 = g[q + 12], cly1 = g[q + 13];
          const cs = g[q + 14], sn = g[q + 15];
          const isRect = shpTy < 0.5, hw = rx * sc, hh = ry * sc;
          const minR = Math.min(rx, ry), A = Math.min(2 * rx * sc, 1), B = Math.min(2 * ry * sc, 1);
          const base = k * 768;
          let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0, s8 = 0;
          for (let py = y0; py <= y1; py++) {
            const Xy = (py + 0.5) * st;
            if (Xy < cly0 || Xy >= cly1) continue;
            const dy = Xy - cy, lrow = (py - ty0) * T;
            for (let px = x0; px <= x1; px++) {
              const Xx = (px + 0.5) * st;
              if (Xx < clx0 || Xx >= clx1) continue;
              const dx = Xx - cx;
              let cCov = 0, g0x = 0, g0y = 0, g0z = 0, g0w = 0, g1 = 0;
              if (isRect) {
                const lx = (dx * cs + dy * sn) * sc, ly = (-dx * sn + dy * cs) * sc;
                const ix = Math.min(hw, lx + 0.5) - Math.max(-hw, lx - 0.5);
                const iy = Math.min(hh, ly + 0.5) - Math.max(-hh, ly - 0.5);
                const ox = Math.min(1, Math.max(0, ix)), oy = Math.min(1, Math.max(0, iy));
                cCov = ox * oy;
                const ppx = ix >= 0 && ix <= 1 ? 1 : 0, ppy = iy >= 0 && iy <= 1 ? 1 : 0;
                const dxl = (lx + 0.5 < hw ? 1 : 0) - (lx - 0.5 > -hw ? 1 : 0);
                const dxh = (hw < lx + 0.5 ? 1 : 0) + (-hw > lx - 0.5 ? 1 : 0);
                const dyl = (ly + 0.5 < hh ? 1 : 0) - (ly - 0.5 > -hh ? 1 : 0);
                const dyh = (hh < ly + 0.5 ? 1 : 0) + (-hh > ly - 0.5 ? 1 : 0);
                const gl = oy * ppx * dxl, gh = oy * ppx * dxh, kl = ox * ppy * dyl, kh = ox * ppy * dyh;
                g0x = gl * (-cs * sc) + kl * (sn * sc);
                g0y = gl * (-sn * sc) + kl * (-cs * sc);
                g0z = gh * sc; g0w = kh * sc;
                g1 = gl * ly + kl * (-lx);
              } else {
                const u = (dx * cs + dy * sn) / rx, v = (-dx * sn + dy * cs) / ry;
                const k1 = Math.hypot(u, v), k2 = Math.hypot(u / rx, v / ry);
                const d = k2 > 1e-8 ? (k1 - 1) * k1 / k2 : -minR;
                const e = 0.5 - d * sc, ce = Math.min(1, Math.max(0, e));
                cCov = ce * A * B;
                const dcd = e >= 0 && e <= 1 ? -sc * A * B : 0;
                if (k2 > 1e-8 && k1 > 0) {
                  const d1 = (2 * k1 - 1) / k2, d2 = -(k1 * k1 - k1) / (k2 * k2);
                  const du = d1 * u / k1 + d2 * (u / (rx * rx)) / k2;
                  const dv = d1 * v / k1 + d2 * (v / (ry * ry)) / k2;
                  const erx = d2 * (-(u * u) / (rx * rx * rx)) / k2, ery = d2 * (-(v * v) / (ry * ry * ry)) / k2;
                  g0x = (du * (-cs / rx) + dv * (sn / ry)) * dcd;
                  g0y = (du * (-sn / rx) + dv * (-cs / ry)) * dcd;
                  g0z = (du * (-u / rx) + erx) * dcd;
                  g0w = (dv * (-v / ry) + ery) * dcd;
                  g1 = (du * (v * ry / rx) + dv * (-u * rx / ry)) * dcd;
                }
                if (2 * rx * sc <= 1) g0z += ce * B * 2 * sc;
                if (2 * ry * sc <= 1) g0w += ce * A * 2 * sc;
              }
              const pix = lrow + (px - tx0), ap = pix * 3, sp = base + ap;
              const w = cCov * al, wc = Math.min(w, 1 - 1e-6), tc = Tc[pix];
              const rx0 = rr[ap], rx1 = rr[ap + 1], rx2 = rr[ap + 2];
              const ctb = w * tc;
              const gw = w < 1 - 1e-6
                ? tc * (rx0 * (cr - scr[sp]) + rx1 * (cgCol - scr[sp + 1]) + rx2 * (cb - scr[sp + 2]))
                : tc * (rx0 * cr + rx1 * cgCol + rx2 * cb);
              const gg = gw * al;
              s0 += gg * g0x; s1 += gg * g0y; s2 += gg * g0z; s3 += gg * g0w; s4 += gg * g1;
              s5 += gw * cCov; s6 += rx0 * ctb; s7 += rx1 * ctb; s8 += rx2 * ctb;
              Tc[pix] = tc * (1 - wc);
            }
          }
          const go = sid * 12;
          gOut[go] += s0; gOut[go + 1] += s1; gOut[go + 2] += s2; gOut[go + 3] += s3; gOut[go + 4] += s4;
          gOut[go + 11] += s5; gOut[go + 8] += s6; gOut[go + 9] += s7; gOut[go + 10] += s8;
        }
      }
    }
    const scale = [4, 4, 4, 4, 0.15, 0, 0, 0, 0.1, 0.1, 0.1, 0.1];
    let mean = 0;
    for (let i = 0; i < n * 12; i++) { let x = gOut[i] * scale[i % 12]; if (!Number.isFinite(x)) x = 0; gOut[i] = x; mean += Math.abs(x); }
    mean = mean / Math.max(1, n * 12) + 1e-12;
    for (let i = 0; i < n * 12; i++) gOut[i] = Math.tanh(gOut[i] / mean / 4);
    return { g: gOut, canvas };
  }
  knn(cr, n, K) {
    const out = new Int32Array(n * K), bd = new Float32Array(K), bi = new Int32Array(K);
    for (let i = 0; i < n; i++) {
      bd.fill(3e38); bi.fill(0);
      const cix = cr[4 * i], ciy = cr[4 * i + 1], ri = cr[4 * i + 2];
      for (let j = 0; j < n; j++) {
        let d;
        if (j === i) { d = -1e9; }
        else { const dx = cix - cr[4 * j], dy = ciy - cr[4 * j + 1]; d = Math.sqrt(dx * dx + dy * dy) - ri - cr[4 * j + 2]; }
        if (d < bd[K - 1]) {
          let q = K - 1;
          while (q > 0 && bd[q - 1] > d) { bd[q] = bd[q - 1]; bi[q] = bi[q - 1]; q--; }
          bd[q] = d; bi[q] = j;
        }
      }
      out.set(bi, i * K);
    }
    return out;
  }
}

// ---------------------------------------------------------------- GPU renderer
class GpuRender {
  constructor(device) {
    this.dev = device;
    const mk = (code) => device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });
    this.pCanvas = mk(SH_CANVAS);
    this.pPool12 = mk(SH_POOL(12));
    this.pPool1 = mk(SH_POOL(1));
    this.pCost = mk(SH_COST);
    this.pKnn = mk(SH_KNN);
    this.pGrad = mk(SH_GRAD);
    this.white = this.buf(16, new Float32Array(4));
    this.trash = [];
  }
  buf(size, data, usage) {
    const U = GPUBufferUsage;
    const b = this.dev.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage: usage ?? (U.STORAGE | U.COPY_SRC | U.COPY_DST) });
    if (data) this.dev.queue.writeBuffer(b, 0, data.buffer, data.byteOffset, data.byteLength);
    return b;
  }
  tmp(b) { this.trash.push(b); return b; }
  freeTmp() { for (const b of this.trash) b.destroy(); this.trash = []; }
  uni(a) { return this.tmp(this.buf(16, new Uint32Array(a), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)); }
  async read(b, bytes) {
    const U = GPUBufferUsage;
    const r = this.dev.createBuffer({ size: Math.max(16, bytes), usage: U.MAP_READ | U.COPY_DST });
    const e = this.dev.createCommandEncoder(); e.copyBufferToBuffer(b, 0, r, 0, bytes); this.dev.queue.submit([e.finish()]);
    await r.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(r.getMappedRange().slice(0, bytes)); r.unmap(); r.destroy();
    return out;
  }
  async readI(b, bytes) { return new Int32Array((await this.read(b, bytes)).buffer); }
  run(pipe, entries, wx, wy) {
    const bg = this.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    const e = this.dev.createCommandEncoder(); const p = e.beginComputePass();
    p.setPipeline(pipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(wx, wy || 1); p.end();
    this.dev.queue.submit([e.finish()]);
  }
  // shapes (n x 13) + clips (n x 4) -> GPU table (n x 16) and the tile plan of tiles.plan_pairs
  prepare(C, clip, n, res) {
    const pl = planTiles(C, clip, n, res);
    return { res: pl.res, nt: pl.nt, P: pl.P, n: pl.n, sidOf: pl.sidOf,
      shp: this.tmp(this.buf(pl.g.byteLength, pl.g)), ts: this.tmp(this.buf(pl.cnt.byteLength, pl.cnt)), pr: this.tmp(this.buf(pl.pairs.byteLength, pl.pairs)) };
  }
  // canvas (1,3,res,res) as a GPU buffer the networks read directly; bg: a buffer of the same shape or null (white)
  canvas(pl, bg) {
    const res = pl.res, out = this.buf(3 * res * res * 4);
    this.run(this.pCanvas, [this.uni([res, pl.nt, bg ? 1 : 0, 0]), pl.shp, pl.ts, pl.pr, bg || this.white, out], pl.nt, pl.nt);
    return out;
  }
  async pooled(pl, flowBuf) {   // per shape: 12 flow moments (flowBuf given, res 512) or 1 visible weight
    const nch = flowBuf ? 12 : 1, out = this.tmp(this.buf(Math.max(1, pl.P) * nch * 4));
    this.run(nch === 12 ? this.pPool12 : this.pPool1, [this.uni([pl.res, pl.nt, 0, nch]), pl.shp, pl.ts, pl.pr, flowBuf || this.white, out], pl.nt, pl.nt);
    const v = await this.read(out, Math.max(1, pl.P) * nch * 4), m = new Float32Array(pl.n * nch);
    for (let k = 0; k < pl.P; k++) { const s = pl.sidOf[k] * nch; for (let c = 0; c < nch; c++) m[s + c] += v[k * nch + c]; }
    if (nch === 1) { const kk = (S / pl.res) ** 2; for (let i = 0; i < pl.n; i++) m[i] *= kk; }
    return m;
  }
  async cost(pl, tgtBuf) {      // tiles.removal_cost: exact cost of removing each shape, and its visible weight
    const out = this.tmp(this.buf(Math.max(1, pl.P) * 8));
    const scr = this.tmp(this.buf(Math.max(1, pl.P) * 256 * 3 * 4));
    this.run(this.pCost, [this.uni([pl.res, pl.nt, 0, 0]), pl.shp, pl.ts, pl.pr, tgtBuf, scr, out], pl.nt, pl.nt);
    const v = await this.read(out, Math.max(1, pl.P) * 8);
    const cost = new Float32Array(pl.n), vis = new Float32Array(pl.n), kk = (S / pl.res) ** 2;
    for (let k = 0; k < pl.P; k++) { const s = pl.sidOf[k]; cost[s] += v[2 * k] * kk; vis[s] += v[2 * k + 1] * kk; }
    return { cost, vis };
  }
  // net.grad_features at res 256 for the planned shapes: (n x 12) features and the canvas buffer
  async grad(pl, tgtBuf) {
    const P = Math.max(1, pl.P), out = this.tmp(this.buf(P * 36)), scr = this.tmp(this.buf(P * 256 * 3 * 4));
    const canvas = this.buf(3 * pl.res * pl.res * 4);
    this.run(this.pGrad, [this.uni([pl.res, pl.nt, 0, 0]), pl.shp, pl.ts, pl.pr, tgtBuf, scr, out, canvas], pl.nt, pl.nt);
    const v = await this.read(out, P * 36), n = pl.n, g = new Float32Array(n * 12);
    if (this.rawGrad) this.lastRaw = v;
    const map = [0, 1, 2, 3, 4, 11, 8, 9, 10];   // kernel order: cx cy rx ry ang alpha r g b
    for (let k = 0; k < pl.P; k++) { const sid = pl.sidOf[k]; for (let c = 0; c < 9; c++) g[sid * 12 + map[c]] += v[k * 9 + c]; }
    const scale = [4, 4, 4, 4, 0.15, 0, 0, 0, 0.1, 0.1, 0.1, 0.1];
    let mean = 0;
    for (let i = 0; i < n * 12; i++) { let x = g[i] * scale[i % 12]; if (!Number.isFinite(x)) x = 0; g[i] = x; mean += Math.abs(x); }
    mean = mean / Math.max(1, n * 12) + 1e-12;
    for (let i = 0; i < n * 12; i++) g[i] = Math.tanh(g[i] / mean / 4);
    return { g, canvas };
  }
  knn(cr, n, K) {               // cr: Float32Array n x 4 (cx, cy, radius, 0) -> GPU buffer n x K int32
    const inb = this.tmp(this.buf(cr.byteLength, cr)), out = this.buf(n * K * 4);
    this.run(this.pKnn, [this.uni([n, K, 0, 0]), inb, out], Math.ceil(n / 64));
    return out;
  }
}

// ---------------------------------------------------------------- per-shape arithmetic (svgvideo: warp.py, net.py, create.py)
const KIND = [[0, 1, 1, 2, 2, 3, 6, 6, 6, 4, 4, 4, 5], [0, 1, 1, 2, 2, 3, 6, 6, 6, 4, 4, 4, 5]]; // rect, ellipse: COL_KIND
const K_POS = 1, K_SIZE = 2, K_ANG = 3, K_COL = 4, K_ALPHA = 5;
const STEP = { 1: 4.0, 2: 4.0, 3: 0.15, 4: 0.1, 5: 0.1 };

function areaOf(C, n) {
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) { const o = i * W13; a[i] = Math.max(1, (C[o] < 0.5 ? 4 : 3.1416) * C[o + 3] * C[o + 4]); }
  return a;
}
// warp.fit_affine (ridge 64, min_w 4, min_frac 0.6, det range 0.85..1.18) + apply_affine + move_clips
function warpShapes(C, clip, n, m) {
  const area = areaOf(C, n), Cw = C.slice(0, n * W13), cl = clip.slice(0, n * 4);
  const A = new Float32Array(n * 4), disp = new Float32Array(n * 2), vis = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const q = i * 12, Wt = Math.max(m[q], 1e-9);
    const px = m[q + 1] / Wt, py = m[q + 2] / Wt;
    let fu = m[q + 6] / Wt, fv = m[q + 7] / Wt;
    const exx = m[q + 3] / Wt - px * px, exy = m[q + 4] / Wt - px * py, eyy = m[q + 5] / Wt - py * py;
    const cux = m[q + 8] / Wt - fu * px, cuy = m[q + 9] / Wt - fu * py, cvx = m[q + 10] / Wt - fv * px, cvy = m[q + 11] / Wt - fv * py;
    const R = 64;
    const b00 = exx + R, b01 = exy, b10 = exy, b11 = eyy + R, bd = b00 * b11 - b01 * b10;
    const i00 = b11 / bd, i01 = -b01 / bd, i10 = -b10 / bd, i11 = b00 / bd;
    const n00 = exx + cux + R, n01 = exy + cuy, n10 = exy + cvx, n11 = eyy + cvy + R;
    let a00 = n00 * i00 + n01 * i10, a01 = n00 * i01 + n01 * i11, a10 = n10 * i00 + n11 * i10, a11 = n10 * i01 + n11 * i11;
    const det = a00 * a11 - a01 * a10;
    const bad = m[q] < 4 || det < 0.85 || det > 1.18 || !Number.isFinite(det) || m[q] < 0.6 * area[i];
    if (bad) { a00 = 1; a01 = 0; a10 = 0; a11 = 1; }
    if (!(m[q] >= 4)) { fu = 0; fv = 0; }
    const qx = px + fu, qy = py + fv;
    const o = i * W13, cx = C[o + 1], cy = C[o + 2], rx = C[o + 3], ry = C[o + 4], an = C[o + 5];
    const ncx = qx + a00 * (cx - px) + a01 * (cy - py), ncy = qy + a10 * (cx - px) + a11 * (cy - py);
    const ux = Math.cos(an), uy = Math.sin(an);
    const v1x = (a00 * ux + a01 * uy) * rx, v1y = (a10 * ux + a11 * uy) * rx;
    const nrx = Math.max(Math.hypot(v1x, v1y), 0.5);
    const nry = Math.max(ry * rx * Math.abs(a00 * a11 - a01 * a10) / nrx, 0.5);
    Cw[o + 1] = ncx; Cw[o + 2] = ncy; Cw[o + 3] = nrx; Cw[o + 4] = nry; Cw[o + 5] = Math.atan2(v1y, v1x);
    A[4 * i] = a00; A[4 * i + 1] = a01; A[4 * i + 2] = a10; A[4 * i + 3] = a11;
    disp[2 * i] = ncx - cx; disp[2 * i + 1] = ncy - cy;
    vis[i] = m[q];
    const c = i * 4;
    if (clip[c + 2] - clip[c] < S) { cl[c] += ncx - cx; cl[c + 1] += ncy - cy; cl[c + 2] += ncx - cx; cl[c + 3] += ncy - cy; }
  }
  return { Cw, cl, A, disp, vis, area };
}
// net.shape_features (64 per shape)
function shapeFeatures(C, clip, n, vis, area, disp, A) {
  const F = new Float32Array(n * 64);
  for (let i = 0; i < n; i++) {
    const o = i * W13, f = i * 64, t = C[o] < 0.5 ? 0 : 1, ki = KIND[t];
    F[f + t] = 1;
    for (let j = 0; j < 8; j++) {
      const g = C[o + 1 + j], k = ki[1 + j];
      F[f + 5 + j] = k === K_POS ? (g / S - 0.5) * 2 : k === K_SIZE ? Math.log(Math.max(g, 0.5) / 16) / 2 : k === K_ANG ? Math.sin(g) : 0;
    }
    F[f + 13] = Math.cos(C[o + 5]);
    for (let j = 0; j < 4; j++) F[f + 14 + j] = C[o + 9 + j];
    for (let j = 0; j < 4; j++) F[f + 18 + j] = (clip[i * 4 + j] / S - 0.5) * 2;
    F[f + 22] = clip[i * 4 + 2] - clip[i * 4] >= S ? 1 : 0;
    F[f + 23] = Math.min(1, Math.max(0, vis[i] / area[i]));
    F[f + 24] = Math.log1p(vis[i]) / 8;
    F[f + 25] = Math.tanh(disp[2 * i] / 32); F[f + 26] = Math.tanh(disp[2 * i + 1] / 32);
    F[f + 27] = Math.min(1, Math.max(-1, A[4 * i] - 1)); F[f + 28] = Math.min(1, Math.max(-1, A[4 * i + 1]));
    F[f + 29] = Math.min(1, Math.max(-1, A[4 * i + 2])); F[f + 30] = Math.min(1, Math.max(-1, A[4 * i + 3] - 1));
    F[f + 31] = i / Math.max(n, 1);
    for (let a = 0; a < 2; a++) {
      const c = Math.min(1.5, Math.max(-0.5, C[o + 1 + a] / S));
      for (let k = 0; k < 8; k++) { const v = c * (2 ** k) * Math.PI; F[f + 32 + a * 16 + k] = Math.sin(v); F[f + 32 + a * 16 + 8 + k] = Math.cos(v); }
    }
  }
  return F;
}
function centreRadius(X, n) {   // ShapeStep.forward: centre in [-1,1], radius in normalised units
  const cen = new Float32Array(n * 2), rad = new Float32Array(n), cr = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    const o = i * W13;
    cen[2 * i] = (X[o + 1] / S) * 2 - 1; cen[2 * i + 1] = (X[o + 2] / S) * 2 - 1;
    rad[i] = Math.min(0.5, Math.max(4 / S, Math.max(X[o + 3], X[o + 4]) / S * 2));
    cr[4 * i] = cen[2 * i]; cr[4 * i + 1] = cen[2 * i + 1]; cr[4 * i + 2] = rad[i];
  }
  return { cen, rad, cr };
}
function applyDelta(X, delta, n, bounded) {  // net.apply_delta (scale_mult 2)
  const Y = X.slice(0, n * W13);
  for (let i = 0; i < n; i++) {
    const o = i * W13, ki = KIND[X[o] < 0.5 ? 0 : 1];
    for (let j = 1; j < W13; j++) {
      const k = ki[j], s = (STEP[k] || 0) * 2;
      const d = delta[i * 12 + j - 1];
      let v = X[o + j] + (bounded ? Math.tanh(d) : d) * s;
      if (k === K_SIZE) v = Math.max(v, 0.5);
      if (k === K_COL || k === K_ALPHA) v = Math.min(1, Math.max(0, v));
      Y[o + j] = v;
    }
  }
  return Y;
}
// create.CreateHead._decode + select: candidates in grid order, top m by existence and above thresh
function decodeSelect(out, priorW, m, thresh) {
  const cands = [], es = [];
  for (const [g, o, col, pri] of [[16, out.o16, out.col16, out.prior16], [32, out.o8, out.col8, out.prior8], [64, out.o4, out.col4, out.prior4]]) {
    const cell = S / g, gg = g * g;
    for (let y = 0; y < g; y++) for (let x = 0; x < g; x++) {
      const p = y * g + x, v = (k) => o[k * gg + p];
      const C = new Float32Array(W13);
      C[0] = 1;
      C[1] = (x + 0.5) * cell + Math.tanh(v(0)) * cell;
      C[2] = (y + 0.5) * cell + Math.tanh(v(1)) * cell;
      C[3] = Math.max(0.5, 0.5 * cell * Math.exp(2 * Math.tanh(v(2) / 2)));
      C[4] = Math.max(0.5, 0.5 * cell * Math.exp(2 * Math.tanh(v(3) / 2)));
      C[5] = Math.atan2(v(4), v(5));
      for (let c = 0; c < 3; c++) C[9 + c] = Math.min(1, Math.max(0, col[c * gg + p] + 0.3 * Math.tanh(v(6 + c))));
      C[12] = 1;
      cands.push(C); es.push(v(10) + priorW * pri[p]);
    }
  }
  const order = es.map((e, i) => i).sort((a, b) => es[b] - es[a]).slice(0, Math.min(m, es.length));
  const keep = new Uint8Array(es.length);
  for (const i of order) if (thresh == null || es[i] > thresh) keep[i] = 1;
  const sel = [];
  for (let i = 0; i < es.length; i++) if (keep[i]) sel.push(cands[i]);
  const C = new Float32Array(sel.length * W13);
  sel.forEach((c, i) => C.set(c, i * W13));
  return { C, n: sel.length };
}

// ---------------------------------------------------------------- the tracker
class Tracker {
  static async create(ort, fetchBytes, meta, opts = {}) {
    const t = new Tracker();
    t.ort = ort; t.meta = meta;
    const isGpu = (opts.backend || "webgpu") === "webgpu";
    t.backend = isGpu ? "webgpu" : "wasm";
    t.o = Object.assign({ createM: 128, createM2: 64, rounds: 2, thresh: 0, evict: "cost", keepDecay: 0.8, keepMin: 0.05,
      createMin: -1e9, minVis: 2, capMult: 1.5, passes: 3, bounded: meta.bounded ?? 1 }, opts);
    const gpu = (names) => Object.fromEntries(names.map((n) => [n, "gpu-buffer"]));
    const spec = { down: ["I256"], flow_enc: ["f4", "f8", "f16"], flow_dec: ["flow512"], occ: ["occ", "fl20"], step_enc: ["p4", "p8"],
      step_a: ["h"], step_b: [], create: [] };
    t.s = {};
    for (const [k, outs] of Object.entries(spec)) {
      const so = { executionProviders: [t.backend], graphOptimizationLevel: "all" };
      if (isGpu && outs.length) so.preferredOutputLocation = gpu(outs);
      t.s[k] = await ort.InferenceSession.create(await fetchBytes(k), so);
    }
    if (isGpu) {
      t.dev = await ort.env.webgpu.device;
      t.r = new GpuRender(t.dev);
    } else {
      t.dev = null;
      t.r = new CpuRender();
    }
    return t;
  }
  bufOf(tensor) { return this.backend === "webgpu" ? tensor.gpuBuffer : tensor.data; }
  T(buf, dims, type = "float32") {
    return this.backend === "webgpu"
      ? this.ort.Tensor.fromGpuBuffer(buf, { dataType: type, dims })
      : new this.ort.Tensor(type, buf, dims);
  }
  async init(I512, C, clip, ids) {
    if (this.I256) { this.I256.dispose(); for (const k of ["f4", "f8", "f16"]) this.feat[k].dispose(); this.I256 = null; }
    this.n = C.length / W13; this.C = C; this.clip = clip; this.ids = ids || Int32Array.from({ length: this.n }, (_, i) => i);
    this.nextId = this.n; this.cap = Math.floor(this.o.capMult * this.n); this.score = null;
    const d = await this.s.down.run({ I512: new this.ort.Tensor("float32", I512, [1, 3, 512, 512]) });
    this.I256 = d.I256;
    this.feat = await this.s.flow_enc.run({ I256: this.I256 });
  }
  async step(I512) {
    const s = this.s, r = this.r, o = this.o, ms = {}, dump = this.dump ? {} : null;
    let t0 = performance.now();
    const lap = (k) => { const t = performance.now(); ms[k] = (ms[k] || 0) + t - t0; t0 = t; };
    const I256 = (await s.down.run({ I512: new this.ort.Tensor("float32", I512, [1, 3, 512, 512]) })).I256;
    const feat = await s.flow_enc.run({ I256 });
    const P = this.feat, Q = feat;
    const ff = (await s.flow_dec.run({ a4: P.f4, a8: P.f8, a16: P.f16, b4: Q.f4, b8: Q.f8, b16: Q.f16 })).flow512;
    const fb = (await s.flow_dec.run({ a4: Q.f4, a8: Q.f8, a16: Q.f16, b4: P.f4, b8: P.f8, b16: P.f16 })).flow512;
    const oc = await s.occ.run({ ff512: ff, fb512: fb });
    lap("flow");
    // move every shape with the flow: visibility-weighted moments -> damped affine
    let n = this.n;
    const pl0 = r.prepare(this.C, this.clip, n, 512);
    const mom = await r.pooled(pl0, this.bufOf(ff));
    const w = warpShapes(this.C, this.clip, n, mom);
    lap("warp");
    const plA = r.prepare(this.C, this.clip, n, 256);
    const R0 = r.tmp(r.canvas(plA));
    const f0 = shapeFeatures(w.Cw, w.cl, n, w.vis, w.area, w.disp, w.A);
    const nf = this.meta.n_feat, K = Math.min(this.meta.attn_k || 0, n), useGrad = nf === 76;
    // the warped shapes' render (and, for models that read it, their render-error gradients)
    let gr = useGrad ? await r.grad(r.prepare(w.Cw, w.cl, n, 256), this.bufOf(I256)) : { canvas: r.canvas(r.prepare(w.Cw, w.cl, n, 256)) };
    const Rw = r.tmp(gr.canvas);
    let enc = await s.step_enc.run({ I0: this.I256, I1: I256, R0: this.T(R0, [1, 3, 256, 256]), Rw: this.T(Rw, [1, 3, 256, 256]), fl20: oc.fl20 });
    let X = w.Cw;
    if (dump) Object.assign(dump, { mom, Cw: w.Cw, cl: w.cl, feats: f0 });
    const featsOf = (g) => {
      if (!useGrad) return f0;
      const F = new Float32Array(n * 76);
      for (let i = 0; i < n; i++) { F.set(f0.subarray(i * 64, i * 64 + 64), i * 76); F.set(g.subarray(i * 12, i * 12 + 12), i * 76 + 64); }
      return F;
    };
    for (let p = 0; p < o.passes; p++) {
      if (p && (useGrad || !this.meta.enc_once)) {
        gr = useGrad ? await r.grad(r.prepare(X, w.cl, n, 256), this.bufOf(I256)) : { canvas: r.canvas(r.prepare(X, w.cl, n, 256)) };
        const Rx = r.tmp(gr.canvas);
        if (!this.meta.enc_once) {
          enc.p4.dispose(); enc.p8.dispose();
          enc = await s.step_enc.run({ I0: this.I256, I1: I256, R0: this.T(R0, [1, 3, 256, 256]), Rw: this.T(Rx, [1, 3, 256, 256]), fl20: oc.fl20 });
        }
      }
      const feats = featsOf(gr.g);
      if (dump && useGrad) dump["g" + p] = gr.g;
      const { cen, rad, cr } = centreRadius(X, n);
      const feeds = { p4: enc.p4, p8: enc.p8, centre: new this.ort.Tensor("float32", cen, [n, 2]), radius: new this.ort.Tensor("float32", rad, [n]) };
      if (K) feeds.nbr = this.T(r.tmp(r.knn(cr, n, K)), [n, K], "int32");
      const a = await s.step_a.run({ x: new this.ort.Tensor("float32", feats, [n, nf]), ...feeds });
      const b = await s.step_b.run({ x: a.h, ...feeds });
      a.h.dispose();
      const delta = await b.delta.getData();
      X = applyDelta(X, delta, n, o.bounded);
      if (dump) dump["X" + p] = X;
    }
    enc.p4.dispose(); enc.p8.dispose();
    lap("shapestep");
    let ids0 = this.ids, cl0 = w.cl, gone = 0;
    if (o.evict === "vis") {   // baseline --evict vis: drop shapes under min_vis px before creating new ones
      const vis = await r.pooled(r.prepare(X, w.cl, n, 512), null);
      const k = []; for (let i = 0; i < n; i++) if (vis[i] >= o.minVis) k.push(i);
      const X2 = new Float32Array(k.length * W13), c2 = new Float32Array(k.length * 4), i2 = new Int32Array(k.length);
      k.forEach((i, j) => { X2.set(X.subarray(i * W13, i * W13 + W13), j * W13); c2.set(w.cl.subarray(i * 4, i * 4 + 4), j * 4); i2[j] = this.ids[i]; });
      gone = n - k.length; X = X2; cl0 = c2; ids0 = i2; n = k.length;
    }
    // new shapes where the render is still wrong, in up to two rounds
    const full = new Float32Array([0, 0, S, S]);
    let R = r.tmp(r.canvas(r.prepare(X, cl0, n, 256)));
    const adds = [];
    for (let k = 0; k < o.rounds; k++) {
      const c = await s.create.run({ I1: I256, R: this.T(R, [1, 3, 256, 256]), occ: oc.occ });
      const out = {};
      for (const key of Object.keys(c)) out[key] = await c[key].getData();
      const sel = decodeSelect(out, this.meta.prior_w, k === 0 ? o.createM : o.createM2, o.thresh);
      adds.push(sel);
      if (k + 1 < o.rounds && sel.n) {
        const fc = new Float32Array(sel.n * 4); for (let i = 0; i < sel.n; i++) fc.set(full, 4 * i);
        R = r.tmp(r.canvas(r.prepare(sel.C, fc, sel.n, 256), R));
      }
    }
    lap("create");
    const nNew = adds.reduce((a, b) => a + b.n, 0), nAll = n + nNew;
    let C = new Float32Array(nAll * W13), cl = new Float32Array(nAll * 4);
    C.set(X); cl.set(cl0);
    let off = n;
    for (const a of adds) { C.set(a.C, off * W13); for (let i = 0; i < a.n; i++) cl.set(full, (off + i) * 4); off += a.n; }
    let ids = new Int32Array(nAll); ids.set(ids0);
    for (let i = n; i < nAll; i++) ids[i] = this.nextId++;
    // keep or drop
    let keep = new Uint8Array(nAll), sc;
    if (o.evict === "cost") {
      const { cost } = await r.cost(r.prepare(C, cl, nAll, 256), this.bufOf(I256));
      sc = Float32Array.from(cost);
      if (this.score && o.keepDecay > 0) for (let i = 0; i < n; i++) sc[i] = Math.max(cost[i], o.keepDecay * this.score[i]);
      for (let i = 0; i < nAll; i++) keep[i] = sc[i] >= o.keepMin && (i < n || cost[i] >= o.createMin) ? 1 : 0;
      if (dump) Object.assign(dump, { cost, C_all: C });
    } else {
      keep.fill(1);
      sc = nAll > this.cap ? await r.pooled(r.prepare(C, cl, nAll, 512), null) : new Float32Array(nAll);
    }
    let nk = keep.reduce((a, b) => a + b, 0);
    if (nk > this.cap) {
      const idx = []; for (let i = 0; i < nAll; i++) if (keep[i]) idx.push(i);
      idx.sort((a, b) => sc[b] - sc[a]);
      keep.fill(0); for (let j = 0; j < this.cap; j++) keep[idx[j]] = 1; nk = this.cap;
    }
    const C2 = new Float32Array(nk * W13), cl2 = new Float32Array(nk * 4), id2 = new Int32Array(nk), sc2 = new Float32Array(nk);
    let j = 0;
    for (let i = 0; i < nAll; i++) if (keep[i]) {
      C2.set(C.subarray(i * W13, i * W13 + W13), j * W13); cl2.set(cl.subarray(i * 4, i * 4 + 4), j * 4); id2[j] = ids[i]; sc2[j] = sc[i]; j++;
    }
    lap("keep");
    gone += n - [...keep.subarray(0, n)].reduce((a, b) => a + b, 0);
    this.C = C2; this.clip = cl2; this.ids = id2; this.n = nk; this.score = o.evict === "cost" ? sc2 : null;
    // next frame reuses this frame's downsampled image and flow features
    this.I256.dispose(); for (const k of ["f4", "f8", "f16"]) this.feat[k].dispose();
    this.I256 = I256; this.feat = feat;
    ff.dispose(); fb.dispose(); oc.occ.dispose(); oc.fl20.dispose();
    r.freeTmp();
    ms.total = Object.values(ms).reduce((a, b) => a + b, 0);
    return { ms, n: nk, born: nNew, gone, dump };
  }
  // the current shapes drawn at res, read back (for PSNR)
  async render(res = 512) {
    const pl = this.r.prepare(this.C, this.clip, this.n, res), b = this.r.canvas(pl);
    const v = await this.r.read(b, 3 * res * res * 4); if (b.destroy) b.destroy(); this.r.freeTmp();
    return v;
  }
}
return { Tracker, GpuRender, CpuRender, warpShapes, shapeFeatures, applyDelta, decodeSelect, centreRadius };
})();
// TRACKER_END
export default TR;
