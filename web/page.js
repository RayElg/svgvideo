const CFG = JSON.parse(document.getElementById("cfg").textContent);
const $ = (id) => document.getElementById(id);

const st = {
  clip: CFG.clips.includes("monarch") ? "monarch" : CFG.clips[0],
  budget: 896,
  passes: 3,
  rounds: 2,
  keep: "cost",
  backend: "webgpu",
  prec: 16,
  busy: false,
  stop: false,
  gpuInfo: "",
  hasWebGPU: false,
  wasmThreads: 1,
  webgpuLabel: "",
  webgpuTitle: "",
  f16: false,
  last: null,
};

const COL = {
  flow: "var(--s1)",
  warp: "var(--s2)",
  step: "var(--s3)",
  create: "var(--s4)",
  keep: "var(--s5)",
};

const fmt = (x, d = 0) =>
  Number(x).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d });

function status(text, err = false) {
  $("status").textContent = text;
  $("status").classList.toggle("err", !!err);
}

const fmtEta = (ms) => {
  if (!Number.isFinite(ms) || ms <= 0) return "";
  const s = Math.max(1, Math.round(ms / 1000));
  if (s < 60) return `~${s} s left`;
  const m = Math.floor(s / 60);
  return `~${m} m ${s % 60} s left`;
};

function setProgress({ show = true, label = "", meta = "", pct = null, indeterminate = false, pill = "" } = {}) {
  $("prog-wrap").hidden = !show;
  const pillEl = $("pane-pill");
  if (!show) {
    pillEl.hidden = true;
    return;
  }
  $("prog-label").textContent = label;
  $("prog-meta").textContent = meta;
  const fill = $("prog-fill");
  const barEl = $("prog-bar");
  fill.classList.toggle("indeterminate", !!indeterminate);
  if (indeterminate || pct == null) {
    fill.style.width = "";
    barEl.removeAttribute("aria-valuenow");
  } else {
    const p = Math.min(100, Math.max(0, pct));
    fill.style.width = `${p.toFixed(1)}%`;
    barEl.setAttribute("aria-valuenow", String(Math.round(p)));
  }
  pillEl.textContent = pill;
  pillEl.hidden = !pill;
}

async function bytes(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  let b = new Uint8Array(await res.arrayBuffer());
  if (b[0] === 0x1f && b[1] === 0x8b) {
    const stream = new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"));
    b = new Uint8Array(await new Response(stream).arrayBuffer());
  }
  return b;
}

// ---------- controls ----------
function seg(id, key, conv = Number, onChange = null) {
  const el = $(id);
  const sync = () => {
    el.querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-pressed", String(conv(b.dataset.v) === st[key]));
    });
  };
  el.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || b.disabled || st.busy) return;
    st[key] = conv(b.dataset.v);
    sync();
    onChange?.(st[key]);
  });
  sync();
  return sync;
}

$("clip").replaceChildren(
  ...CFG.clips.map((c) => {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.v = c;
    b.textContent = c;
    return b;
  }),
);

const syncClip = seg("clip", "clip", String, () => {
  hist = [];
  $("after").hidden = true;
  $("result").hidden = true;
  $("live").textContent = "–";
  $("dl-status").textContent = "";
  previewClip();
});
seg("budget", "budget", Number, () => previewClip());
seg("passes", "passes");
seg("rounds", "rounds");
seg("keep", "keep", String);
const syncPrec = seg("prec", "prec");
const syncBackend = seg("backend", "backend", String, () => syncBackendUI());

let mode = "fill";
(() => {
  const el = $("mode");
  const syncMode = () => {
    el.querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.v === mode));
    });
  };
  el.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    mode = b.dataset.v;
    syncMode();
    if (shown) drawState(shown);
  });
  syncMode();
})();

let renderAs = "svg";
(() => {
  const el = $("render-as");
  const syncRenderAs = () => {
    el.querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.v === renderAs));
    });
    $("svg-view").style.display = renderAs === "svg" ? "" : "none";
    $("view").hidden = renderAs !== "png";
  };
  el.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    renderAs = b.dataset.v;
    syncRenderAs();
    if (shown) drawState(shown);
  });
  syncRenderAs();
})();

const createM = (n) => Math.max(3, Math.round((n * 128) / 2816));

const settingsText = (r) =>
  `${r.clip} · ${fmt(r.budget)} shapes · ${r.passes} pass${r.passes > 1 ? "es" : ""} · ` +
  `${r.rounds} round${r.rounds > 1 ? "s" : ""} · ` +
  `${r.keep === "cost" ? "removal cost" : "visible area"} · ` +
  `${r.backend === "wasm" ? "CPU WASM · " : ""}` +
  `${r.prec === 16 ? "half" : "full"} precision`;

// ---------- work split ----------
function legend(el, items, unit, digits) {
  el.replaceChildren(
    ...items.map(([label, col, v]) => {
      const row = document.createElement("div");
      const swatch = document.createElement("i");
      swatch.style.background = col;
      const name = document.createElement("span");
      name.textContent = label;
      const val = document.createElement("span");
      val.className = "v";
      val.textContent = `${fmt(v, digits)} ${unit}`;
      row.append(swatch, name, val);
      return row;
    }),
  );
}

function bar(el, items) {
  const tot = items.reduce((s, x) => s + x[2], 0) || 1;
  el.replaceChildren(
    ...items.map(([label, col, v]) => {
      const segEl = document.createElement("span");
      segEl.style.background = col;
      segEl.style.flex = String(v / tot);
      segEl.title = label;
      return segEl;
    }),
  );
}

// ---------- WebGL display (same coverage maths as the tracker's renderer) ----------
const VS = `#version 300 es
in vec4 a0; in vec4 a1; in vec4 a2; in vec4 a3;
out vec4 v0; out vec4 v1; out vec4 v2; out vec4 v3;
void main() {
  v0 = a0; v1 = a1; v2 = a2; v3 = a3;
  float r = a0.x < 0.5 ? length(vec2(a0.w, a1.x)) : max(a0.w, a1.x);
  vec2 lo = max(a0.yz - r - 2.0, a2.zw), hi = min(a0.yz + r + 2.0, a3.xy);
  vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  vec2 p = mix(lo, hi, c);
  if (any(lessThanEqual(hi, lo))) p = vec2(-10.0);
  gl_Position = vec4(p.x / 256.0 - 1.0, 1.0 - p.y / 256.0, 0.0, 1.0);
}`;

const FS = `#version 300 es
precision highp float;
in vec4 v0; in vec4 v1; in vec4 v2; in vec4 v3;
uniform float res; uniform int outline;
out vec4 o;
vec3 hue(float h) { return clamp(abs(mod(h * 6.0 + vec3(0, 4, 2), 6.0) - 3.0) - 1.0, 0.0, 1.0); }
void main() {
  float sc = res / 512.0;
  vec2 X = vec2(gl_FragCoord.x, res - gl_FragCoord.y) / sc;
  if (X.x < v2.z || X.x >= v3.x || X.y < v2.w || X.y >= v3.y) discard;
  float t = v0.x, rx = v0.w, ry = v1.x, ang = v1.y;
  vec2 d = X - v0.yz; float c = cos(ang), s = sin(ang);
  vec2 l = vec2(d.x * c + d.y * s, -d.x * s + d.y * c);
  float w, sd;
  if (t < 0.5) {
    vec2 h = vec2(rx, ry) * sc, q = l * sc;
    vec2 ov = clamp(min(h, q + 0.5) - max(-h, q - 0.5), 0.0, 1.0);
    w = ov.x * ov.y;
    vec2 e = abs(q) - h; sd = length(max(e, 0.0)) + min(max(e.x, e.y), 0.0);
  } else {
    vec2 a = l / vec2(rx, ry);
    float k1 = length(a), k2 = length(a / vec2(rx, ry));
    float dd = k2 > 1e-8 ? (k1 - 1.0) * k1 / k2 : -min(rx, ry);
    float thin = min(2.0 * rx * sc, 1.0) * min(2.0 * ry * sc, 1.0);
    w = clamp(0.5 - dd * sc, 0.0, 1.0) * thin;
    sd = dd * sc;
  }
  if (outline == 1) {
    float e = clamp(1.0 - abs(sd) / 0.9, 0.0, 1.0);
    if (e <= 0.0) discard;
    o = vec4(hue(fract(v3.z * 0.6180339)) * 0.85 * e, e);
    return;
  }
  w *= v2.y;
  if (w <= 0.0) discard;
  o = vec4(v1.zw, v2.x, 1.0) * w;
}`;

const gl = $("view").getContext("webgl2", {
  antialias: false,
  premultipliedAlpha: true,
  preserveDrawingBuffer: true,
});
let prog, vbuf, vao, fadeProg, shown = null;

function setupGL() {
  if (!gl) return;
  const sh = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  vbuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbuf);
  ["a0", "a1", "a2", "a3"].forEach((name, i) => {
    const loc = gl.getAttribLocation(prog, name);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, 64, i * 16);
    gl.vertexAttribDivisor(loc, 1);
  });
  fadeProg = gl.createProgram();
  gl.attachShader(
    fadeProg,
    sh(
      gl.VERTEX_SHADER,
      `#version 300 es
void main(){ vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1); gl_Position = vec4(c * 2.0 - 1.0, 0, 1); }`,
    ),
  );
  gl.attachShader(
    fadeProg,
    sh(
      gl.FRAGMENT_SHADER,
      `#version 300 es
precision mediump float; out vec4 o; void main(){ o = vec4(0.62, 0.62, 0.62, 0.62); }`,
    ),
  );
  gl.linkProgram(fadeProg);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
}

function drawCanvasState(s, chw = null) {
  // s: { C (n x 13), clip (n x 4), ids, n }
  if (!gl) {
    if (chw) {
      drawCHW2D(chw);
    } else {
      cpuPreview ||= new TR.CpuRender();
      drawCHW2D(cpuPreview.canvas(cpuPreview.prepare(s.C, s.clip, s.n, 512)));
    }
    return;
  }
  const data = new Float32Array(Math.max(1, s.n) * 16);
  for (let i = 0; i < s.n; i++) {
    const o = i * 13;
    const q = i * 16;
    data[q] = s.C[o];
    data[q + 1] = s.C[o + 1];
    data[q + 2] = s.C[o + 2];
    data[q + 3] = s.C[o + 3];
    data[q + 4] = s.C[o + 4];
    data[q + 5] = s.C[o + 5];
    data[q + 6] = s.C[o + 9];
    data[q + 7] = s.C[o + 10];
    data[q + 8] = s.C[o + 11];
    data[q + 9] = s.C[o + 12];
    data.set(s.clip.subarray(4 * i, 4 * i + 4), q + 10);
    data[q + 14] = s.ids[i];
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, 512, 512);
  gl.useProgram(prog);
  gl.bindVertexArray(vao);
  gl.uniform1f(gl.getUniformLocation(prog, "res"), 512);
  gl.uniform1i(gl.getUniformLocation(prog, "outline"), 0);
  gl.clearColor(1, 1, 1, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbuf);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STREAM_DRAW);
  gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, s.n);
  if (mode === "outline") {
    gl.useProgram(fadeProg);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.useProgram(prog);
    gl.bindVertexArray(vao);
    gl.uniform1i(gl.getUniformLocation(prog, "outline"), 1);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, s.n);
  }
}

let ctx2d = null;
let cpuPreview = null;
function drawCHW2D(chw) {
  if (!ctx2d) ctx2d = $("view").getContext("2d");
  if (!ctx2d) return;
  const img = ctx2d.createImageData(512, 512);
  const d = img.data, P = 512 * 512;
  for (let p = 0; p < P; p++) {
    d[4 * p] = Math.min(255, Math.max(0, Math.round(chw[p] * 255)));
    d[4 * p + 1] = Math.min(255, Math.max(0, Math.round(chw[P + p] * 255)));
    d[4 * p + 2] = Math.min(255, Math.max(0, Math.round(chw[2 * P + p] * 255)));
    d[4 * p + 3] = 255;
  }
  ctx2d.putImageData(img, 0, 0);
}

// ---------- live SVG display (keyed by shape ID) ----------
const SVG_NS = "http://www.w3.org/2000/svg";
const f2 = (x) => {
  const s = x.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
  return s === "-0" || s === "" ? "0" : s;
};
const svgFillNodes = new Map();
const svgOutNodes = new Map();
const svgClips = new Map();
let clipCounter = 0;

function idOutlineColor(id) {
  const h = (id * 0.6180339) % 1;
  const ch = (off) => {
    const x = (((h * 6 + off) % 6) + 6) % 6;
    return Math.round(Math.min(1, Math.max(0, Math.abs(x - 3) - 1)) * 0.85 * 255);
  };
  return `rgb(${ch(0)},${ch(4)},${ch(2)})`;
}

function svgTagFor(t) {
  if (t === 0) return "rect";
  if (t === 1) return "ellipse";
  if (t === 2) return "polygon";
  return "path";
}

function applySvgAttrs(el, C, o, isOutline, id, clipId) {
  const t = C[o] | 0;
  if (t === 0 || t === 1) {
    const cx = C[o + 1];
    const cy = C[o + 2];
    const hw = C[o + 3];
    const hh = C[o + 4];
    const ang = C[o + 5];
    if (t === 0) {
      el.setAttribute("x", f2(cx - hw));
      el.setAttribute("y", f2(cy - hh));
      el.setAttribute("width", f2(2 * hw));
      el.setAttribute("height", f2(2 * hh));
    } else {
      el.setAttribute("cx", f2(cx));
      el.setAttribute("cy", f2(cy));
      el.setAttribute("rx", f2(hw));
      el.setAttribute("ry", f2(hh));
    }
    if (ang) el.setAttribute("transform", `rotate(${f2((ang * 180) / Math.PI)} ${f2(cx)} ${f2(cy)})`);
    else el.removeAttribute("transform");
  } else if (t === 2) {
    el.setAttribute(
      "points",
      `${f2(C[o + 1])},${f2(C[o + 2])} ${f2(C[o + 3])},${f2(C[o + 4])} ${f2(C[o + 5])},${f2(C[o + 6])}`,
    );
  } else if (t === 4) {
    const P = [0, 1, 2, 3].map((i) => [C[o + 1 + 2 * i], C[o + 2 + 2 * i]]);
    const mid = P.map((p, i) => [(p[0] + P[(i + 1) % 4][0]) / 2, (p[1] + P[(i + 1) % 4][1]) / 2]);
    let d = `M${f2(mid[3][0])} ${f2(mid[3][1])}`;
    for (let i = 0; i < 4; i++) d += `Q${f2(P[i][0])} ${f2(P[i][1])} ${f2(mid[i][0])} ${f2(mid[i][1])}`;
    el.setAttribute("d", d + "Z");
  } else {
    el.setAttribute("d", `M${f2(C[o + 1])} ${f2(C[o + 2])}Q${f2(C[o + 3])} ${f2(C[o + 4])} ${f2(C[o + 5])} ${f2(C[o + 6])}`);
  }

  if (isOutline) {
    el.setAttribute("fill", "none");
    el.setAttribute("stroke", idOutlineColor(id));
    el.setAttribute("stroke-width", t === 3 ? f2(Math.max(1.2, C[o + 7])) : "1.4");
    el.setAttribute("stroke-opacity", "0.95");
    el.removeAttribute("fill-opacity");
    el.removeAttribute("fill-rule");
    if (t === 3) el.setAttribute("stroke-linecap", "round");
    else el.removeAttribute("stroke-linecap");
  } else {
    const rgb = `rgb(${Math.round(C[o + 9] * 255)},${Math.round(C[o + 10] * 255)},${Math.round(C[o + 11] * 255)})`;
    const a = f2(C[o + 12]);
    if (t === 3) {
      el.setAttribute("fill", "none");
      el.setAttribute("stroke", rgb);
      el.setAttribute("stroke-opacity", a);
      el.setAttribute("stroke-width", f2(C[o + 7]));
      el.setAttribute("stroke-linecap", "round");
      el.removeAttribute("fill-opacity");
      el.removeAttribute("fill-rule");
    } else {
      el.setAttribute("fill", rgb);
      el.setAttribute("fill-opacity", a);
      if (t === 4) el.setAttribute("fill-rule", "evenodd");
      else el.removeAttribute("fill-rule");
      el.removeAttribute("stroke");
      el.removeAttribute("stroke-opacity");
      el.removeAttribute("stroke-width");
      el.removeAttribute("stroke-linecap");
    }
  }

  if (clipId) el.setAttribute("clip-path", `url(#${clipId})`);
  else el.removeAttribute("clip-path");
}

function reconcileSvgLayer(layer, nodeMap, s, isOutline, clipIds) {
  const seen = new Set();
  for (let i = 0; i < s.n; i++) seen.add(s.ids[i]);
  for (const [id, el] of nodeMap) {
    if (!seen.has(id)) {
      el.remove();
      nodeMap.delete(id);
    }
  }
  for (let i = 0; i < s.n; i++) {
    const id = s.ids[i];
    const o = 13 * i;
    const tag = svgTagFor(s.C[o] | 0);
    let el = nodeMap.get(id);
    if (!el || el.localName !== tag) {
      if (el) el.remove();
      el = document.createElementNS(SVG_NS, tag);
      el.setAttribute("data-id", String(id));
      nodeMap.set(id, el);
    }
    applySvgAttrs(el, s.C, o, isOutline, id, clipIds[i]);
    if (el !== layer.children[i]) {
      layer.insertBefore(el, layer.children[i] || null);
    }
  }
}

function drawSvgState(s) {
  const defs = $("svg-defs");
  const usedClips = new Set();
  const clipIds = new Array(s.n);
  for (let i = 0; i < s.n; i++) {
    const [x0, y0, x1, y1] = s.clip.subarray(4 * i, 4 * i + 4);
    if (x0 <= 0 && y0 <= 0 && x1 >= 512 && y1 >= 512) {
      clipIds[i] = "";
      continue;
    }
    const key = `${f2(x0)},${f2(y0)},${f2(x1)},${f2(y1)}`;
    usedClips.add(key);
    let c = svgClips.get(key);
    if (!c) {
      const id = `sc${++clipCounter}`;
      const cp = document.createElementNS(SVG_NS, "clipPath");
      cp.id = id;
      const r = document.createElementNS(SVG_NS, "rect");
      r.setAttribute("x", f2(x0));
      r.setAttribute("y", f2(y0));
      r.setAttribute("width", f2(x1 - x0));
      r.setAttribute("height", f2(y1 - y0));
      cp.append(r);
      defs.append(cp);
      c = { id, el: cp };
      svgClips.set(key, c);
    }
    clipIds[i] = c.id;
  }
  for (const [key, c] of svgClips) {
    if (!usedClips.has(key)) {
      c.el.remove();
      svgClips.delete(key);
    }
  }
  reconcileSvgLayer($("svg-fill"), svgFillNodes, s, false, clipIds);
  const outOn = mode === "outline";
  $("svg-fade").style.display = outOn ? "" : "none";
  $("svg-out").style.display = outOn ? "" : "none";
  if (outOn) {
    reconcileSvgLayer($("svg-out"), svgOutNodes, s, true, clipIds);
  }
}

function drawState(s, chw = null) {
  shown = s;
  if (renderAs === "svg") drawSvgState(s);
  else drawCanvasState(s, chw);
}

function clearView() {
  if (gl) {
    gl.clearColor(1, 1, 1, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
  } else {
    if (!ctx2d) ctx2d = $("view").getContext("2d");
    if (ctx2d) {
      ctx2d.fillStyle = "#ffffff";
      ctx2d.fillRect(0, 0, 512, 512);
    }
  }
  svgFillNodes.clear();
  svgOutNodes.clear();
  svgClips.clear();
  $("svg-fill").replaceChildren();
  $("svg-out").replaceChildren();
  $("svg-defs").replaceChildren();
  $("svg-fade").style.display = "none";
  $("svg-out").style.display = "none";
  shown = null;
}

// ---------- data ----------
let ort = null;
const trackers = {};
const fieldsCache = {};
const framesCache = {};
const firstFrameCache = {};
let previewSeq = 0;

async function getOrt() {
  if (ort) return ort;
  ort = await import(new URL("vendor/ort/ort.bundle.min.mjs", location.href).href);
  ort.env.wasm.wasmPaths = {
    wasm: new URL("vendor/ort/ort-wasm-simd-threaded.jsep.wasm", location.href).href,
  };
  ort.env.wasm.numThreads = st.wasmThreads;
  ort.env.wasm.proxy = false;
  return ort;
}

async function getTracker(prec, backend = st.backend) {
  const key = `${backend}-${prec}`;
  if (trackers[key]) return trackers[key];
  const o = await getOrt();
  const meta = CFG["meta" + prec];
  let i = 0;
  const names = Object.keys(meta.files);
  try {
    trackers[key] = await TR.Tracker.create(
      o,
      async (k) => {
        const idx = ++i;
        setProgress({
          label: backend === "wasm" ? "Loading CPU (WASM) models" : "Loading WebGPU models",
          meta: `${idx} / ${names.length}`,
          indeterminate: true,
          pill: `Loading models ${idx}/${names.length}`,
        });
        status(
          backend === "wasm"
            ? `Loading CPU (WASM) networks (${idx} of ${names.length})…`
            : `Loading ${prec === 16 ? "half" : "full"}-precision networks (${idx} of ${names.length})…`,
        );
        return bytes(`model${prec}/${k}.onnx`);
      },
      meta,
      { backend },
    );
    return trackers[key];
  } catch (e) {
    if (backend === "webgpu") {
      console.warn("WebGPU session failed, falling back to CPU (WASM):", e);
      st.backend = "wasm";
      st.prec = 32;
      syncBackend();
      syncBackendUI();
      status(`WebGPU session failed (${e.message || e}); falling back to CPU (WASM)…`);
      return getTracker(32, "wasm");
    }
    throw e;
  }
}

async function getFields(budget) {
  if (fieldsCache[budget]) return fieldsCache[budget];
  const b = await bytes(`fields-${budget}.bin.gz`);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  let p = 0;
  const nc = dv.getUint32(p, true);
  p += 4;
  const out = {};
  for (let c = 0; c < nc; c++) {
    const L = dv.getUint32(p, true);
    p += 4;
    const name = new TextDecoder().decode(b.subarray(p, p + L));
    p += L;
    const n = dv.getUint32(p, true);
    p += 4;
    const C = new Float32Array(b.buffer.slice(b.byteOffset + p, b.byteOffset + p + n * 52));
    p += n * 52;
    const clip = new Float32Array(b.buffer.slice(b.byteOffset + p, b.byteOffset + p + n * 16));
    p += n * 16;
    out[name] = { C, clip, n };
  }
  return (fieldsCache[budget] = out);
}

async function getFirstFrame(clip) {
  if (framesCache[clip]) return framesCache[clip][0];
  if (firstFrameCache[clip]) return firstFrameCache[clip];
  const im = new Image();
  im.src = `frames/${clip}/000.jpg`;
  const p = im.decode().then(() => im);
  p.catch(() => {
    if (firstFrameCache[clip] === p) delete firstFrameCache[clip];
  });
  return (firstFrameCache[clip] = p);
}

async function previewClip() {
  const seq = ++previewSeq;
  const clip = st.clip;
  const budget = st.budget;
  const sg = $("src").getContext("2d");
  if (clip === UP) {
    if (!upload) return;
    sg.drawImage(upload.ims[0], 0, 0, 512, 512);
    const painted = upload.paint[budget];
    if (painted) {
      drawState({ ...painted, ids: Int32Array.from({ length: painted.n }, (_, i) => i) });
    } else {
      clearView();
    }
    return;
  }
  getFirstFrame(clip)
    .then((im) => {
      if (seq === previewSeq) sg.drawImage(im, 0, 0, 512, 512);
    })
    .catch(() => {});
  getFields(budget)
    .then((f) => {
      if (seq === previewSeq && f[clip]) {
        drawState({ ...f[clip], ids: Int32Array.from({ length: f[clip].n }, (_, i) => i) });
      }
    })
    .catch(() => {});
}

async function getFrames(clip, onProgress = null) {
  if (framesCache[clip]) {
    onProgress?.(framesCache[clip].length, framesCache[clip].length);
    return framesCache[clip];
  }
  const nf = +new URLSearchParams(location.search).get("frames") || CFG.frames;
  let done = 0;
  onProgress?.(0, nf);
  const ims = await Promise.all(
    Array.from({ length: nf }, async (_, i) => {
      const im = new Image();
      im.src = `frames/${clip}/${String(i).padStart(3, "0")}.jpg`;
      await im.decode();
      onProgress?.(++done, nf);
      return im;
    }),
  );
  return (framesCache[clip] = ims);
}

const off = new OffscreenCanvas(512, 512);
const offg = off.getContext("2d", { willReadFrequently: true });

function toCHW(im) {
  offg.drawImage(im, 0, 0, 512, 512);
  const d = offg.getImageData(0, 0, 512, 512).data;
  const f = new Float32Array(3 * 512 * 512);
  const P = 512 * 512;
  for (let p = 0; p < P; p++) {
    f[p] = d[4 * p] / 255;
    f[P + p] = d[4 * p + 1] / 255;
    f[2 * P + p] = d[4 * p + 2] / 255;
  }
  return f;
}

// ---------- run ----------
function median(xs) {
  const a = [...xs].sort((p, q) => p - q);
  return a[Math.floor(a.length / 2)] ?? NaN;
}

$("stop").addEventListener("click", () => {
  st.stop = true;
});

$("go").addEventListener("click", async () => {
  if (st.busy) return;
  st.busy = true;
  st.stop = false;
  $("go").disabled = true;
  $("go").textContent = "Tracking…";
  $("stop").hidden = false;
  $("after").hidden = true;
  $("file").disabled = true;
  hist = [];
  $("dl-status").textContent = "";
  const run = {
    clip: st.clip,
    budget: st.budget,
    passes: st.passes,
    rounds: st.rounds,
    keep: st.keep,
    prec: st.prec,
    backend: st.backend,
  };
  try {
    const tr = await getTracker(run.prec, run.backend);
    run.backend = tr.backend;
    if (run.backend === "wasm") run.prec = 32;
    status("Loading the clip…");
    const own = run.clip === UP;
    const ims = own
      ? upload.ims
      : await getFrames(run.clip, (done, tot) =>
          setProgress({
            label: "Loading clip frames",
            meta: `${done} / ${tot}`,
            pct: (done / tot) * 100,
            pill: `Loading clip ${done}/${tot}`,
          }),
        );
    const f0 = own
      ? (upload.paint[run.budget] ||= await paintFirst(ims[0], run.budget))
      : (await getFields(run.budget))[run.clip];
    if (st.stop) throw new Error("stopped");
    const m = createM(run.budget);
    Object.assign(tr.o, {
      passes: run.passes,
      rounds: run.rounds,
      evict: run.keep,
      createM: m,
      createM2: Math.max(2, Math.round(m / 2)),
      capMult: run.budget <= 64 ? 1.25 : 1.5,
    });
    const sg = $("src").getContext("2d");
    sg.drawImage(ims[0], 0, 0, 512, 512);
    await tr.init(toCHW(ims[0]), f0.C.slice(), f0.clip.slice());
    drawState({ C: tr.C, clip: tr.clip, ids: tr.ids, n: tr.n }, !gl && renderAs === "png" ? await tr.render(512) : null);
    keep(tr);
    const total = ims.length - 1;
    setProgress({
      label: run.backend === "wasm" ? "Running on CPU (WASM)" : "Compiling WebGPU shaders",
      meta: `Frame 1 / ${total}`,
      indeterminate: true,
      pill: `Frame 1/${total}`,
    });
    status(
      run.backend === "wasm"
        ? "Running on CPU (WASM) — frames may take several seconds…"
        : "Compiling WebGPU shaders for frame 1…",
    );
    await new Promise((res) => requestAnimationFrame(res));
    const per = [];
    const psnrs = [];
    for (let f = 1; f < ims.length && !st.stop; f++) {
      const I = toCHW(ims[f]);
      const t0 = performance.now();
      const r = await tr.step(I);
      const dt = performance.now() - t0;
      const img = await tr.render(512);
      let se = 0;
      for (let k = 0; k < img.length; k++) se += (img[k] - I[k]) ** 2;
      const ps = -10 * Math.log10(se / img.length);
      per.push({ dt, ...r.ms });
      psnrs.push(ps);
      sg.drawImage(ims[f], 0, 0, 512, 512);
      drawState({ C: tr.C, clip: tr.clip, ids: tr.ids, n: tr.n }, img);
      keep(tr);
      const pct = (f / total) * 100;
      const timed = per.length > 2 ? per.slice(2) : per;
      const avgMs = timed.reduce((a, x) => a + x.dt, 0) / timed.length;
      const eta = f < total ? fmtEta((total - f) * avgMs) : "";
      setProgress({
        label:
          run.backend === "wasm"
            ? "Tracking on CPU (WASM)"
            : f < 2
              ? "Warming up shaders"
              : "Tracking clip",
        meta: `Frame ${f} / ${total} (${Math.round(pct)}%)${eta ? ` · ${eta}` : ""}`,
        pct,
        pill: `Frame ${f}/${total}${eta ? ` · ${eta}` : ""}`,
      });
      $("live").textContent =
        `frame ${f} of ${total} · ${fmt(dt)} ms · ${fmt(tr.n)} shapes (+${r.born} −${r.gone}) · ${fmt(ps, 2)} dB`;
      status(
        run.backend === "wasm"
          ? "Running on CPU (WASM) — frames may take several seconds…"
          : f < 3
            ? "Running (first two frames compile shaders and are excluded from timing)."
            : "Running…",
      );
      await new Promise((res) => requestAnimationFrame(res));
    }
    const skipWarmup = run.backend === "wasm" ? (per.length > 2 ? 1 : 0) : 2;
    const use = per.slice(skipWarmup);
    if (use.length) {
      const med = (k) => median(use.map((x) => x[k] || 0));
      st.last = {
        ...run,
        ms: med("dt"),
        flow: med("flow"),
        warp: med("warp"),
        step: med("shapestep"),
        create: med("create"),
        keepms: med("keep"),
        psnr: psnrs.reduce((a, b) => a + b, 0) / psnrs.length,
        nEnd: tr.n,
        frames: per.length,
      };
      showResult(st.last);
      status(
        st.stop
          ? `Stopped. Median of ${use.length} frames.`
          : run.backend === "wasm"
            ? `Done. Median of ${use.length} frames${skipWarmup ? " after warm-up frame" : ""}.`
            : `Done. Median of ${use.length} frames after two warm-up frames.`,
      );
    } else {
      status("Stopped before any frame was timed.");
    }
  } catch (e) {
    if (st.stop) {
      status("Stopped.");
    } else {
      console.error(e);
      status(`Run failed: ${e.message || e}`, true);
    }
  }
  setProgress({ show: false });
  st.busy = false;
  $("go").disabled = false;
  $("go").textContent = "Track";
  $("stop").hidden = true;
  $("file").disabled = false;
  if (hist.length > 1) $("after").hidden = false;
});

function showResult(r) {
  $("result").hidden = false;
  $("r-ms").textContent = fmt(r.ms);
  $("r-fps").textContent = fmt(1000 / r.ms, 1);
  $("r-psnr").textContent = fmt(r.psnr, 2);
  const items = [
    ["Flow & disocclusion", COL.flow, r.flow],
    ["Affine warp", COL.warp, r.warp],
    [`ShapeStep (${r.passes} pass${r.passes > 1 ? "es" : ""})`, COL.step, r.step],
    [`CreateHead (${r.rounds} round${r.rounds > 1 ? "s" : ""})`, COL.create, r.create],
    ["Keep rule", COL.keep, r.keepms],
  ];
  bar($("r-bar"), items);
  legend($("r-legend"), items, "ms", 0);
  $("r-set").textContent = settingsText(r);
  $("r-n").textContent = fmt(r.nEnd);
}

// ---------- your own video ----------
const UP = "your video";
let upload = null; // { ims: [ImageBitmap], paint: { budget: { C, clip, n } } }

async function decodeVideo(file, maxFrames, fps = 24) {
  const v = document.createElement("video");
  v.muted = true;
  v.playsInline = true;
  v.preload = "auto";
  v.src = URL.createObjectURL(file);
  try {
    await new Promise((res, rej) => {
      v.onloadeddata = res;
      v.onerror = () => rej(new Error("this browser cannot decode that file"));
    });
    const dur = Number.isFinite(v.duration) ? v.duration : maxFrames / fps;
    const n = Math.max(2, Math.min(maxFrames, Math.floor(dur * fps)));
    const s = Math.min(v.videoWidth, v.videoHeight);
    const sx = (v.videoWidth - s) / 2;
    const sy = (v.videoHeight - s) / 2;
    const c = new OffscreenCanvas(512, 512);
    const g = c.getContext("2d");
    const out = [];
    for (let i = 0; i < n; i++) {
      const seeked = new Promise((r) => v.addEventListener("seeked", r, { once: true }));
      v.currentTime = Math.min(i / fps, Math.max(0, dur - 0.001));
      await seeked;
      g.drawImage(v, sx, sy, s, s, 0, 0, 512, 512);
      out.push(await createImageBitmap(c));
      if (i % 8 === 0) status(`Reading your video: frame ${i + 1} of ${n}…`);
    }
    return out;
  } finally {
    URL.revokeObjectURL(v.src);
  }
}

$("file").addEventListener("change", async () => {
  const f = $("file").files[0];
  $("file").value = "";
  if (!f || st.busy) return;
  st.busy = true;
  $("go").disabled = true;
  try {
    upload?.ims.forEach((b) => b.close());
    upload = { ims: await decodeVideo(f, +$("up-len").value), paint: {} };
    if (!$("clip").querySelector(`[data-v="${UP}"]`)) {
      const b = document.createElement("button");
      b.type = "button";
      b.dataset.v = UP;
      b.textContent = UP;
      $("clip").append(b);
    }
    st.clip = UP;
    syncClip();
    hist = [];
    $("after").hidden = true;
    $("result").hidden = true;
    $("live").textContent = "–";
    $("dl-status").textContent = "";
    $("src").getContext("2d").drawImage(upload.ims[0], 0, 0, 512, 512);
    clearView();
    status(`Read ${upload.ims.length} frames. Click Track to paint the first frame (${fmt(st.budget)} shapes) and track.`);
  } catch (e) {
    console.error(e);
    upload = null;
    status(`Could not read that video: ${e.message || e}`, true);
  }
  st.busy = false;
  $("go").disabled = !ort;
});

// SVG Painter runs in its own worker, loaded from the SVG Painter page (same site, so its networks are cached once for both).
let painter = null;
let paintRun = 1 << 20;

function getPainter() {
  if (painter) return painter;
  painter = new Promise((resolve, reject) => {
    const w = new Worker(new URL(CFG.painter + "js/worker.mjs", location.href), { type: "module" });
    w.onerror = () => reject(new Error("could not start SVG Painter"));
    w.onmessage = (e) => {
      const m = e.data;
      if (m.type === "progress") {
        const pct = m.total ? (m.loaded / m.total) * 100 : null;
        setProgress({
          label: "Loading SVG Painter",
          meta: `${fmt(m.loaded / 1e6)} / ${fmt(m.total / 1e6)} MB`,
          pct,
          indeterminate: !m.total,
          pill: "Loading SVG Painter…",
        });
        status(`Loading SVG Painter's networks: ${fmt(m.loaded / 1e6)} of ${fmt(m.total / 1e6)} MB…`);
      } else if (m.type === "status") {
        setProgress({
          label: "Starting SVG Painter",
          meta: m.text,
          indeterminate: true,
          pill: "Starting SVG Painter…",
        });
        status(`SVG Painter: ${m.text}`);
      } else if (m.type === "ready") {
        w.onmessage = null;
        resolve(w);
      } else if (m.type === "error") {
        reject(new Error(m.message));
      }
    };
    w.postMessage({ type: "init", backend: st.backend === "wasm" ? "wasm" : "auto" });
  });
  painter.catch(() => {
    painter = null;
  });
  return painter;
}

async function paintFirst(im, budget) {
  const w = await getPainter();
  const plan = CFG.plans[budget].split(",").map((p) => p.split(":").map(Number));
  const total = plan.reduce((a, [z, per]) => a + z * z * per, 0);
  const ref = toCHW(im);
  const id = ++paintRun;
  const els = [];
  const tiles = [[0, 0, 512, 512]];
  const pack = () => {
    const n = els.length;
    const C = new Float32Array(n * 13);
    const clip = new Float32Array(n * 4);
    els.forEach((e, i) => {
      C.set(e.C, 13 * i);
      const [x, y, tw, th] = tiles[e.tile];
      clip.set([x, y, x + tw, y + th], 4 * i);
    });
    return { C, clip, n };
  };
  const t0 = performance.now();
  await new Promise((resolve, reject) => {
    const poll = setInterval(() => {
      if (st.stop) {
        w.postMessage({ type: "stop" });
        clearInterval(poll);
        reject(new Error("stopped"));
      }
    }, 200);
    w.onmessage = (e) => {
      const m = e.data;
      if (m.type === "error") {
        clearInterval(poll);
        reject(new Error(m.message));
        return;
      }
      if (m.run !== id) return;
      if (m.type === "group") {
        els.push(...m.elements);
        tiles.push(...m.newTiles);
        setProgress({
          label: "Painting first frame",
          meta: `${fmt(els.length)} / ${fmt(total)} shapes`,
          pct: (els.length / total) * 100,
          pill: `Painting ${fmt(els.length)}/${fmt(total)}`,
        });
        status(`Painting the first frame: ${fmt(els.length)} of ${fmt(total)} shapes…`);
        if (els.length % 64 < m.elements.length) {
          const s = pack();
          drawState({ ...s, ids: Int32Array.from({ length: s.n }, (_, i) => i) });
        }
      } else if (m.type === "done") {
        clearInterval(poll);
        resolve();
      }
    };
    w.postMessage({ type: "start", id, ref, plan, head: true, guard: true, credit: 1e9 }, [ref.buffer]);
  });
  w.onmessage = null;
  status(`Painted the first frame in ${fmt((performance.now() - t0) / 1000, 1)} s. Tracking…`);
  return pack();
}

// ---------- replay and saving ----------
let hist = [];

function keep(tr) {
  const n = tr.n;
  hist.push({
    C: tr.C.slice(0, 13 * n),
    clip: tr.clip.slice(0, 4 * n),
    ids: tr.ids.slice(0, n),
    n,
  });
}

async function replay() {
  for (const s of hist) {
    drawState(s);
    await new Promise((r) => setTimeout(r, 1000 / 24));
  }
}

function lock(on) {
  ["replay", "dl-video", "dl-svg", "go"].forEach((k) => {
    $(k).disabled = on;
  });
  $("file").disabled = on;
}

$("replay").addEventListener("click", async () => {
  lock(true);
  await replay();
  lock(false);
});

function save(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}

$("dl-video").addEventListener("click", async () => {
  const type = ["video/mp4;codecs=avc1", "video/webm;codecs=vp9", "video/webm"].find((t) =>
    window.MediaRecorder?.isTypeSupported?.(t),
  );
  if (!type) {
    $("dl-status").textContent = "This browser cannot record video; save the SVG frames instead.";
    return;
  }
  lock(true);
  $("dl-status").textContent = "Recording…";
  // Record a 2D copy of the view: WebGL canvases do not reliably feed captureStream in every browser.
  const cv = document.createElement("canvas");
  cv.width = cv.height = 512;
  const cg = cv.getContext("2d");
  const copy = () => cg.drawImage($("view"), 0, 0);
  if (hist.length) drawCanvasState(hist[0]);
  copy();
  const stream = cv.captureStream(24);
  const rec = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 8e6 });
  const chunks = [];
  rec.ondataavailable = (e) => {
    if (e.data.size) chunks.push(e.data);
  };
  const done = new Promise((r) => {
    rec.onstop = r;
  });
  rec.start(250);
  for (const s of hist) {
    drawCanvasState(s);
    copy();
    await new Promise((r) => setTimeout(r, 1000 / 24));
  }
  await new Promise((r) => setTimeout(r, 300));
  rec.stop();
  stream.getTracks().forEach((t) => t.stop());
  await done;
  save(new Blob(chunks, { type }), `svgvideo-${mode}.${type.startsWith("video/mp4") ? "mp4" : "webm"}`);
  $("dl-status").textContent = "";
  lock(false);
});

$("dl-svg").addEventListener("click", async () => {
  lock(true);
  $("dl-status").textContent = "Writing SVG files…";
  try {
    const enc = new TextEncoder();
    const files = [];
    for (let f = 0; f < hist.length; f++) {
      files.push({ name: `${String(f).padStart(5, "0")}.svg`, data: enc.encode(frameSvg(hist[f])) });
    }
    save(await zip(files), "svgvideo-frames.zip");
    $("dl-status").textContent = "";
  } catch (e) {
    console.error(e);
    $("dl-status").textContent = `Could not write the zip: ${e.message || e}`;
  }
  lock(false);
});

// Shapes as SVG, as in SVG Painter's toSvg: C = [type, geometry x8, r, g, b, alpha]; clip = x0, y0, x1, y1.
function shapeSvg(C, o) {
  const t = C[o] | 0;
  const rgb = `rgb(${Math.round(C[o + 9] * 255)},${Math.round(C[o + 10] * 255)},${Math.round(C[o + 11] * 255)})`;
  const a = f2(C[o + 12]);
  if (t === 0 || t === 1) {
    const cx = C[o + 1];
    const cy = C[o + 2];
    const hw = C[o + 3];
    const hh = C[o + 4];
    const ang = C[o + 5];
    const tr = ang ? ` transform="rotate(${f2((ang * 180) / Math.PI)} ${f2(cx)} ${f2(cy)})"` : "";
    return t === 0
      ? `<rect x="${f2(cx - hw)}" y="${f2(cy - hh)}" width="${f2(2 * hw)}" height="${f2(2 * hh)}"${tr} fill="${rgb}" fill-opacity="${a}"/>`
      : `<ellipse cx="${f2(cx)}" cy="${f2(cy)}" rx="${f2(hw)}" ry="${f2(hh)}"${tr} fill="${rgb}" fill-opacity="${a}"/>`;
  }
  if (t === 2) {
    return `<polygon points="${f2(C[o + 1])},${f2(C[o + 2])} ${f2(C[o + 3])},${f2(C[o + 4])} ${f2(C[o + 5])},${f2(C[o + 6])}" fill="${rgb}" fill-opacity="${a}"/>`;
  }
  if (t === 4) {
    const P = [0, 1, 2, 3].map((i) => [C[o + 1 + 2 * i], C[o + 2 + 2 * i]]);
    const mid = P.map((p, i) => [(p[0] + P[(i + 1) % 4][0]) / 2, (p[1] + P[(i + 1) % 4][1]) / 2]);
    let d = `M${f2(mid[3][0])} ${f2(mid[3][1])}`;
    for (let i = 0; i < 4; i++) d += `Q${f2(P[i][0])} ${f2(P[i][1])} ${f2(mid[i][0])} ${f2(mid[i][1])}`;
    return `<path d="${d}Z" fill="${rgb}" fill-opacity="${a}" fill-rule="evenodd"/>`;
  }
  return `<path d="M${f2(C[o + 1])} ${f2(C[o + 2])}Q${f2(C[o + 3])} ${f2(C[o + 4])} ${f2(C[o + 5])} ${f2(C[o + 6])}" fill="none" stroke="${rgb}" stroke-opacity="${a}" stroke-width="${f2(C[o + 7])}" stroke-linecap="round"/>`;
}

function frameSvg(s) {
  const rects = new Map();
  let body = "";
  let cur = "";
  for (let i = 0; i < s.n; i++) {
    const [x0, y0, x1, y1] = s.clip.subarray(4 * i, 4 * i + 4);
    const full = x0 <= 0 && y0 <= 0 && x1 >= 512 && y1 >= 512;
    const key = full ? "" : [x0, y0, x1, y1].map(f2).join(",");
    if (key && !rects.has(key)) rects.set(key, `c${rects.size + 1}`);
    if (key !== cur) {
      body += (cur ? "</g>\n" : "") + (key ? `<g clip-path="url(#${rects.get(key)})">\n` : "");
      cur = key;
    }
    body += shapeSvg(s.C, 13 * i) + "\n";
  }
  if (cur) body += "</g>\n";
  const defs = rects.size
    ? "<defs>" +
      [...rects]
        .map(([k, id]) => {
          const [x0, y0, x1, y1] = k.split(",").map(Number);
          return `<clipPath id="${id}"><rect x="${f2(x0)}" y="${f2(y0)}" width="${f2(x1 - x0)}" height="${f2(y1 - y0)}"/></clipPath>`;
        })
        .join("") +
      "</defs>\n"
    : "";
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">\n${defs}<rect width="512" height="512" fill="#fff"/>\n${body}</svg>\n`;
}

// Minimal zip writer (deflate where CompressionStream exists, else stored).
const CRC = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(b) {
  let c = 0xffffffff;
  for (let i = 0; i < b.length; i++) c = CRC[(c ^ b[i]) & 255] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

async function zip(files) {
  const parts = [];
  const central = [];
  let off = 0;
  const deflate = typeof CompressionStream === "function";
  for (const f of files) {
    const name = new TextEncoder().encode(f.name);
    const crc = crc32(f.data);
    const n = f.data.length;
    const body = deflate
      ? new Uint8Array(
          await new Response(
            new Blob([f.data]).stream().pipeThrough(new CompressionStream("deflate-raw")),
          ).arrayBuffer(),
        )
      : f.data;
    const h = new DataView(new ArrayBuffer(30));
    h.setUint32(0, 0x04034b50, true);
    h.setUint16(4, 20, true);
    h.setUint16(8, deflate ? 8 : 0, true);
    h.setUint16(12, 0x21, true);
    h.setUint32(14, crc, true);
    h.setUint32(18, body.length, true);
    h.setUint32(22, n, true);
    h.setUint16(26, name.length, true);
    parts.push(h, name, body);
    const c = new DataView(new ArrayBuffer(46));
    c.setUint32(0, 0x02014b50, true);
    c.setUint16(4, 20, true);
    c.setUint16(6, 20, true);
    c.setUint16(10, deflate ? 8 : 0, true);
    c.setUint16(14, 0x21, true);
    c.setUint32(16, crc, true);
    c.setUint32(20, body.length, true);
    c.setUint32(24, n, true);
    c.setUint16(28, name.length, true);
    c.setUint32(42, off, true);
    central.push(c, name);
    off += 30 + name.length + body.length;
  }
  const size = central.reduce((a, x) => a + x.byteLength, 0);
  const e = new DataView(new ArrayBuffer(22));
  e.setUint32(0, 0x06054b50, true);
  e.setUint16(8, files.length, true);
  e.setUint16(10, files.length, true);
  e.setUint32(12, size, true);
  e.setUint32(16, off, true);
  return new Blob([...parts, ...central, e], { type: "application/zip" });
}

// ---------- demo reels ----------
$("reels").replaceChildren(
  ...(CFG.reels || []).map((r) => {
    const fig = document.createElement("figure");
    fig.className = "reel";
    const v = document.createElement("video");
    Object.assign(v, {
      src: r.video,
      poster: r.poster || "",
      muted: true,
      loop: true,
      autoplay: true,
      playsInline: true,
      controls: true,
      preload: "metadata",
    });
    v.setAttribute("aria-label", `${r.title}: source, tracked shapes, outlines`);
    const cap = document.createElement("figcaption");
    const head = document.createElement("div");
    head.className = "reel-head";
    const title = document.createElement("span");
    title.className = "reel-title";
    title.textContent = r.title;
    head.append(title);
    if (r.svg) {
      const a = document.createElement("a");
      a.href = r.svg;
      a.textContent = "SVG frames (.zip)";
      a.download = "";
      head.append(a);
    }
    const meta = document.createElement("span");
    meta.className = "meta";
    meta.textContent = r.meta || "";
    cap.append(head, meta);
    fig.append(v, cap);
    return fig;
  }),
);
$("reels").closest("section").hidden = !(CFG.reels || []).length;

// ---------- device ----------
function setBadge(text, state, title = "") {
  const el = $("devline");
  el.textContent = text;
  el.title = title;
  el.classList.toggle("ok", state === "ok");
  el.classList.toggle("err", state === "err");
}

function syncBackendUI() {
  if (st.backend === "wasm") {
    st.prec = 32;
    syncPrec();
    $("prec16").disabled = true;
    $("prec16").title = "Half precision requires WebGPU with shader-f16";
    const th = st.wasmThreads;
    const hw = navigator.hardwareConcurrency || 1;
    setBadge(
      `CPU · WASM · ${th} thread${th > 1 ? "s" : ""}`,
      "",
      th > 1
        ? `Multi-threaded ONNX Runtime WASM (${th} threads)`
        : `Single-threaded ONNX Runtime WASM${hw > 1 ? " (enable COOP/COEP headers for multi-threading)" : ""}`,
    );
  } else {
    $("prec16").disabled = !st.f16;
    $("prec16").title = st.f16 ? "" : "Half precision requires WebGPU shader-f16";
    if (!st.f16 && st.prec !== 32) {
      st.prec = 32;
      syncPrec();
    }
    setBadge(st.webgpuLabel, "ok", st.webgpuTitle);
  }
}

async function detect() {
  const hw = navigator.hardwareConcurrency || 1;
  const line = `${hw || "?"} CPU threads`;
  st.wasmThreads = self.crossOriginIsolated ? Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1)) : 1;
  if (!navigator.gpu) {
    st.hasWebGPU = false;
    $("be-webgpu").disabled = true;
    $("be-webgpu").title = `No WebGPU in this browser · ${line}`;
    st.backend = "wasm";
  } else {
    try {
      const ad = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!ad) throw new Error("no adapter");
      const i = ad.info || {};
      st.hasWebGPU = true;
      st.gpuInfo =
        [i.vendor, i.architecture, i.device, i.description].filter(Boolean).join(" ").trim() ||
        "WebGPU adapter (model hidden by browser)";
      st.f16 = ad.features.has("shader-f16");
      const shortGpu = [i.vendor, i.architecture].filter(Boolean).join(" ").trim();
      st.webgpuLabel = shortGpu
        ? `WebGPU · ${shortGpu} · ${st.f16 ? "fp16" : "fp32"}`
        : `WebGPU · ${st.f16 ? "fp16" : "fp32"}`;
      st.webgpuTitle = `${st.gpuInfo} · ${line} · Half-precision shaders: ${st.f16 ? "yes" : "no"}`;
    } catch {
      st.hasWebGPU = false;
      $("be-webgpu").disabled = true;
      $("be-webgpu").title = `WebGPU gave no graphics adapter · ${line}`;
      st.backend = "wasm";
    }
  }
  const reqBe = new URLSearchParams(location.search).get("backend");
  if (reqBe === "wasm") st.backend = "wasm";
  else if (reqBe === "webgpu" && st.hasWebGPU) st.backend = "webgpu";
  syncBackend();
  syncBackendUI();
  return true;
}

// ---------- start ----------
$("credits").textContent = CFG.credits || "";
try {
  setupGL();
} catch (e) {
  console.error(e);
}

(async () => {
  previewClip();
  await detect();
  try {
    await getOrt();
    $("go").disabled = false;
    $("go").textContent = "Track";
    if (st.backend === "wasm") {
      const why = !st.hasWebGPU ? "WebGPU unavailable — using CPU (WASM) fallback." : "Using CPU (WASM).";
      status(`Ready. ${why} Weights download on first run (~36 MB, full precision).`);
    } else {
      status(
        `Ready. Weights download on first run (${st.prec === 16 ? "~20 MB in half precision" : "~36 MB in full precision"}).`,
      );
    }
  } catch (e) {
    status("Could not load ONNX Runtime: " + (e.message || e), true);
  }
})();
