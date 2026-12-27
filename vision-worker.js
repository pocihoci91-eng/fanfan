"use strict";
// Only model tensors enter this worker. All files are shipped with the app.
importScripts("./ort.wasm.min.js");
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = new URL("./", self.location.href).href;
ort.env.logLevel = "error";
const sessions = new Map();
async function load(model) {
  if (sessions.has(model)) return sessions.get(model);
  if (!["pose", "yunet", "parser", "u2netp", "detect", "recognize"].includes(model))
    throw new Error("unknown model");
  const session = await ort.InferenceSession.create("./" + model + ".onnx", {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
    enableCpuMemArena: false,
    enableMemPattern: false,
  });
  sessions.set(model, session);
  return session;
}
function channels(data, size) {
  const n = size * size,
    arr = new Float32Array(n * 3);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    arr[i] = (data[j] / 255 - 0.485) / 0.229;
    arr[i + n] = (data[j + 1] / 255 - 0.456) / 0.224;
    arr[i + 2 * n] = (data[j + 2] / 255 - 0.406) / 0.225;
  }
  return new ort.Tensor("float32", arr, [1, 3, size, size]);
}
let alphabet = null;
async function ocr(model, width, height, count, data, session) {
  const n = width * height,
    input = new Float32Array(n * 3 * count);
  for (let k = 0; k < count; k++)
    for (let j = 0; j < n; j++) {
      const i = (k * n + j) * 4,
        z = k * n * 3 + j;
      if (model === "detect") {
        input[z] = (data[i + 2] / 255 - 0.485) / 0.229;
        input[z + n] = (data[i + 1] / 255 - 0.456) / 0.224;
        input[z + 2 * n] = (data[i] / 255 - 0.406) / 0.225;
      } else if (data[i + 3] > 0) {
        input[z] = data[i + 2] / 127.5 - 1;
        input[z + n] = data[i + 1] / 127.5 - 1;
        input[z + 2 * n] = data[i] / 127.5 - 1;
      }
    }
  const x = new ort.Tensor("float32", input, [count, 3, height, width]);
  const result = await session.run({ [session.inputNames[0]]: x }),
    tensor = result[session.outputNames[0]];
  let out;
  if (model === "detect") {
    const a = new Uint8Array(n);
    for (let i = 0; i < n; i++) a[i] = tensor.data[i] > 0.31 ? 1 : 0;
    out = { a, width, height };
  } else {
    if (!alphabet) {
      const r = await fetch("./characters.json");
      if (!r.ok) throw new Error("缺少字典");
      alphabet = await r.json();
    }
    const [b, t, m] = tensor.dims,
      probs = tensor.data;
    out = [];
    for (let k = 0; k < b; k++) {
      let last = 0,
        sum = 0,
        chars = 0,
        text = "";
      for (let j = 0; j < t; j++) {
        const start = (k * t + j) * m;
        let best = 0;
        for (let z = 1; z < m; z++) if (probs[start + z] > probs[start + best]) best = z;
        if (best && last !== best && alphabet[best] !== undefined) {
          text += alphabet[best];
          sum += probs[start + best];
          chars++;
        }
        last = best;
      }
      out.push({ text: text.trim(), confidence: chars ? sum / chars : 0 });
    }
  }
  tensor.dispose?.();
  x.dispose?.();
  return out;
}
// YuNet returns boxes and five 2-D landmarks only. No feature vectors,
// recognition or remote photo service. This model uses unnormalised BGR.
async function faces(data, size, session) {
  const n = size * size,
    bgr = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    bgr[i] = data[4 * i + 2];
    bgr[i + n] = data[4 * i + 1];
    bgr[i + 2 * n] = data[4 * i];
  }
  const input = new ort.Tensor("float32", bgr, [1, 3, size, size]);
  const result = await session.run({ [session.inputNames[0]]: input });
  const list = [];
  try {
    for (const stride of [8, 16, 32]) {
      const cls = result["cls_" + stride].data,
        obj = result["obj_" + stride].data;
      const boxes = result["bbox_" + stride].data,
        marks = result["kps_" + stride].data;
      const dim = size / stride;
      for (let i = 0; i < dim * dim; i++) {
        const score = Math.sqrt(Math.min(1, Math.max(0, cls[i])) * Math.min(1, Math.max(0, obj[i])));
        if (score < 0.48) continue;
        const x = i % dim,
          y = Math.floor(i / dim);
        const cx = (x + boxes[i * 4]) * stride,
          cy = (y + boxes[i * 4 + 1]) * stride;
        const w = Math.exp(boxes[i * 4 + 2]) * stride,
          h = Math.exp(boxes[i * 4 + 3]) * stride;
        const pts = Array.from({ length: 5 }, (_, j) => ({
          x: (x + marks[i * 10 + 2 * j]) * stride,
          y: (y + marks[i * 10 + 2 * j + 1]) * stride,
          c: score,
        }));
        if (w >= 9 && h >= 12 && w <= size && h <= size * 1.21) list.push({ cx, cy, w, h, pts, score });
      }
    }
  } finally {
    input.dispose?.();
    for (const a of Object.values(result)) a.dispose?.();
  }
  const keep = [];
  for (const f of list.sort((a, b) => b.score - a.score)) {
    if (
      !keep.some(
        (k) => Math.abs(k.cx - f.cx) < (k.w + f.w) * 0.42 && Math.abs(k.cy - f.cy) < (k.h + f.h) * 0.42,
      )
    )
      keep.push(f);
    if (keep.length === 6) break;
  }
  return keep;
}
let queue = Promise.resolve();
self.onmessage = (ev) => {
  const { id, model, bytes, size } = ev.data;
  queue = queue
    .then(async () => {
      const session = await load(model);
      const data = new Uint8Array(bytes);
      if (model === "recognize" || model === "detect") {
        const { width, height, count } = ev.data,
          out = await ocr(model, width, height, count, data, session);
        self.postMessage({ id, values: out }, out.a ? [out.a.buffer] : []);
        return;
      }
      if (model === "yunet") {
        const located = await faces(data, size, session);
        self.postMessage({ id, values: located });
        return;
      }
      let input;
      if (model === "pose") {
        const rgb = new Uint8Array(size * size * 3);
        for (let i = 0; i < size * size; i++) {
          rgb[3 * i] = data[4 * i];
          rgb[3 * i + 1] = data[4 * i + 1];
          rgb[3 * i + 2] = data[4 * i + 2];
        }
        input = new ort.Tensor("uint8", rgb, [1, size, size, 3]);
      } else input = channels(data, size);
      const result = await session.run({ [session.inputNames[0]]: input }, [session.outputNames[0]]);
      const output = result[session.outputNames[0]],
        values = output.data.slice();
      const dims = output.dims;
      input.dispose?.();
      output.dispose?.();
      self.postMessage({ id, values, dims }, [values.buffer]);
    })
    .catch((err) => self.postMessage({ id, error: String(err.message || err).slice(0, 320) }));
};
