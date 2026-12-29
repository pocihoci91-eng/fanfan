"use strict";
// Only app files from the public build are cached. Never intercept requests
// to shops or images chosen from the user's library.
const CACHE = "fanfan-pocket-8baded8906f1";
const BUILD_TAG = "c66d5cf595a6";
const shell = ["index.html","app.js","app.css","vision-worker.js","icon-192.png","icon-512.png","apple-touch-icon.png","app.webmanifest","notices.txt"];
const checksums = {"ort.wasm.min.js":"654435ead2d823e56d5893ec53be49f6ddb7e827096561aae63501071470cf23","ort-wasm-simd.wasm":"6783fcd6647ce1b426a527c31412a9c40894552faa609e9c931b3239a3438071","detect.onnx":"3439588c030faea393a54515f51e983d8e155b19a2e8aba7891934c1cf0de526","recognize.onnx":"48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b","characters.json":"382d42a03ac413dbc306f3305e2e0efea0bb51754cd9cae9e04308deef182c31","u2netp.onnx":"309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8","pose.onnx":"9ed73a92c5895d2b635ff89a87edd7c60934bd3eb06898adbc5d766d1e43e3db","yunet.onnx":"8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4","parser.onnx":"4f9d3e4fcf3e0b677ee0cf9810ebccdc7f478f9c69a60d38267bad598799ef73","ort-wasm.wasm":"969afd00c79afead28a90b6acd01bd64abe4b5ac8bc9650c3dee3aefc6e0cea6"};
// Match ORT's runtime choice so a browser without SIMD can work offline too.
const simd =
  typeof WebAssembly !== "undefined" &&
  WebAssembly.validate(
    Uint8Array.of(
      0,
      97,
      115,
      109,
      1,
      0,
      0,
      0,
      1,
      5,
      1,
      96,
      0,
      1,
      123,
      3,
      2,
      1,
      0,
      10,
      10,
      1,
      8,
      0,
      65,
      0,
      253,
      15,
      253,
      98,
      11,
    ),
  );
const models = ["ort.wasm.min.js","ort-wasm-simd.wasm","detect.onnx","recognize.onnx","characters.json","u2netp.onnx","pose.onnx","yunet.onnx","parser.onnx"].map((name) => (!simd && name === "ort-wasm-simd.wasm" ? "ort-wasm.wasm" : name));
const resources = [...shell, ...Object.keys(checksums)];
// The production host redirects /index.html to /. Cache the final address so
// an offline navigation receives a non-redirected response.
const urlFor = (file) => new URL(file === "index.html" ? "./" : "./" + file, self.registration.scope).href;
const allowed = new Set(resources.map(urlFor));
const pending = new Map();
async function reuseModels(target) {
  // Transfer only byte-identical files from a previous version, one at a
  // time to keep the temporary memory required for updates small on phones.
  const old = (await caches.keys()).filter((k) => k.startsWith("fanfan-pocket-") && k !== CACHE).reverse();
  if (!old.length || !self.crypto?.subtle) return;
  for (const f of models) {
    const u = urlFor(f);
    if (await target.match(u)) continue;
    for (const name of old) {
      try {
        const r = await (await caches.open(name)).match(u);
        if (!r?.ok || r.redirected) continue;
        const digest = await crypto.subtle.digest("SHA-256", await r.clone().arrayBuffer());
        const hex = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
        if (hex !== checksums[f]) continue;
        await target.put(u, r);
        break;
      } catch (_) {}
    }
  }
}
async function cacheFile(file, cache) {
  const u = urlFor(file);
  const ready = await cache.match(u);
  if (ready) return ready;
  if (!pending.has(u)) {
    const task = (async () => {
      const r = await fetch(u, { cache: "no-cache", credentials: "omit", referrerPolicy: "no-referrer" });
      if (
        r.ok &&
        !r.redirected &&
        (!file.endsWith(".html") ? !/text\/html/i.test(r.headers.get("content-type")) : true)
      )
        await cache.put(u, r.clone()).catch(() => {});
      return r;
    })();
    pending.set(u, task);
    task.finally(() => pending.delete(u)).catch(() => {});
  }
  return (await pending.get(u)).clone();
}
async function warm(list) {
  const cache = await caches.open(CACHE);
  const queue = [...list];
  const next = async () => {
    while (queue.length) {
      const file = queue.shift();
      try {
        await cacheFile(file, cache);
      } catch (_) {}
    }
  };
  await Promise.all([next(), next()]);
}
self.addEventListener("install", (event) =>
  event.waitUntil(
    (async () => {
      // A rollout can briefly serve an old app.js with a new worker. Verify
      // the pair before touching Cache Storage so a retry starts cleanly.
      const appUrl = urlFor("app.js");
      const script = await fetch(appUrl, { cache: "no-cache", credentials: "omit", referrerPolicy: "no-referrer" });
      if (!script.ok || script.redirected || !(await script.clone().text()).includes('const POCKET_BUILD = "' + BUILD_TAG + '"'))
        throw Error("Application update incomplete");
      const cache = await caches.open(CACHE);
      await Promise.all(
        shell.map(async (file) => {
          if (file === "app.js") return cache.put(appUrl, script);
          const res = await cacheFile(file, cache);
          if (!res.ok || !(await cache.match(urlFor(file)))) throw Error("Missing " + file);
        }),
      );
      await reuseModels(cache).catch(() => {});
      await self.skipWaiting();
    })(),
  ),
);
self.addEventListener("activate", (event) =>
  event.waitUntil(
    (async () => {
      await self.clients.claim();
      for (const key of await caches.keys())
        if (key.startsWith("fanfan-pocket-") && key !== CACHE) await caches.delete(key);
    })(),
  ),
);
self.addEventListener("message", (event) => {
  if (event.data?.type === "release") {
    event.ports[0]?.postMessage({ tag: BUILD_TAG });
    return;
  }
  if (event.data?.type === "portrait" && typeof event.data?.ticket === "number") {
    // Sent only after the user selects a portrait. Do not send landmarks,
    // dimensions, names or photos. Coalesce concurrent worker requests.
    event.waitUntil(
      (async () => {
        const cache = await caches.open(CACHE);
        const list = models.filter(
          (f) => f === "ort.wasm.min.js" || f.endsWith(".wasm") || f === "yunet.onnx" || f === "parser.onnx",
        );
        let done = 0;
        const status = () =>
          event.source?.postMessage({
            type: "portrait-progress",
            ticket: event.data.ticket,
            done,
            total: list.length,
          });
        status();
        await Promise.all(
          list.map(async (f) => {
            try {
              const response = await cacheFile(f, cache);
              if (response.ok) {
                done++;
                status();
              }
            } catch (_) {}
          }),
        );
      })(),
    );
    return;
  }
  if (!["prepare", "status"].includes(event.data?.type)) return;
  event.waitUntil(
    (async () => {
      if (event.data.type === "prepare") await warm(models);
      const cache = await caches.open(CACHE);
      const keys = new Set((await cache.keys()).map((k) => k.url));
      event.source?.postMessage({ type: "status", tag: BUILD_TAG, ready: models.every((f) => keys.has(urlFor(f))) });
    })(),
  );
});
self.addEventListener("fetch", (event) => {
  const r = event.request;
  if (r.method !== "GET" || !r.url.startsWith(self.registration.scope)) return;
  const u = new URL(r.url);
  u.search = "";
  u.hash = "";
  if (
    r.mode === "navigate" &&
    (u.href === self.registration.scope || u.href === new URL("./index.html", self.registration.scope).href)
  )
    u.href = urlFor("index.html");
  if (!allowed.has(u.href)) return;
  const f = resources.find((f) => urlFor(f) === u.href);
  event.respondWith(
    caches
      .open(CACHE)
      .then((c) => cacheFile(f, c))
      .catch(() => fetch(r)),
  );
});
