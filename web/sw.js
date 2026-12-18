/**
 * Signal — Service Worker for offline capability & PWA caching
 */

const CACHE_NAME = "signal-pwa-v30";
const ASSET_VERSION = "38";
const MODEL_VERSION = "5a78d03ad7";

const PRECACHE_URLS = [
  "./",
  "./index.html",
  "./presenter.html",
  "./404.html",
  `./styles.css?v=${ASSET_VERSION}`,
  "./manifest.webmanifest",
  `./public/model/words.json?v=${MODEL_VERSION}`,
  `./public/model/gesture_mlp.json?v=${MODEL_VERSION}`,
  `./public/model/sequence_mlp.json?v=${MODEL_VERSION}`,
  `./src/audio.js?v=${ASSET_VERSION}`,
  `./src/boot-check.js?v=${ASSET_VERSION}`,
  `./src/calibration.js?v=${ASSET_VERSION}`,
  `./src/classifier.js?v=${ASSET_VERSION}`,
  `./src/commands.js?v=${ASSET_VERSION}`,
  `./src/commit.js?v=${ASSET_VERSION}`,
  `./src/demo.js?v=${ASSET_VERSION}`,
  `./src/demo-data.js?v=${ASSET_VERSION}`,
  `./src/features.js?v=${ASSET_VERSION}`,
  `./src/geometry.js?v=${ASSET_VERSION}`,
  `./src/guide.js?v=${ASSET_VERSION}`,
  `./src/handshape.js?v=${ASSET_VERSION}`,
  `./src/main.js?v=${ASSET_VERSION}`,
  `./src/motion.js?v=${ASSET_VERSION}`,
  `./src/pip.js?v=${ASSET_VERSION}`,
  `./src/practice.js?v=${ASSET_VERSION}`,
  `./src/presenter.js?v=${ASSET_VERSION}`,
  `./src/recognizer.js?v=${ASSET_VERSION}`,
  `./src/rules.js?v=${ASSET_VERSION}`,
  `./src/sequence.js?v=${ASSET_VERSION}`,
  `./src/session.js?v=${ASSET_VERSION}`,
  `./src/speech.js?v=${ASSET_VERSION}`,
  `./src/telemetry.js?v=${ASSET_VERSION}`,
  `./src/translate.js?v=${ASSET_VERSION}`,
  `./src/ui-guide.js?v=${ASSET_VERSION}`,
  `./src/words.js?v=${ASSET_VERSION}`,
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => cache.addAll(PRECACHE_URLS))
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys.map((key) => {
            if (key !== CACHE_NAME) {
              return caches.delete(key);
            }
          }),
        ),
      )
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (event) => {
  const { request } = event;

  // Only handle GET requests and http/https schemes
  if (request.method !== "GET" || !request.url.startsWith("http")) {
    return;
  }

  // Handle same-origin assets with cache-first, network fallback
  const url = new URL(request.url);
  if (url.origin === self.location.origin) {
    event.respondWith(
      caches
        .match(request)
        .then((cached) => cached || caches.match(request, { ignoreSearch: true }))
        .then((cachedResponse) => {
          if (cachedResponse) {
            // Revalidate in background for HTML/JS
            fetch(request)
              .then((networkResponse) => {
                if (networkResponse && networkResponse.ok) {
                  caches.open(CACHE_NAME).then((cache) => cache.put(request, networkResponse));
                }
              })
              .catch(() => {});
            return cachedResponse;
          }

          return fetch(request).then((networkResponse) => {
            if (networkResponse && networkResponse.ok) {
              const clone = networkResponse.clone();
              caches.open(CACHE_NAME).then((cache) => cache.put(request, clone));
            }
            return networkResponse;
          });
        }),
    );
    return;
  }

  // Handle CDN / external assets (fonts, MediaPipe) with network-first, fallback to cache
  event.respondWith(
    fetch(request)
      .then((networkResponse) => {
        if (networkResponse && networkResponse.ok) {
          const clone = networkResponse.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(request, clone));
        }
        return networkResponse;
      })
      .catch(() => caches.match(request)),
  );
});
