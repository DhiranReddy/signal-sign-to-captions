/* Plain script, not a module: it must still run when module loading is
   exactly what failed (opening the file directly, or a blocked CDN). */
(function () {
  var note = document.getElementById("onboard-note");
  var btn = document.getElementById("start-btn");
  var originalNote = note ? note.innerHTML : "";
  var SLOW = "Still downloading the recognizer";

  // Called by main.js once the recognizer is ready.
  window.signalRestoreNote = function () {
    if (note && note.textContent.indexOf(SLOW) === 0) note.innerHTML = originalNote;
  };

  function fail(html) {
    if (note) note.innerHTML = html;
    if (btn) btn.disabled = true;
  }

  if (location.protocol === "file:") {
    fail(
      "Signal has to be served over http — opening the file directly " +
        "blocks ES modules and the camera. Run " +
        "<code>python3 tools/devserver.py</code> and open " +
        "<code>http://localhost:4173</code>.",
    );
    return;
  }

  window.addEventListener(
    "error",
    function (event) {
      if (event.target && event.target.tagName === "SCRIPT") {
        fail(
          "The app scripts failed to load. If you are offline, the " +
            "MediaPipe CDN is unreachable. Check the browser console.",
        );
      }
    },
    true,
  );

  // If the module never boots, say so rather than sitting on "loading…".
  // A module that did boot but is still loading is a slow first download
  // (~20 MB of WASM): telling that user to reload would restart it.
  setTimeout(function () {
    var status = document.getElementById("status-model");
    if (!status || status.textContent !== "loading…") return;
    if (window.signalBooted) {
      if (note) {
        note.textContent =
          SLOW + " — the first visit fetches about 20 MB; later visits load from cache.";
      }
      return;
    }
    fail(
      "The recognizer did not start. Hard-reload the page " +
        "(<code>Cmd/Ctrl + Shift + R</code>) to clear a cached old copy.",
    );
  }, 15000);
})();
