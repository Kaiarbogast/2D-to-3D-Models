"""The built-in page of rule S15 (private).

One self-contained HTML document: its style and its script are inside it and
it loads nothing from any other address.  Everything that came from the
server or from the person using the page is put on screen as plain text
(``textContent``), never as HTML.  Files are fetched by the script - so that
the password can travel in a header - and offered as downloads.
"""

from __future__ import annotations

PAGE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>sketch2piece</title>
<style>
  :root { color-scheme: light dark; --edge: #8886; --accent: #2f6fd0; --good: #1f8a4c; --bad: #c0392b; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 16px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 46rem; margin: 0 auto; padding: 1.5rem 1rem 4rem; }
  h1 { margin: 0 0 .25rem; font-size: 1.7rem; }
  h2 { margin: 2rem 0 .5rem; font-size: 1.25rem; }
  h3 { margin: 1.25rem 0 .25rem; font-size: 1rem; }
  p { margin: .5rem 0; }
  .note { opacity: .8; font-size: .9rem; }
  form { display: grid; gap: .9rem; margin-top: 1.25rem; }
  label { display: grid; gap: .25rem; font-weight: 600; }
  label span { font-weight: 400; opacity: .8; font-size: .9rem; }
  input, textarea, button { font: inherit; }
  input[type=text], input[type=password], textarea {
    width: 100%; padding: .5rem .6rem; border: 1px solid var(--edge); border-radius: .4rem; background: transparent; color: inherit; }
  input[type=file] { padding: .4rem 0; }
  button { cursor: pointer; padding: .55rem 1rem; border: 1px solid var(--edge); border-radius: .4rem; background: transparent; color: inherit; }
  button.main { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; justify-self: start; }
  button:disabled { opacity: .55; cursor: default; }
  img { max-width: 100%; height: auto; border: 1px solid var(--edge); border-radius: .4rem; }
  #chosen { max-height: 12rem; justify-self: start; }
  #status { font-weight: 600; white-space: pre-wrap; }
  #status.good { color: var(--good); }
  #status.bad { color: var(--bad); }
  ul { margin: .25rem 0; padding-left: 1.2rem; }
  #files { list-style: none; padding: 0; display: grid; gap: .4rem; }
  #files li { display: flex; flex-wrap: wrap; align-items: center; gap: .6rem; }
  #files small { opacity: .8; }
  #warnings li { white-space: pre-wrap; }
</style>
</head>
<body>
<main>
  <h1>sketch2piece</h1>
  <p>Pick a rough colour sketch, say in a few words what it shows, and get a 3D game piece back.</p>
  <p id="server" class="note">Asking the server how it is set up ...</p>

  <form id="form">
    <label>Sketch
      <span>A picture file (PNG, JPEG, BMP, GIF or WebP): one object, seen from the front, on a plain background.</span>
      <input id="file" type="file" accept="image/png,image/jpeg,image/bmp,image/gif,image/webp">
    </label>
    <img id="chosen" alt="The sketch you picked" hidden>
    <label>Description
      <span>What the sketch shows, for example: a green dragon with red wings</span>
      <textarea id="desc" rows="3" maxlength="10000"></textarea>
    </label>
    <label>Name for the files
      <span>Letters, digits, - and _ only. Leave empty to use the name of the picture.</span>
      <input id="name" type="text" maxlength="64" autocomplete="off">
    </label>
    <label>Password
      <span id="pwnote">Only needed if the server was started with one.</span>
      <input id="pw" type="password" autocomplete="off">
    </label>
    <button id="send" class="main" type="submit">Make the piece</button>
  </form>

  <section id="result" hidden>
    <h2>Result</h2>
    <p id="status" role="status"></p>
    <p id="facts" class="note"></p>
    <img id="preview" alt="Preview of the finished piece" hidden>
    <div id="warnbox" hidden>
      <h3>Notes from the build</h3>
      <ul id="warnings"></ul>
    </div>
    <div id="filebox" hidden>
      <h3>Files</h3>
      <ul id="files"></ul>
      <p id="viewerline" class="note" hidden></p>
    </div>
  </section>
</main>
<script>
(function () {
  "use strict";

  var LABELS = {
    glb: "3D model with its colours - for games, Blender and viewers",
    sprites: "Sprite sheet - the piece pictured from all round",
    sprites_meta: "Description of the sprite sheet",
    preview: "Preview picture",
    viewer: "3D viewer page - open the downloaded file in a browser",
    stl: "Shape only - for 3D printing",
    obj: "Model - keep the two files below next to it",
    mtl: "Material file of the .obj",
    texture: "Texture picture of the .obj",
    ply: "Model with a colour per point",
    blend: "Blender file",
    render: "Picture rendered by Blender",
    recipe: "The recipe that was used",
    regions: "The sketch as numbered colour regions",
    prompt: "What a model was (or would be) asked",
    response: "What the model answered",
    schema: "The answer format for a model"
  };
  var ORDER = Object.keys(LABELS);
  var ORIGINS = { model: "the model", baseline: "the built-in rules", file: "the recipe that was sent" };

  var busy = false;
  var chosenUrl = null;
  var previewUrl = null;

  function el(id) { return document.getElementById(id); }
  function empty(node) { while (node.firstChild) { node.removeChild(node.firstChild); } }
  function sleep(ms) { return new Promise(function (done) { setTimeout(done, ms); }); }
  function setStatus(text, kind) {
    var node = el("status");
    node.textContent = text;
    node.className = kind || "";
  }
  function headers(extra) {
    var out = extra || {};
    var password = el("pw").value;
    if (password) { out["Authorization"] = "Bearer " + password; }
    return out;
  }
  function trusted(path) {
    return typeof path === "string" && path.indexOf("/api/pieces/") === 0;
  }
  function lastPart(path) {
    var parts = String(path).split("/");
    return parts[parts.length - 1];
  }
  function tidyName(text) {
    var base = String(text || "").replace(/\.[^.]*$/, "").replace(/[^A-Za-z0-9_-]/g, "_");
    base = base.replace(/^[^A-Za-z0-9]+/, "").slice(0, 64);
    return base || "piece";
  }
  function readBase64(file) {
    return new Promise(function (done, fail) {
      var reader = new FileReader();
      reader.onerror = function () { fail(new Error("The picture could not be read.")); };
      reader.onload = function () {
        var text = String(reader.result);
        done(text.slice(text.indexOf(",") + 1));
      };
      reader.readAsDataURL(file);
    });
  }
  async function ask(path, options) {
    try {
      return await fetch(path, options);
    } catch (problem) {
      throw new Error("The server could not be reached. (If you typed a password: it may only contain plain characters.)");
    }
  }
  async function explain(response) {
    var text = "The server answered with status " + response.status + ".";
    try {
      var body = await response.json();
      if (body && body.error && typeof body.error.message === "string" && body.error.message) {
        text = body.error.message;
      }
    } catch (ignored) { /* not JSON: keep the short text */ }
    if (response.status === 401) {
      text = "The password is missing or wrong. Type the server's password in the box above and try again.";
    }
    return text;
  }
  async function fetchBlob(path) {
    if (!trusted(path)) { throw new Error("The server named a file address this page does not accept."); }
    var response = await ask(path, { headers: headers() });
    if (!response.ok) { throw new Error(await explain(response)); }
    return await response.blob();
  }
  async function save(path, name, button) {
    var before = button.textContent;
    button.disabled = true;
    button.textContent = "Fetching ...";
    try {
      var blob = await fetchBlob(path);
      var url = URL.createObjectURL(blob);
      var link = document.createElement("a");
      link.href = url;
      link.download = name;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      setTimeout(function () { URL.revokeObjectURL(url); }, 60000);
    } catch (problem) {
      setStatus(problem.message, "bad");
    } finally {
      button.disabled = false;
      button.textContent = before;
    }
  }
  function addFile(list, label, path, name) {
    var item = document.createElement("li");
    var button = document.createElement("button");
    button.type = "button";
    button.textContent = "Download " + name;
    button.addEventListener("click", function () { save(path, name, button); });
    var note = document.createElement("small");
    note.textContent = label;
    item.appendChild(button);
    item.appendChild(note);
    list.appendChild(item);
  }
  function resetResult() {
    el("result").hidden = false;
    el("facts").textContent = "";
    el("preview").hidden = true;
    el("warnbox").hidden = true;
    el("filebox").hidden = true;
    el("viewerline").hidden = true;
    empty(el("warnings"));
    empty(el("files"));
    if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
  }
  async function showDone(doc) {
    setStatus("Finished.", "good");
    var facts = [];
    var stats = doc.stats || null;
    if (stats && Array.isArray(stats.size_mm) && stats.size_mm.length === 3) {
      facts.push("Size " + stats.size_mm.map(function (n) { return Number(n).toFixed(1); }).join(" x ") + " mm");
    }
    if (stats && stats.face_count) { facts.push(Number(stats.face_count) + " triangles"); }
    if (doc.recipe_origin) { facts.push("recipe from " + (ORIGINS[doc.recipe_origin] || String(doc.recipe_origin))); }
    if (doc.timings_s && typeof doc.timings_s.total === "number") {
      facts.push("built in " + doc.timings_s.total.toFixed(1) + " s");
    }
    el("facts").textContent = facts.join(" - ");

    var warnings = Array.isArray(doc.warnings) ? doc.warnings : [];
    if (warnings.length) {
      warnings.forEach(function (text) {
        var item = document.createElement("li");
        item.textContent = String(text);
        el("warnings").appendChild(item);
      });
      el("warnbox").hidden = false;
    }

    var files = doc.files || {};
    var keys = Object.keys(files).sort(function (a, b) {
      var ia = ORDER.indexOf(a), ib = ORDER.indexOf(b);
      if (ia < 0) { ia = ORDER.length; }
      if (ib < 0) { ib = ORDER.length; }
      return ia - ib || (a < b ? -1 : a > b ? 1 : 0);
    });
    var list = el("files");
    if (trusted(doc.bundle)) {
      addFile(list, "Everything below in one zip file", doc.bundle, String(doc.name || "piece") + ".zip");
    }
    keys.forEach(function (key) {
      if (trusted(files[key])) { addFile(list, LABELS[key] || key, files[key], lastPart(files[key])); }
    });
    el("filebox").hidden = false;
    if (files.viewer) {
      el("viewerline").textContent = "To turn the piece around in 3D, download " + lastPart(files.viewer) +
        " and open it in a browser. It works on its own, without this server.";
      el("viewerline").hidden = false;
    }

    if (trusted(files.preview)) {
      try {
        var blob = await fetchBlob(files.preview);
        previewUrl = URL.createObjectURL(blob);
        el("preview").src = previewUrl;
        el("preview").hidden = false;
      } catch (problem) { /* the files can still be downloaded */ }
    }
  }
  function showFailed(doc) {
    var message = doc.error && doc.error.message ? String(doc.error.message) : "The piece could not be made.";
    setStatus("The piece could not be made: " + message, "bad");
  }
  async function follow(doc) {
    var started = Date.now();
    while (doc.status === "queued" || doc.status === "running") {
      var seconds = Math.round((Date.now() - started) / 1000);
      setStatus((doc.status === "queued" ? "Waiting for its turn" : "Building") + " ... " + seconds + " s");
      await sleep(1000);
      var response = await ask("/api/pieces/" + encodeURIComponent(doc.id), { headers: headers() });
      if (!response.ok) { throw new Error(await explain(response)); }
      doc = await response.json();
    }
    return doc;
  }
  async function make(event) {
    event.preventDefault();
    if (busy) { return; }
    var file = el("file").files[0];
    resetResult();
    if (!file) { setStatus("Pick a picture of your sketch first.", "bad"); return; }
    busy = true;
    el("send").disabled = true;
    try {
      setStatus("Sending the sketch ...");
      var body = {
        sketch: await readBase64(file),
        description: el("desc").value,
        name: tidyName(el("name").value || file.name),
        wait: false
      };
      var response = await ask("/api/pieces", {
        method: "POST",
        headers: headers({ "Content-Type": "application/json" }),
        body: JSON.stringify(body)
      });
      if (response.status !== 201 && response.status !== 202) { throw new Error(await explain(response)); }
      var doc = await follow(await response.json());
      if (doc.status === "done") { await showDone(doc); } else { showFailed(doc); }
    } catch (problem) {
      setStatus(problem && problem.message ? problem.message : "Something went wrong.", "bad");
    } finally {
      busy = false;
      el("send").disabled = false;
    }
  }
  async function greet() {
    var line = el("server");
    try {
      var response = await ask("/api/health", {});
      var health = await response.json();
      var model = health.model === "none" ? "built-in rules, no AI model"
        : "model " + String(health.model_name || health.model);
      line.textContent = "Server ready (version " + String(health.version) + ", " + model + "). " +
        (health.auth_required ? "It asks for a password." : "It asks for no password.") +
        " Other programs reach it at " + window.location.origin + ".";
      el("pwnote").textContent = health.auth_required
        ? "This server needs its password."
        : "This server needs no password - leave empty.";
    } catch (problem) {
      line.textContent = "The server did not answer the set-up question; sending a sketch may still work.";
    }
  }

  el("file").addEventListener("change", function () {
    var file = el("file").files[0];
    if (chosenUrl) { URL.revokeObjectURL(chosenUrl); chosenUrl = null; }
    if (!file) { el("chosen").hidden = true; return; }
    chosenUrl = URL.createObjectURL(file);
    el("chosen").src = chosenUrl;
    el("chosen").hidden = false;
    if (!el("name").value) { el("name").placeholder = tidyName(file.name); }
  });
  el("form").addEventListener("submit", make);
  greet();
})();
</script>
</body>
</html>
"""

PAGE_BYTES = PAGE_HTML.encode("ascii")
"""The page as it is sent.  Pure ASCII on purpose, so that it reads the same
whatever a browser assumes about its encoding."""

PAGE_POLICY = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "img-src blob: data:; connect-src 'self'; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'"
)
"""Content-Security-Policy sent with the page: the browser itself then
refuses to load anything from another address, whatever happens."""
