"""The built-in page of rule S15 (private).

One self-contained HTML document: its style and its script are inside it and
it loads nothing from any other address.  Everything that came from the
server or from the person using the page is put on screen as plain text
(``textContent``), never as HTML.  Files are fetched by the script - so that
the password can travel in a header - and offered as downloads.

For a finished piece the page also lets a person put an item on it (pick a
picture, say how it is worn and where) and take items off again; each change
is one request to the server, which rebuilds the piece.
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
  input, textarea, button, select { font: inherit; }
  input[type=text], input[type=password], input[type=number], textarea, select {
    width: 100%; padding: .5rem .6rem; border: 1px solid var(--edge); border-radius: .4rem; background: transparent; color: inherit; }
  select option { color: #111; background: #fff; }
  .row { display: grid; grid-template-columns: repeat(auto-fit, minmax(9rem, 1fr)); gap: .9rem; }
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
  #files li, #items li { display: flex; flex-wrap: wrap; align-items: center; gap: .6rem; }
  #files small { opacity: .8; }
  #items { list-style: none; padding: 0; display: grid; gap: .4rem; }
  #itembox { margin-top: 2rem; padding-top: .5rem; border-top: 1px solid var(--edge); }
  #itemstatus { font-weight: 600; white-space: pre-wrap; }
  #itemstatus.good { color: var(--good); }
  #itemstatus.bad { color: var(--bad); }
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
    <div id="itembox" hidden>
      <h2>Items</h2>
      <p class="note">Armour, a weapon, a hat: each item is one more drawing. Putting one on or taking one off
        rebuilds the piece from its drawings, which takes a few seconds.</p>
      <p id="wearing" class="note"></p>
      <ul id="items"></ul>
      <form id="itemform">
        <label>Picture of the item
          <span>Easiest: draw it on a canvas of the same shape as the piece's picture, where it should go.</span>
          <input id="ifile" type="file" accept="image/png,image/jpeg,image/bmp,image/gif,image/webp">
        </label>
        <label>Name of the item
          <span>Letters, digits, - and _ only, for example: sword. Leave empty to use the name of the picture.</span>
          <input id="iname" type="text" maxlength="40" autocomplete="off">
        </label>
        <label>How it is worn
          <select id="iplace">
            <option value="front">In front - its own shape lying on the piece (shield, chest plate, mask)</option>
            <option value="beside">Beside - joined on at the edge (sword held out, hat on top)</option>
            <option value="behind">Behind - only what sticks out is seen (cape, wings, backpack)</option>
            <option value="painted">Painted on - flat colour, no shape of its own (scar, war paint)</option>
            <option value="erase">Eraser - removes whatever it covers (a bite, a lost arm)</option>
          </select>
        </label>
        <div class="row">
          <label>Left to right
            <span>0 = left edge, 1 = right edge</span>
            <input id="ix" type="number" min="-1" max="2" step="0.05" value="0.5">
          </label>
          <label>Top to bottom
            <span>0 = top edge, 1 = bottom edge</span>
            <input id="iy" type="number" min="-1" max="2" step="0.05" value="0.5">
          </label>
          <label>Size
            <span>1 = as tall as the piece's picture</span>
            <input id="iscale" type="number" min="0.05" max="4" step="0.05" value="1">
          </label>
          <label>Turned
            <span>degrees, clockwise</span>
            <input id="irot" type="number" min="-360" max="360" step="5" value="0">
          </label>
        </div>
        <button id="isend" class="main" type="submit">Put the item on</button>
      </form>
      <p id="itemstatus" role="status"></p>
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
    schema: "The answer format for a model",
    base_recipe: "The piece's own recipe, without its items",
    outfit: "What the piece wears"
  };
  var WORN = { front: "in front", beside: "beside", behind: "behind", painted: "painted on", erase: "as an eraser" };
  var ORDER = Object.keys(LABELS);
  var ORIGINS = { model: "the model", baseline: "the built-in rules", file: "the recipe that was sent" };

  var busy = false;
  var chosenUrl = null;
  var previewUrl = null;
  var current = null;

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
  function tidyName(text, most, fallback) {
    var base = String(text || "").replace(/\.[^.]*$/, "").replace(/[^A-Za-z0-9_-]/g, "_");
    base = base.replace(/^[^A-Za-z0-9]+/, "").slice(0, most || 64);
    return base || fallback || "piece";
  }
  function setItemStatus(text, kind) {
    var node = el("itemstatus");
    node.textContent = text;
    node.className = kind || "";
  }
  function numberOf(id) {
    var text = String(el(id).value).trim();
    var value = Number(text);
    return text === "" || !isFinite(value) ? null : value;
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
    el("itembox").hidden = true;
    empty(el("warnings"));
    empty(el("files"));
    empty(el("items"));
    if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
  }
  function showItems(doc) {
    var items = Array.isArray(doc.items) ? doc.items : [];
    var list = el("items");
    empty(list);
    el("wearing").textContent = items.length ? "The piece wears:" : "The piece wears nothing yet.";
    items.forEach(function (item) {
      var id = String(item.id);
      var line = document.createElement("li");
      var words = document.createElement("span");
      words.textContent = id + " - worn " + (WORN[item.placement] || String(item.placement)) +
        (item.hidden ? " (put away: the piece is built without it)" : "");
      var button = document.createElement("button");
      button.type = "button";
      button.textContent = "Take off";
      button.addEventListener("click", function () { takeOff(id); });
      line.appendChild(words);
      line.appendChild(button);
      list.appendChild(line);
    });
    el("itembox").hidden = false;
  }
  async function showDone(doc) {
    current = doc;
    var times = Number(doc.revision) || 0;
    setStatus(times ? "Finished (changed " + (times === 1 ? "once" : times + " times") + ")." : "Finished.", "good");
    showItems(doc);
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
  function lock(on) {
    busy = on;
    el("send").disabled = on;
    el("isend").disabled = on;
    var buttons = el("items").getElementsByTagName("button");
    for (var i = 0; i < buttons.length; i++) { buttons[i].disabled = on; }
  }
  async function change(method, path, body, doing, done) {
    if (busy || !current) { return; }
    lock(true);
    setItemStatus(doing);
    try {
      var options = { method: method, headers: headers(body ? { "Content-Type": "application/json" } : {}) };
      if (body) { options.body = JSON.stringify(body); }
      var response = await ask(path, options);
      if (response.status !== 200) { throw new Error(await explain(response)); }
      var doc = await response.json();
      resetResult();
      await showDone(doc);
      setItemStatus(done, "good");
    } catch (problem) {
      setItemStatus((problem && problem.message ? problem.message : "Something went wrong.") +
        " The piece is as it was.", "bad");
    } finally {
      lock(false);
    }
  }
  async function putOn(event) {
    event.preventDefault();
    if (busy || !current) { return; }
    var file = el("ifile").files[0];
    if (!file) { setItemStatus("Pick a picture of the item first.", "bad"); return; }
    var body;
    try {
      body = { id: tidyName(el("iname").value || file.name, 40, "item"), drawing: await readBase64(file),
               placement: el("iplace").value };
    } catch (problem) {
      setItemStatus(problem.message, "bad");
      return;
    }
    var fields = { x: "ix", y: "iy", scale: "iscale", rotate_deg: "irot" };
    Object.keys(fields).forEach(function (key) {
      var value = numberOf(fields[key]);
      if (value !== null) { body[key] = value; }
    });
    await change("POST", "/api/pieces/" + encodeURIComponent(current.id) + "/items", body,
      "Rebuilding the piece with the item on ...", "The item is on.");
  }
  async function takeOff(id) {
    if (busy || !current) { return; }
    await change("DELETE", "/api/pieces/" + encodeURIComponent(current.id) + "/items/" + encodeURIComponent(id), null,
      "Rebuilding the piece without the item ...", "The item is off.");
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
    current = null;
    setItemStatus("");
    if (!file) { setStatus("Pick a picture of your sketch first.", "bad"); return; }
    lock(true);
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
      lock(false);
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
  el("ifile").addEventListener("change", function () {
    var file = el("ifile").files[0];
    if (file && !el("iname").value) { el("iname").placeholder = tidyName(file.name, 40, "item"); }
  });
  el("form").addEventListener("submit", make);
  el("itemform").addEventListener("submit", putOn);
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
