"""The 3D viewer page: one web page with the model inside it.

The page draws with the browser's own WebGL and asks the network for
nothing - there is no network address of any kind in it, and a
content-security rule in the page tells the browser to refuse any load from
outside the page anyway.

WHAT IS EMBEDDED (as base64 text in data blocks that the browser does not run)
    positions   float32 x, y, z per point, already moved and scaled so the
                model sits in a ball of radius 1 around the origin
    normals     float32 x, y, z per point
    indices     three point numbers per triangle (16-bit when the model has
                fewer than 65 535 points, otherwise 32-bit)
  and for the surface colour either
    colours     one byte each for red, green, blue per point (sRGB)
  or, for a model with a texture,
    uvs         float32 u, v per point: its spot in the texture picture
                (u to the right, v down from the top-left corner)
    texture     the texture picture as a PNG file

    The browser unpacks the PNG itself (it is handed over as a "data:"
    address, which is the picture's own bytes written out - not a place on
    any network), and the drawing program looks the colour of every pixel up
    in it.  The content-security rule allows pictures from such data only.

THE TITLE
    The title is the only text on the page that comes from outside.  It is
    written as escaped text into the page, and the script never reads or
    builds markup from it, so HTML in a title is shown, never run.
"""

from __future__ import annotations

import base64
import html
import json
import re

import numpy as np

from ._geometry import unit_ball

__all__ = ["viewer_chunks"]

_DEFAULT_HEADING = "3D piece"
_SCHEME = re.compile(r"(?i)(https?):(?=//)")

_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>"""

_STYLE = """</title>
<style>
html, body { height: 100%; margin: 0; }
body { display: flex; flex-direction: column; background: #f4f3f0; color: #2b2b2b;
  font-family: "Segoe UI", system-ui, -apple-system, Arial, sans-serif; }
header { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 18px;
  padding: 10px 16px 8px; border-bottom: 1px solid #dcdad4; background: #fbfaf8; }
h1 { margin: 0; font-size: 20px; font-weight: 600; overflow-wrap: anywhere; }
#hint, #facts { font-size: 14px; color: #5a5a5a; }
#reset { margin-left: auto; font: inherit; font-size: 14px; padding: 4px 12px;
  border: 1px solid #b9b6ae; border-radius: 4px; background: #ffffff; color: inherit; cursor: pointer; }
#stage { position: relative; flex: 1 1 auto; min-height: 160px; }
#view { position: absolute; left: 0; top: 0; width: 100%; height: 100%; display: block;
  touch-action: none; cursor: grab; }
#message, #noscript { position: absolute; left: 16px; right: 16px; top: 30%; margin: 0 auto;
  max-width: 34em; padding: 14px 18px; text-align: center; font-size: 16px;
  background: #ffffff; border: 1px solid #c9c6be; border-radius: 6px; }
#message[hidden] { display: none; }
</style>
</head>
<body>
<header>
<h1>"""

_BODY = """</h1>
<span id="hint">Drag to rotate, scroll to zoom.</span>
<span id="facts">"""

_STAGE = """</span>
<button id="reset" type="button">Reset view</button>
</header>
<div id="stage">
<canvas id="view"></canvas>
<div id="message" hidden></div>
<noscript><div id="noscript">This page needs JavaScript to show the 3D model. The picture preview.png in the same folder shows it without.</div></noscript>
</div>
"""

_SCRIPT = r"""<script>
(function () {
  "use strict";

  var START_YAW = -35 * Math.PI / 180;    // model turned so its right side shows
  var START_PITCH = 20 * Math.PI / 180;   // and tipped so the top shows
  var START_DISTANCE = 3.9;               // the model fills a ball of radius 1
  var MIN_DISTANCE = 1.25;
  var MAX_DISTANCE = 30;
  var FOCAL = 1 / Math.tan(16 * Math.PI / 180);
  var MAX_PITCH = 0.499 * Math.PI;
  var TURN_PER_PIXEL = 0.01;

  var canvas = document.getElementById("view");
  var messageBox = document.getElementById("message");

  function showMessage(text) {
    messageBox.textContent = text;
    messageBox.hidden = false;
  }

  // base64 text of a data block -> the bytes it stands for
  function bytesOf(id) {
    var text = document.getElementById(id).textContent;
    var binary = window.atob(text);
    var bytes = new Uint8Array(binary.length);
    for (var i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
  }

  // one value per triangle corner instead of one per vertex (no index list)
  function unshare(source, perVertex, indices, ArrayType) {
    var out = new ArrayType(indices.length * perVertex);
    for (var i = 0; i < indices.length; i++) {
      var from = indices[i] * perVertex;
      var to = i * perVertex;
      for (var k = 0; k < perVertex; k++) {
        out[to + k] = source[from + k];
      }
    }
    return out;
  }

  function start() {
    var info = JSON.parse(document.getElementById("model-info").textContent);
    var textured = info.textured === true;
    var positions = new Float32Array(bytesOf("model-positions").buffer);
    var normals = new Float32Array(bytesOf("model-normals").buffer);
    // the surface colour: a spot in the texture picture per point (u, v),
    // or a colour per point (red, green, blue)
    var paint = textured ? new Float32Array(bytesOf("model-uvs").buffer) : bytesOf("model-colors");
    var paintSize = textured ? 2 : 3;
    var indexBytes = bytesOf("model-indices");
    var indices = info.indexBytes === 2 ? new Uint16Array(indexBytes.buffer) : new Uint32Array(indexBytes.buffer);

    var gl = null;
    var isWebGL2 = false;
    var contextNames = ["webgl2", "webgl", "experimental-webgl"];
    for (var c = 0; c < contextNames.length && !gl; c++) {
      try {
        gl = canvas.getContext(contextNames[c], { antialias: true, alpha: false, depth: true });
      } catch (ignored) {
        gl = null;
      }
      if (gl) {
        isWebGL2 = contextNames[c] === "webgl2";
      }
    }
    if (!gl) {
      showMessage("This browser could not start 3D graphics (WebGL), so the model cannot be shown here. " +
        "Try a current version of Edge, Chrome or Firefox. The picture preview.png in the same folder shows the model as well.");
      return;
    }

    var vertexShader = [
      "attribute vec3 aPosition;",
      "attribute vec3 aNormal;",
      textured ? "attribute vec2 aPaint;" : "attribute vec3 aPaint;",
      "uniform mat3 uRotation;",
      "uniform float uDistance;",
      "uniform vec2 uScale;",
      "uniform vec2 uDepth;",
      "varying vec3 vNormal;",
      textured ? "varying vec2 vPaint;" : "varying vec3 vPaint;",
      "void main() {",
      "  vec3 p = uRotation * aPosition;",
      "  p.z -= uDistance;",
      "  vNormal = uRotation * aNormal;",
      "  vPaint = aPaint;",
      "  gl_Position = vec4(p.x * uScale.x, p.y * uScale.y, uDepth.x * p.z + uDepth.y, -p.z);",
      "}"
    ].join("\n");

    var fragmentShader = [
      "#ifdef GL_FRAGMENT_PRECISION_HIGH",
      "precision highp float;",
      "#else",
      "precision mediump float;",
      "#endif",
      "uniform vec3 uLight;",
      textured ? "uniform sampler2D uTexture;" : "",
      "varying vec3 vNormal;",
      textured ? "varying vec2 vPaint;" : "varying vec3 vPaint;",
      "void main() {",
      "  vec3 n = normalize(vNormal);",
      "  if (!gl_FrontFacing) { n = -n; }",
      "  float h = 0.5 + 0.5 * dot(n, uLight);",
      "  float shade = 0.50 + 0.56 * h * h;",
      textured ? "  vec3 base = texture2D(uTexture, vPaint).rgb;" : "  vec3 base = vPaint;",
      "  gl_FragColor = vec4(min(base * shade, vec3(1.0)), 1.0);",
      "}"
    ].join("\n");

    function compile(type, source) {
      var shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        throw new Error("shader: " + gl.getShaderInfoLog(shader));
      }
      return shader;
    }

    var program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, vertexShader));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragmentShader));
    gl.bindAttribLocation(program, 0, "aPosition");
    gl.bindAttribLocation(program, 1, "aNormal");
    gl.bindAttribLocation(program, 2, "aPaint");
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error("program: " + gl.getProgramInfoLog(program));
    }
    gl.useProgram(program);

    // 32-bit index lists need WebGL 2 or an extension; without either, draw
    // the triangles from unshared corners instead.
    var useIndices = true;
    if (info.indexBytes === 4 && !isWebGL2 && !gl.getExtension("OES_element_index_uint")) {
      positions = unshare(positions, 3, indices, Float32Array);
      normals = unshare(normals, 3, indices, Float32Array);
      paint = unshare(paint, paintSize, indices, textured ? Float32Array : Uint8Array);
      useIndices = false;
    }
    var cornerCount = indices.length;

    function attribute(location, data, size, type, normalized) {
      var buffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, size, type, normalized, 0, 0);
    }
    attribute(0, positions, 3, gl.FLOAT, false);
    attribute(1, normals, 3, gl.FLOAT, false);
    if (textured) {
      attribute(2, paint, 2, gl.FLOAT, false);
    } else {
      attribute(2, paint, 3, gl.UNSIGNED_BYTE, true);
    }
    if (useIndices) {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    }
    var indexType = info.indexBytes === 2 ? gl.UNSIGNED_SHORT : gl.UNSIGNED_INT;

    var uRotation = gl.getUniformLocation(program, "uRotation");
    var uDistance = gl.getUniformLocation(program, "uDistance");
    var uScale = gl.getUniformLocation(program, "uScale");
    var uDepth = gl.getUniformLocation(program, "uDepth");
    var uLight = gl.getUniformLocation(program, "uLight");

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.CULL_FACE);
    gl.clearColor(244 / 255, 243 / 255, 240 / 255, 1);
    // light from the upper left front, in the camera's frame (unit length)
    gl.uniform3f(uLight, -0.3505, 0.4506, 0.8211);

    var yaw = START_YAW;
    var pitch = START_PITCH;
    var distance = START_DISTANCE;
    var rotation = new Float32Array(9);
    var queued = false;

    function draw() {
      queued = false;
      var ratio = Math.min(window.devicePixelRatio || 1, 2);
      var width = Math.max(1, Math.round(canvas.clientWidth * ratio));
      var height = Math.max(1, Math.round(canvas.clientHeight * ratio));
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      // rotation = (tip by pitch about X) * (turn by yaw about Y),
      // handed to WebGL column by column
      var ca = Math.cos(yaw), sa = Math.sin(yaw);
      var cb = Math.cos(pitch), sb = Math.sin(pitch);
      rotation[0] = ca;  rotation[1] = sb * sa;   rotation[2] = -cb * sa;
      rotation[3] = 0;   rotation[4] = cb;        rotation[5] = sb;
      rotation[6] = sa;  rotation[7] = -sb * ca;  rotation[8] = cb * ca;
      gl.uniformMatrix3fv(uRotation, false, rotation);
      gl.uniform1f(uDistance, distance);

      // perspective: the ball of radius 1 always fits the shorter side
      var aspect = width / height;
      if (aspect >= 1) {
        gl.uniform2f(uScale, FOCAL / aspect, FOCAL);
      } else {
        gl.uniform2f(uScale, FOCAL, FOCAL * aspect);
      }
      var near = Math.max(0.05, distance - 1.5);
      var far = distance + 1.5;
      gl.uniform2f(uDepth, (far + near) / (near - far), 2 * far * near / (near - far));

      if (useIndices) {
        gl.drawElements(gl.TRIANGLES, cornerCount, indexType, 0);
      } else {
        gl.drawArrays(gl.TRIANGLES, 0, cornerCount);
      }
    }

    function requestDraw() {
      if (!queued) {
        queued = true;
        window.requestAnimationFrame(draw);
      }
    }

    function turnBy(dx, dy) {
      yaw += dx * TURN_PER_PIXEL;
      pitch += dy * TURN_PER_PIXEL;
      pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, pitch));
      requestDraw();
    }

    function zoomBy(factor) {
      distance = Math.max(MIN_DISTANCE, Math.min(MAX_DISTANCE, distance * factor));
      requestDraw();
    }

    if (window.PointerEvent) {
      // mouse, pen and touch in one: one pointer turns, two pointers pinch
      var pointers = {};
      canvas.addEventListener("pointerdown", function (event) {
        pointers[event.pointerId] = { x: event.clientX, y: event.clientY };
        if (canvas.setPointerCapture) {
          try { canvas.setPointerCapture(event.pointerId); } catch (ignored) { /* not fatal */ }
        }
        event.preventDefault();
      });
      canvas.addEventListener("pointermove", function (event) {
        var mine = pointers[event.pointerId];
        if (!mine) {
          return;
        }
        var ids = Object.keys(pointers);
        if (ids.length === 1) {
          turnBy(event.clientX - mine.x, event.clientY - mine.y);
        } else if (ids.length === 2) {
          var other = pointers[ids[0] === String(event.pointerId) ? ids[1] : ids[0]];
          var before = Math.sqrt(Math.pow(mine.x - other.x, 2) + Math.pow(mine.y - other.y, 2));
          var after = Math.sqrt(Math.pow(event.clientX - other.x, 2) + Math.pow(event.clientY - other.y, 2));
          if (before > 0 && after > 0) {
            zoomBy(before / after);
          }
        }
        mine.x = event.clientX;
        mine.y = event.clientY;
      });
      var release = function (event) {
        delete pointers[event.pointerId];
      };
      canvas.addEventListener("pointerup", release);
      canvas.addEventListener("pointercancel", release);
    } else {
      // older browsers: plain mouse events
      var dragging = false;
      var lastX = 0;
      var lastY = 0;
      canvas.addEventListener("mousedown", function (event) {
        dragging = true;
        lastX = event.clientX;
        lastY = event.clientY;
        event.preventDefault();
      });
      window.addEventListener("mousemove", function (event) {
        if (!dragging) {
          return;
        }
        turnBy(event.clientX - lastX, event.clientY - lastY);
        lastX = event.clientX;
        lastY = event.clientY;
      });
      window.addEventListener("mouseup", function () {
        dragging = false;
      });
    }

    canvas.addEventListener("wheel", function (event) {
      event.preventDefault();
      var unit = event.deltaMode === 1 ? 32 : (event.deltaMode === 2 ? 600 : 1);
      var amount = Math.max(-600, Math.min(600, event.deltaY * unit));
      zoomBy(Math.exp(amount * 0.0012));
    }, { passive: false });

    document.getElementById("reset").addEventListener("click", function () {
      yaw = START_YAW;
      pitch = START_PITCH;
      distance = START_DISTANCE;
      requestDraw();
    });

    if (textured) {
      var texture = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      // one grey pixel stands in until the browser has unpacked the picture
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE,
        new Uint8Array([200, 200, 200, 255]));
      // blend neighbouring texture pixels, never wrap round the picture's edge
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.uniform1i(gl.getUniformLocation(program, "uTexture"), 0);

      var picture = new Image();
      picture.onload = function () {
        var source = picture;
        var limit = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 2048;
        if (picture.width > limit || picture.height > limit) {
          // larger than this graphics card accepts: hand over a smaller copy
          var shrink = Math.min(limit / picture.width, limit / picture.height);
          var small = document.createElement("canvas");
          small.width = Math.max(1, Math.floor(picture.width * shrink));
          small.height = Math.max(1, Math.floor(picture.height * shrink));
          small.getContext("2d").drawImage(picture, 0, 0, small.width, small.height);
          source = small;
        }
        gl.bindTexture(gl.TEXTURE_2D, texture);
        // row 0 of the picture is v = 0, and the colours are taken as they are
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
        requestDraw();
      };
      picture.onerror = function () {
        showMessage("This browser could not unpack the model's colour picture, so the model is shown in plain grey. " +
          "The picture preview.png in the same folder shows it in colour.");
      };
      // the picture's own bytes, written out as text - nothing is fetched
      picture.src = "data:image/png;base64," + document.getElementById("model-texture").textContent;
    }

    window.addEventListener("resize", requestDraw);
    requestDraw();
  }

  try {
    start();
  } catch (problem) {
    showMessage("The 3D model could not be shown in this browser. " +
      "The picture preview.png in the same folder shows the model as well.");
  }
}());
</script>
</body>
</html>
"""


def _display_text(title: str) -> str:
    """The title as safe page text.

    Every character that could start markup is escaped, so the text is shown
    exactly as typed.  A web address inside a title is still shown as typed,
    but its colon is written as a character code so that the page file never
    contains a network address, not even as plain text.
    """
    text = title if title.strip() else _DEFAULT_HEADING
    return _SCHEME.sub(r"\1&#58;", html.escape(text, quote=True))


def _length(value: float) -> str:
    if value != 0.0 and (abs(value) < 0.05 or abs(value) >= 1e5):
        return "%.3g" % value
    return "%.1f" % value


def _block(name: str, data: bytes) -> list[bytes]:
    return [
        b'<script id="' + name.encode("ascii") + b'" type="text/plain">',
        base64.b64encode(data),
        b"</script>\n",
    ]


def viewer_chunks(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    title: str,
    point_count: int,
    colors: np.ndarray | None = None,
    texcoords: np.ndarray | None = None,
    texture_png: bytes | None = None,
) -> list[bytes]:
    """Return the pieces of ``viewer.html`` (UTF-8), in writing order.

    vertices float32 (P, 3), faces (M, 3) holding point numbers below P,
    normals float32 (P, 3).  The surface colour comes from exactly one of:

        colors                    uint8 (P, 3), one colour per point
        texcoords + texture_png   float32 (P, 2) texture spots (u right, v
                                  down from the top-left corner) and the
                                  bytes of the PNG picture

    For a mesh with texture seams the caller passes the points already
    repeated at the seams (see ``_geometry.split_at_seams``);
    ``point_count`` is the number of points of the mesh itself, shown to the
    reader.  ``title`` is untrusted plain text: it is escaped here and shown
    as the heading; an empty or blank title shows "3D piece".  The result
    depends only on the arguments.
    """
    textured = texture_png is not None
    count = int(vertices.shape[0])
    m = int(faces.shape[0])
    points, _centre, _radius = unit_ball(vertices, faces)

    # In WebGL 2 the largest 16-bit number is a "restart" marker, not a point
    # number, so 16-bit indices are used only below 65 535 points.
    index_bytes = 2 if count <= 65535 else 4
    indices = np.ascontiguousarray(faces, dtype="<u2" if index_bytes == 2 else "<u4")

    lo = vertices.astype(np.float64).min(axis=0)
    hi = vertices.astype(np.float64).max(axis=0)
    size = hi - lo
    facts = (
        f"{int(point_count):,} points, {m:,} triangles, about "
        f"{_length(float(size[0]))} &times; {_length(float(size[1]))} &times; {_length(float(size[2]))} mm "
        "(wide &times; tall &times; deep)"
    )
    details: dict = {"vertices": count, "triangles": m, "indexBytes": index_bytes}
    if textured:
        details["textured"] = True
    info = json.dumps(details, separators=(",", ":"))

    heading = _display_text(title).encode("utf-8", "replace")
    chunks: list[bytes] = [
        _HEAD.encode("ascii"),
        heading,
        _STYLE.encode("ascii"),
        heading,
        _BODY.encode("ascii"),
        facts.encode("ascii"),
        _STAGE.encode("ascii"),
        b'<script id="model-info" type="application/json">' + info.encode("ascii") + b"</script>\n",
    ]
    chunks += _block("model-positions", np.ascontiguousarray(points, dtype="<f4").tobytes())
    chunks += _block("model-normals", np.ascontiguousarray(normals, dtype="<f4").tobytes())
    if textured:
        chunks += _block("model-uvs", np.ascontiguousarray(texcoords, dtype="<f4").tobytes())
    else:
        chunks += _block("model-colors", np.ascontiguousarray(colors, dtype="u1").tobytes())
    chunks += _block("model-indices", indices.tobytes())
    if textured:
        chunks += _block("model-texture", texture_png)
    chunks.append(_SCRIPT.encode("ascii"))
    return chunks
