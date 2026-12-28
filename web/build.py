"""Assemble the static site: styles + body + config + tracker + page script -> dist/index.html, plus
the vendored ONNX Runtime (run `npm install` in web/ first). Models and clip assets go in the same
folder: dist/model32, dist/model16 (tools/export_onnx.py), dist/frames and dist/fields-*.bin.gz
(tools/make_web_assets.py).

Usage:
    python web/build.py [out dir]
"""
import json
import os
import shutil
import sys

H = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(H, "config.json"), encoding="utf-8") as fh:
    cfg = json.load(fh)
with open(os.path.join(H, "style.css"), encoding="utf-8") as fh:
    css = fh.read()
with open(os.path.join(H, "body.html"), encoding="utf-8") as fh:
    body = fh.read()
with open(os.path.join(H, "tracker.mjs"), encoding="utf-8") as fh:
    tr = fh.read()
tr = tr[tr.index("// TRACKER_BEGIN"):tr.index("// TRACKER_END")]
with open(os.path.join(H, "page.js"), encoding="utf-8") as fh:
    js = fh.read()

head = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>svgvideo</title>
<meta name="description" content="Video to SVG in the browser: vector shapes tracked frame to frame with WebGPU.">
"""
# Inline <style> and <script> produce a single static HTML file.
page = (
    head
    + "<style>" + css + "</style>\n</head>\n<body>\n"
    + body
    + '\n<script type="application/json" id="cfg">'
    + json.dumps(cfg).replace("<", "\\u003c")
    + '</script>\n<script>\n'
    + tr
    + '\n</script>\n<script type="module">\n'
    + js
    + "\n</script>\n</body>\n</html>\n"
)

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "dist")
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as fh:
    fh.write(page)

vend = os.path.join(H, "vendor", "ort")
if os.path.isdir(vend):
    shutil.copytree(vend, os.path.join(out, "vendor", "ort"), dirs_exist_ok=True)
else:
    print("note: web/vendor/ort missing; run npm install in web/")
print(len(page))
