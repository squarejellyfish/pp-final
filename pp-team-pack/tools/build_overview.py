"""Render the work-plan canvas to a standalone HTML page (no Obsidian needed).

Run: python -I outputs/pp-team-pack/tools/build_overview.py
Reads wiki/analyses/PP Final Project Work Plan.canvas, writes outputs/pp-team-pack/plan_overview.html.
"""
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "wiki" / "analyses" / "PP Final Project Work Plan.canvas"
OUT = ROOT / "outputs" / "pp-team-pack" / "plan_overview.html"

COLORS = {"1": ("#fde2e2", "#b42318"), "2": ("#ffedd5", "#c2410c"), "3": ("#fef9c3", "#a16207"),
          "4": ("#dcfce7", "#15803d"), "5": ("#cffafe", "#0e7490"), "6": ("#ede9fe", "#6d28d9")}
DEFAULT = ("#f3f4f6", "#6b7280")


def inline(s):
    s = html.escape(s)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)


def render_md(md):
    out, in_list = [], False
    for line in md.split("\n"):
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append("<li>" + inline(line[2:]) + "</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if line.startswith("## "):
            out.append("<h3>" + inline(line[3:]) + "</h3>")
        elif line.startswith("# "):
            out.append("<h2>" + inline(line[2:]) + "</h2>")
        elif line.strip():
            out.append("<p>" + inline(line) + "</p>")
    if in_list:
        out.append("</ul>")
    return "".join(out)


def anchor(n, side):
    x, y, w, h = n["x"], n["y"], n["width"], n["height"]
    return {"left": (x, y + h / 2), "right": (x + w, y + h / 2),
            "top": (x + w / 2, y), "bottom": (x + w / 2, y + h)}[side]


def main():
    d = json.loads(SRC.read_text(encoding="utf-8"))
    nodes = [n for n in d["nodes"] if n["type"] in ("text", "group")]
    by_id = {n["id"]: n for n in nodes}
    x0 = min(n["x"] for n in nodes)
    y0 = min(n["y"] for n in nodes)
    width = max(n["x"] + n["width"] for n in nodes) - x0
    height = max(n["y"] + n["height"] for n in nodes) - y0
    parts = []
    for n in nodes:  # groups come first in the file, so they sit behind
        bg, border = COLORS.get(n.get("color"), DEFAULT)
        style = "left:%dpx;top:%dpx;width:%dpx;height:%dpx;border-color:%s;" % (
            n["x"] - x0, n["y"] - y0, n["width"], n["height"], border)
        if n["type"] == "group":
            parts.append('<div class="group" style="%s"><span style="color:%s">%s</span></div>' % (
                style, border, html.escape(n.get("label", ""))))
        else:
            parts.append('<div class="node" style="%sbackground:%s">%s</div>' % (style, bg, render_md(n["text"])))
    lines = []
    for e in d["edges"]:
        a, b = by_id.get(e["fromNode"]), by_id.get(e["toNode"])
        if not a or not b:
            continue
        (ax, ay), (bx, by) = anchor(a, e["fromSide"]), anchor(b, e["toSide"])
        ax, ay, bx, by = ax - x0, ay - y0, bx - x0, by - y0
        lines.append('<line x1="%d" y1="%d" x2="%d" y2="%d" marker-end="url(#arr)"/>' % (ax, ay, bx, by))
        if e.get("label"):
            lines.append('<text x="%d" y="%d">%s</text>' % ((ax + bx) / 2, (ay + by) / 2 - 8, html.escape(e["label"])))
    page = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Copy or Keep? - PP Final Project Work Plan</title>
<style>
body{margin:0;background:#fff;color:#111;font:16px/1.4 system-ui,sans-serif}
header{padding:12px 16px;border-bottom:1px solid #ddd}
header h1{margin:0;font-size:1.1rem}
header p{margin:4px 0 0;color:#444;font-size:.9rem}
#wrap{overflow:auto}
#stage{position:relative;transform-origin:0 0;width:%(w)dpx;height:%(h)dpx;margin:16px}
.group{position:absolute;border:3px dashed;border-radius:14px;box-sizing:border-box}
.group span{position:absolute;top:-16px;left:18px;background:#fff;padding:0 8px;font-weight:700;font-size:20px}
.node{position:absolute;box-sizing:border-box;border:1px solid #bbb;border-radius:10px;padding:12px 14px;overflow:hidden;font-size:15px;color:#111}
.node h2{font-size:19px;margin:0 0 8px}.node h3{font-size:17px;margin:0 0 6px}
.node p{margin:0 0 8px}.node ul{margin:0 0 8px;padding-left:20px}
svg{position:absolute;left:0;top:0;pointer-events:none}
svg line{stroke:#444;stroke-width:3}svg text{fill:#222;font-size:15px;font-weight:600;paint-order:stroke;stroke:#fff;stroke-width:4px}
</style></head><body>
<header><h1>Copy or Keep? - PP Final Project Work Plan</h1><p>Updated November 17, 2026. User-selected scope; no experiment results yet. Details, pilot conditions and five technical roles are in the Markdown files of this pack.</p></header>
<div id="wrap"><div id="stage">%(parts)s
<svg width="%(w)d" height="%(h)d"><defs><marker id="arr" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="#444"/></marker></defs>%(lines)s</svg>
</div></div>
<script>
(function(){var s=document.getElementById('stage'),w=%(w)d,h=%(h)d;
function fit(){var k=Math.min(1,(window.innerWidth-40)/w);s.style.transform='scale('+k+')';
document.getElementById('wrap').style.height=(h*k+40)+'px';}
fit();window.addEventListener('resize',fit);})();
</script></body></html>
""" % {"w": width, "h": height, "parts": "".join(parts), "lines": "".join(lines)}
    OUT.write_text(page, encoding="utf-8")
    print("wrote", OUT, len(page), "bytes")


main()
