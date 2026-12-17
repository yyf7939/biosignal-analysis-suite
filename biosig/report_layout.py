"""Offline journal layout for the Markdown emitted by the report exporter."""
from __future__ import annotations

import math
import re
from html import escape
from pathlib import Path

_ASSETS = Path(__file__).with_name("report_assets")
_LABELS = {"complete": "已完成", "partial": "部分完成", "incomplete": "未完成",
           "completed": "已完成", "success": "已完成", "failed": "失败"}


def _inline(text: str) -> str:
    value = escape(text)
    value = re.sub(r"\x60([^\x60]+)\x60", r"<code>\1</code>", value)
    value = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", value)
    return re.sub(r"\[([^\]]+)\]\(([\w./-]+\.(?:json|svg))\)", r'<a href="\2">\1</a>', value)


def _table(lines: list[str], name: str) -> str:
    rows = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", cell) for cell in cells):
            continue
        rows.append(cells)
    if not rows:
        return ""
    heading, *data = rows
    head = "".join(f'<th scope="col">{_inline(c)}</th>' for c in heading)
    body = "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in row) + "</tr>" for row in data)
    label = escape(name or "数据表")
    wide = ' wide' if len(heading) > 4 else ''
    result = (f'<div class="table-wrap{wide}" tabindex="0" role="region" aria-label="{label}">'
              f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')
    if len(data) > 30:
        return f'<details class="records"><summary>{label} · {len(data)} 行</summary>{result}</details>'
    return (f"<h3>{label}</h3>" if name else "") + result


def _flow_mobile(flow_spec, src: str, alt: str) -> str:
    if not flow_spec:
        return ""
    try:
        header, lanes = flow_spec
    except (TypeError, ValueError):
        return ""
    if not isinstance(header, str) or not isinstance(lanes, (list, tuple)):
        return ""
    parts = [
        f'<a class="figure-link flow-mobile" href="{escape(src)}" target="_blank" rel="noopener">',
        f'<div class="flow-mobile-header">{escape(header)}</div>',
    ]
    for lane in lanes:
        if not isinstance(lane, (list, tuple)) or len(lane) != 2:
            continue
        branch, nodes = lane
        if not isinstance(nodes, (list, tuple)):
            continue
        parts.append('<div class="flow-mobile-lane">')
        if branch:
            parts.append(f'<div class="flow-mobile-branch">{escape(str(branch))}</div>')
        parts.append('<ol class="flow-mobile-grid" aria-label="实际执行流程">')
        nodes = [node for node in nodes if isinstance(node, (list, tuple)) and len(node) == 2]
        for index, node in enumerate(nodes):
            name, param = str(node[0]), str(node[1])
            last = " last" if index == len(nodes) - 1 else ""
            parts.append(
                f'<li class="flow-node{last}">'
                f'<span class="flow-node-number">{index + 1}</span>'
                f'<span class="flow-node-name">{escape(name)}</span>'
                f'<span class="flow-node-param">{escape(param)}</span></li>'
            )
        parts.append("</ol></div>")
    parts.append("</a>")
    return "".join(parts)


def _chapter(lines: list[str], chapter_name: str, flow_spec=None) -> str:
    lines = [line for line in lines if line.strip()]
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        label = ""
        if line.startswith("### 表 | ") and i < len(lines) and lines[i].startswith("|"):
            label, line = line[8:], lines[i]
            i += 1
        if line.startswith("|"):
            start = i - 1
            while i < len(lines) and lines[i].startswith("|"):
                i += 1
            out.append(_table(lines[start:i], "" if label == chapter_name and i-start <= 32 else label))
        elif line.startswith("### "):
            out.append(f"<h3>{_inline(line[4:])}</h3>")
        elif line.startswith("![") and "](" in line:
            alt, src = line[2:].rsplit("](", 1)
            src = src.removesuffix(")")
            kind = ""
            if alt.startswith("kind:"):
                kind = alt[5:].strip()
                alt = ""
            if i < len(lines) and lines[i].startswith("### 图 "):
                alt = lines[i][4:]
                i += 1
            if re.match(r"^(?:[a-z]+:|[/\\])", src, re.I):
                out.append(f"<p>{escape(line)}</p>")
            else:
                cls = ""
                if kind:
                    safe_kind = re.sub(r"[^a-z0-9_-]", "-", kind.lower())
                    cls = f' figure-{safe_kind}'
                class_attr = f' class="{cls.strip()}"' if cls else ""
                flow_mobile = _flow_mobile(flow_spec, src, alt) if kind == "flow" else ""
                desktop_class = "figure-link figure-desktop" if flow_mobile else "figure-link"
                out.append(
                    f'<figure{class_attr}>'
                    f'<a class="{desktop_class}" href="{escape(src)}" target="_blank" rel="noopener">'
                    f'<img src="{escape(src)}" alt="{escape(alt)}"></a>'
                    f'{flow_mobile}'
                    f'<figcaption>{escape(alt)}</figcaption></figure>'
                )
        elif line == "**运行警告**" or line.startswith("- "):
            warnings = line == "**运行警告**"
            start = i if warnings else i - 1
            while i < len(lines) and lines[i].startswith("- "):
                i += 1
            items = "".join(f"<li>{_inline(s[2:])}</li>" for s in lines[start:i])
            listing = f"<ul>{items}</ul>"
            if warnings:
                listing = (f'<details class="warnings"><summary>运行警告 · {i-start} 条</summary>'
                           f'{listing}</details>')
            out.append(listing)
        elif line.startswith("> "):
            out.append(f"<blockquote>{_inline(line[2:])}</blockquote>")
        else:
            out.append(f"<p>{_inline(line)}</p>")
    return "\n".join(out)


def _chart(paired: dict) -> str:
    group = paired.get("group")
    if not group or paired.get("group_status") != "ok" or paired.get("unit_status") != "ok":
        return ""
    series = [(band, row["background_mean"], row["arithmetic_mean"], row["difference_mean"])
              for band, row in group.items() if row.get("n_pairs")]
    if not series or not all(math.isfinite(x) for _, *points in series for x in points):
        return ""
    unit = escape(paired["unit"].replace("uV", "µV").replace("^2", "²"))
    limit = max(max(b, a) for _, b, a, _ in series) or 1
    bars = []
    for band, b, a, diff in series:
        pair = "".join(f'<i class="{kind}" style="width:{100 * val / limit:.5f}%"></i>'
                       for kind, val in (("base", b), ("task", a)))
        bars.append(f'<div class="band"><b>{escape(band.capitalize())}</b>'
                    f'<div class="tracks" aria-hidden="true">{pair}</div>'
                    f'<span>{b:.4g}</span><span>{a:.4g}</span><strong>{diff:+.4g}</strong></div>')
    return (f'<div class="chart"><h2>频带功率对比 <small>均值 · {unit}</small></h2>'
            '<div class="band key"><b>频带</b><div></div><span>背景</span><span>心算</span>'
            '<strong>心算 − 背景</strong></div>' + "".join(bars) +
            '<p>各频带共用同一刻度。差值按受试者配对计算，仅作描述统计。'
            '<a href="#chapter-3">查看统计表 ↓</a></p></div>')


def render_html(title: str, markdown: str, paired: dict | None = None, flow_spec=None) -> str:
    """Render an existing report without re-running or changing any analysis."""
    css = "\n".join((_ASSETS / name).read_text(encoding="utf-8")
                    for name in ("theme.css", "report.css"))
    art = (_ASSETS / "wave.svg").read_text(encoding="utf-8")
    header, *sections = re.split(r"(?m)^## ", markdown)
    goal = ""
    meta = []
    for line in header.splitlines():
        if line.startswith("- 目标："):
            goal = line[5:]
        elif line and not line.startswith("# "):
            meta.append(f"<li>{_inline(line.removeprefix('- '))}</li>")
    links, chapters = [], []
    for index, section in enumerate(sections, 1):
        heading, *lines = section.splitlines()
        number, _, name = heading.partition(". ")
        if not number.isdigit():
            number, name = str(index), heading
        anchor = f"chapter-{number}"
        short = name.partition("：")[0].partition(" / ")[0]
        links.append(f'<a href="#{anchor}">{escape(short)}</a>')
        chapters.append(f'<section class="chapter" id="{anchor}"><h2>'
                        f'<span class="num">{int(number):02}</span>{escape(name)}</h2>'
                        f'{_chapter(lines, name, flow_spec=flow_spec)}</section>')
    fields = dict(re.findall(r"(?m)^\| (模态|采样率\(Hz\)|通道数|目标交付|执行状态) \| ([^|\n]+?) \|$", markdown))
    metrics = [("信号模态", fields.get("模态")), ("通道数", fields.get("通道数")),
               ("采样率", fields.get("采样率(Hz)", "") + " Hz" if "采样率(Hz)" in fields else None)]
    if paired:
        metrics[1] = ("有效配对", f"{paired['valid_pairs']} / {paired['expected_subjects']}")
    delivery = fields.get("目标交付", "")
    metrics.append(("目标交付", _LABELS.get(delivery, delivery)))
    stats = "".join(f"<div class='metric'><span>{label}</span><strong>{escape(value)}</strong></div>"
                    for label, value in metrics if value)
    chart = _chart(paired) if paired else ""
    info = ("<details class='run-info'><summary>运行信息</summary><ul>" + "".join(meta)
            + "</ul></details>") if meta else ""
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>{css}</style></head>
<body><main class="paper" id="top">
<header class="masthead"><div class="intro">
<div class="kicker">BIOSIGNAL &nbsp; / &nbsp; RESEARCH REPORT</div>
<h1>{escape(title)}</h1><p class="goal">{_inline(goal)}</p></div>
<div class="artwork" aria-hidden="true">{art}</div></header>
<nav class="toc" aria-label="章节">{"".join(links)}</nav>
<section class="overview"><div class="metrics">{stats}</div>{chart}{info}</section>
{"".join(chapters)}
<footer>生理信号分析 · 仅供研究使用 <a href="#top">返回顶部 ↑</a></footer>
</main>
<script>
const closedOnScreen = [];
window.addEventListener("beforeprint", () => {{
  document.querySelectorAll("details:not([open])").forEach(el => {{
    closedOnScreen.push(el);
    el.open = true;
  }});
}});
window.addEventListener("afterprint", () => {{
  while (closedOnScreen.length) closedOnScreen.pop().open = false;
}});
</script></body></html>"""
