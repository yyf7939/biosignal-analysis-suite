"""Compact, publication-oriented horizontal flow timelines.

The report previously used several unrelated box diagrams for the same job.
This module draws one restrained visual language instead: numbered milestones
on a slim horizontal track, with the final result of every branch marked in
orange.  It intentionally uses no boxes, fills, shadows, or categorical colours.

Public entry point
------------------
``draw_flow(header, lanes)``

``header`` is one line of run metadata.  Each lane is ``(branch_name, nodes)``
and each node is ``(method_name, parameter_note)``.  A single analysis path is a
single unnamed lane.  Multiple lanes are reserved for genuinely parallel
branches; each lane is numbered from 1 independently.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
import re
import unicodedata

from matplotlib.font_manager import FontProperties
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch
from matplotlib.path import Path

__all__ = ["draw_flow"]


# The palette follows the report figures: deep teal for ordinary milestones,
# ochre for the single result marker of each branch, blue ink for method names.
_TEAL = "#0F6B73"
_ORANGE = "#B86418"
_INK = "#16233B"
_NAME_BLUE = "#174C78"
_DETAIL_GREY = "#697784"
_BRANCH_GREY = "#356F75"
_CONNECTOR = "#93AFB3"
_CONTINUATION = "#89A4A7"
_RULE = "#DDE5E6"
_WHITE = "#FFFFFF"

_FONT_FAMILIES = ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"]
_FONT = FontProperties(family=_FONT_FAMILIES)

# One physical canvas width keeps the report scale identical across 2-, 6-, and
# 8-node workflows; short rows are centred rather than stretched edge to edge.
_CANVAS_WIDTH = 9.60
_MAX_PER_ROW = 8
_MAX_SHORT_PITCH = 2.35
_TRACK_LEFT = 0.78
_RIGHT_PAD = 0.23

_HEADER_SIZE = 10.0
_NAME_SIZE = 10.6
_DETAIL_SIZE = 9.0
_NUMBER_SIZE = 8.8
_BRANCH_SIZE = 9.0

# All measurements below are inches.  The axes use one data unit per inch and
# an equal aspect, so circles remain genuinely circular after tight cropping.
_CIRCLE_R = 0.17
_ABOVE = 0.34
_TEXT_GAP = 0.10
_BOTTOM_PAD = 0.06
_WRAP_GAP = 0.50
_LANE_GAP = 0.48
_NAME_STEP = _NAME_SIZE * 1.24 / 72
_DETAIL_STEP = _DETAIL_SIZE * 1.26 / 72
_DETAIL_GAP = 0.040
# Reserve one name and two parameter lines. Wrapped names grow as needed.
_STANDARD_TEXT_HEIGHT = _NAME_STEP + _DETAIL_GAP + 2 * _DETAIL_STEP
_HEADER_TOP = 0.16
_HEADER_ZONE = 0.52
_BOTTOM_MARGIN = 0.04
_FORK_X = 0.28
_BRANCH_X = 0.38

_TOKEN_RE = re.compile(r"\s+|[A-Za-z0-9]+(?:[._+\-–—/%][A-Za-z0-9]+)*|[^\s]")
_NO_LINE_START = set("，。、；：？！,.;:?!)]}»」』】〉》…·%")


@dataclass(frozen=True)
class _Node:
    method: str
    detail: str


@dataclass(frozen=True)
class _Lane:
    label: str
    nodes: tuple[_Node, ...]


@dataclass
class _Row:
    nodes: list[_Node]
    names: list[list[str]]
    details: list[list[str]]
    block_height: float
    top: float = 0.0
    baseline: float = 0.0

    @property
    def bottom(self) -> float:
        return self.top - self.block_height

@dataclass
class _LaneLayout:
    spec: _Lane
    rows: list[_Row]
    display_label: str
    first_baseline: float = 0.0


class _FlowFigure(Figure):
    """Figure whose full-bleed layout must not be moved by ``tight_layout``.

    ``figstyle.save_figure`` calls ``tight_layout`` before its tight bounding-box
    export.  The flow canvas is already measured in final inches, so allowing a
    second layout pass would shrink the artwork and, for wide, short figures,
    introduce substantial dead margins.  The bounding-box crop still applies.
    """

    def tight_layout(self, *args, **kwargs):  # noqa: D401 - intentional no-op
        return None


def draw_flow(header: str, lanes: list[tuple[str, list[tuple[str, str]]]]) -> Figure:
    """Draw a compact numbered flow and return the matplotlib Figure.

    Parameters
    ----------
    header:
        One line of run metadata (modality, channel count, sampling rate, ...).
        Embedded newlines are normalised to spaces.
    lanes:
        One entry per analysis path.  A path is ``(branch_name, nodes)``; use
        ``""`` for the branch name of a single path.  A node is
        ``(method_name, parameter_note)`` and may use ``""`` for no note.

    The caller owns the returned figure and remains responsible for saving it,
    normally through :func:`biosig.figstyle.save_figure`.
    """
    import matplotlib.pyplot as plt

    title, lane_specs = _normalise(header, lanes)
    widths = [_split_nodes(lane.nodes) for lane in lane_specs]
    max_columns = max(len(row) for rows in widths for row in rows)
    width = _CANVAS_WIDTH
    title = _ellipsise(title, width - 0.28, _HEADER_SIZE)
    xs, text_width = _column_geometry(width, max_columns)

    lane_layouts: list[_LaneLayout] = []
    for lane_index, (spec, raw_rows) in enumerate(zip(lane_specs, widths)):
        display_label = spec.label or (f"分支 {lane_index + 1}" if len(lane_specs) > 1 else "")
        rows = [_prepare_row(nodes, text_width) for nodes in raw_rows]
        lane_layouts.append(_LaneLayout(spec=spec, rows=rows, display_label=display_label))

    wrap_count = sum(max(0, len(lane.rows) - 1) for lane in lane_layouts)
    content_height = (
        sum(row.block_height for lane in lane_layouts for row in lane.rows)
        + wrap_count * _WRAP_GAP
        + max(0, len(lane_layouts) - 1) * _LANE_GAP
    )
    height = _HEADER_ZONE if title else 0.18
    height += content_height + _BOTTOM_MARGIN

    fig = plt.figure(figsize=(width, height), facecolor=_WHITE, FigureClass=_FlowFigure)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, width)
    ax.set_ylim(0.0, height)
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.set_axis_off()
    ax.set_in_layout(False)
    ax.set_facecolor("none")

    if title:
        _add_text(
            ax,
            0.13,
            height - _HEADER_TOP,
            title,
            size=_HEADER_SIZE,
            color=_INK,
            weight="bold",
            ha="left",
            va="top",
            gid="flow:header",
        )
        rule = ax.plot(
            [0.10, width - 0.10],
            [height - 0.35, height - 0.35],
            color=_RULE,
            linewidth=0.65,
            solid_capstyle="round",
            zorder=0,
        )[0]
        rule.set_gid("flow:rule")

    cursor = height - (_HEADER_ZONE if title else 0.18)
    for lane_index, lane in enumerate(lane_layouts):
        for row_index, row in enumerate(lane.rows):
            row.top = cursor
            row.baseline = cursor - _ABOVE
            cursor = row.bottom
            if row_index < len(lane.rows) - 1:
                cursor -= _WRAP_GAP
        lane.first_baseline = lane.rows[0].baseline
        if lane_index < len(lane_layouts) - 1:
            cursor -= _LANE_GAP

    _draw_fork(ax, lane_layouts, xs)

    for lane_index, lane in enumerate(lane_layouts):
        for row_index, row in enumerate(lane.rows):
            _draw_row(
                ax,
                lane,
                lane_index,
                row_index,
                row,
                xs,
                len(lane.spec.nodes),
            )
            if row_index < len(lane.rows) - 1:
                _draw_wrap_connector(
                    ax,
                    lane_index,
                    row_index,
                    row,
                    lane.rows[row_index + 1],
                    xs,
                    text_width,
                )

    return fig


def _draw_dag_flow_horizontal(graph: dict) -> Figure:
    """Draw a shared-trunk DAG with real forks after shared parent nodes.

    This is reserved for graphs that actually branch.  Linear workflows keep
    using :func:`draw_flow`; the shared trunk is drawn exactly once and every
    branch leaves its actual parent node.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch

    if not isinstance(graph, dict):
        raise TypeError("graph must be a dictionary from build_flow_graph")
    nodes = graph.get("nodes") or {}
    edges = graph.get("edges") or []
    terminals = graph.get("terminals") or []
    root = graph.get("root")
    if root not in nodes or not terminals:
        raise ValueError("DAG graph needs a root and terminal nodes")

    title = _ellipsise(" ".join(str(graph.get("header", "")).split()), _CANVAS_WIDTH - 0.28, _HEADER_SIZE)
    width = _CANVAS_WIDTH
    lane_gap = 1.65
    top_margin = 0.45
    bottom_margin = 1.00
    header_zone = _HEADER_ZONE
    terminal_indices = set(range(len(terminals)))
    shared_nodes = [
        node_id
        for node_id, indices in (graph.get("descendants") or {}).items()
        if len(indices) > 1 and indices != terminal_indices
    ]
    junction_count = 1 if shared_nodes else 0
    rows_below = junction_count + len(terminals)
    height = (
        header_zone
        + top_margin
        + rows_below * lane_gap
        + bottom_margin
    )
    top_y = height - header_zone - top_margin
    terminal_top = top_y - (junction_count + 1) * lane_gap
    lane_y = {
        item["id"]: terminal_top - index * lane_gap
        for index, item in enumerate(terminals)
    }
    junction_y = top_y - lane_gap if junction_count else top_y

    depths = graph.get("depth") or {}
    max_depth = max([int(value) for value in depths.values()] or [0])
    x_start = 0.85
    x_end = width - 0.35
    pitch = (x_end - x_start) / max(1, max_depth)
    text_width = max(0.58, min(1.12, pitch - 0.12))
    x_of = {
        node_id: x_start + int(depths.get(node_id, 0)) * pitch
        for node_id in nodes
    }

    descendants = graph.get("descendants") or {}
    y_of: dict[str, float] = {}
    for node_id in nodes:
        indices = descendants.get(
            node_id,
            {
                index
                for index, candidate in enumerate(terminals)
                if candidate["id"] == node_id
            },
        )
        if indices == terminal_indices:
            y_of[node_id] = top_y
        elif len(indices) > 1:
            y_of[node_id] = junction_y
        elif indices:
            y_of[node_id] = lane_y[terminals[next(iter(indices))]["id"]]
        else:
            y_of[node_id] = top_y

    fig = plt.figure(figsize=(width, height), facecolor=_WHITE, FigureClass=_FlowFigure)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, width)
    ax.set_ylim(0.0, height)
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.set_axis_off()
    ax.set_in_layout(False)
    ax.set_facecolor("none")

    _add_text(
        ax,
        0.13,
        height - _HEADER_TOP,
        title,
        size=_HEADER_SIZE,
        color=_INK,
        weight="bold",
        ha="left",
        va="top",
        gid="flow:header",
    )
    rule = ax.plot(
        [0.10, width - 0.10],
        [height - 0.35, height - 0.35],
        color=_RULE,
        linewidth=0.65,
        solid_capstyle="round",
        zorder=0,
    )[0]
    rule.set_gid("flow:rule")

    for parent, child in edges:
        if parent not in x_of or child not in x_of:
            continue
        xp, yp = x_of[parent], y_of[parent]
        xc, yc = x_of[child], y_of[child]
        if abs(yp - yc) < 1e-6:
            vertices = [(xp + _CIRCLE_R, yp), (xc - _CIRCLE_R, yc)]
            codes = [Path.MOVETO, Path.LINETO]
        else:
            route_x = xp + max(_CIRCLE_R + 0.10, text_width / 2.0 + 0.10)
            vertices = [
                (xp + _CIRCLE_R, yp),
                (route_x, yp),
                (route_x, yc),
                (xc - _CIRCLE_R, yc),
            ]
            codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO]
        edge = PathPatch(
            Path(vertices, codes),
            fill=False,
            edgecolor=_CONNECTOR,
            linewidth=0.9,
            capstyle="round",
            zorder=1,
        )
        edge.set_gid(f"flow:dag-edge:{parent}:{child}")
        ax.add_patch(edge)

    numbering = graph.get("numbering") or {}
    for node_id, node in nodes.items():
        x = x_of[node_id]
        y = y_of[node_id]
        circle = Circle(
            (x, y),
            radius=_CIRCLE_R,
            facecolor=_TEAL,
            edgecolor=_WHITE,
            linewidth=0.9,
            zorder=3,
            clip_on=False,
        )
        circle.set_gid(f"flow:dag-node:{node_id}")
        ax.add_patch(circle)
        _add_text(
            ax,
            x,
            y,
            str(numbering.get(node_id, "")),
            size=_NUMBER_SIZE,
            color=_WHITE,
            weight="bold",
            ha="center",
            va="center",
            gid=f"flow:dag-number:{node_id}",
            zorder=4,
        )
        name_lines = _wrap_text(str(node.get("name", "")), text_width, _NAME_SIZE)
        detail_lines = _wrap_text(str(node.get("detail", "")), text_width, _DETAIL_SIZE)
        text_top = y - _CIRCLE_R - _TEXT_GAP
        for line_index, line in enumerate(name_lines):
            _add_text(
                ax,
                x,
                text_top - line_index * _NAME_STEP,
                line,
                size=_NAME_SIZE,
                color=_NAME_BLUE,
                ha="center",
                va="top",
                gid=f"flow:dag-name:{node_id}:{line_index}",
            )
        if detail_lines:
            detail_top = text_top - len(name_lines) * _NAME_STEP - _DETAIL_GAP
            for line_index, line in enumerate(detail_lines):
                _add_text(
                    ax,
                    x,
                    detail_top - line_index * _DETAIL_STEP,
                    line,
                    size=_DETAIL_SIZE,
                    color=_DETAIL_GREY,
                    ha="center",
                    va="top",
                    gid=f"flow:dag-detail:{node_id}:{line_index}",
                )

    for index, terminal in enumerate(terminals):
        label = str(terminal.get("label", ""))
        if not label:
            continue
        label_x = 0.10
        label_width = 3.15
        label_lines = _wrap_text(label, label_width, _BRANCH_SIZE)
        label_y = (
            lane_y[terminal["id"]]
            + 0.18
            + max(0, len(label_lines) - 1) * _DETAIL_STEP
        )
        for line_index, line in enumerate(label_lines):
            _add_text(
                ax,
                label_x,
                label_y - line_index * _DETAIL_STEP,
                line,
                size=_BRANCH_SIZE,
                color=_BRANCH_GREY,
                weight="bold",
                ha="left",
                va="bottom",
                gid=f"flow:dag-branch:{index}:{line_index}",
            )
    return fig


def draw_dag_flow(graph: dict) -> Figure:
    """Draw a compact DAG with a vertical shared trunk and right-hand branches."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch

    if not isinstance(graph, dict):
        raise TypeError("graph must be a dictionary from build_flow_graph")
    nodes = graph.get("nodes") or {}
    edges = graph.get("edges") or []
    terminals = graph.get("terminals") or []
    root = graph.get("root")
    if root not in nodes or not terminals:
        raise ValueError("DAG graph needs a root and terminal nodes")

    terminal_indices = set(range(len(terminals)))
    descendants = graph.get("descendants") or {}
    depths = graph.get("depth") or {}
    trunk_ids = [
        node_id
        for node_id, indices in descendants.items()
        if indices == terminal_indices
    ]
    trunk_ids.sort(key=lambda node_id: int(depths.get(node_id, 0)))
    trunk_set = set(trunk_ids)
    if not trunk_ids:
        return _draw_dag_flow_horizontal(graph)

    width = _CANVAS_WIDTH
    top_margin = 0.50
    bottom_margin = 1.00
    trunk_gap = 0.82
    lane_gap = 1.65
    content_height = max(
        (len(trunk_ids) - 1) * trunk_gap,
        1.0 + (len(terminals) - 1) * lane_gap,
    )
    height = _HEADER_ZONE + top_margin + content_height + bottom_margin
    trunk_top = height - _HEADER_ZONE - top_margin
    trunk_y = {
        node_id: trunk_top - index * trunk_gap
        for index, node_id in enumerate(trunk_ids)
    }
    lane_top = trunk_top - 1.0
    lane_y = {
        item["id"]: lane_top - index * lane_gap
        for index, item in enumerate(terminals)
    }
    trunk_depth = max(int(depths.get(node_id, 0)) for node_id in trunk_ids)
    branch_x_start = 4.35
    branch_pitch = 1.30
    x_of: dict[str, float] = {node_id: 0.95 for node_id in trunk_ids}
    for node_id in nodes:
        if node_id in trunk_set:
            continue
        level = max(0, int(depths.get(node_id, 0)) - trunk_depth - 1)
        x_of[node_id] = branch_x_start + level * branch_pitch

    y_of: dict[str, float] = {}
    for node_id in nodes:
        if node_id in trunk_set:
            y_of[node_id] = trunk_y[node_id]
            continue
        indices = descendants.get(
            node_id,
            {
                index
                for index, item in enumerate(terminals)
                if item["id"] == node_id
            },
        )
        if len(indices) > 1:
            y_of[node_id] = sum(
                lane_y[terminals[index]["id"]] for index in indices
            ) / len(indices)
        elif indices:
            y_of[node_id] = lane_y[terminals[next(iter(indices))]["id"]]
        else:
            y_of[node_id] = lane_top

    fig = plt.figure(figsize=(width, height), facecolor=_WHITE, FigureClass=_FlowFigure)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, width)
    ax.set_ylim(0.0, height)
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.set_axis_off()
    ax.set_in_layout(False)
    ax.set_facecolor("none")
    title = _ellipsise(
        " ".join(str(graph.get("header", "")).split()),
        _CANVAS_WIDTH - 0.28,
        _HEADER_SIZE,
    )
    _add_text(
        ax,
        0.13,
        height - _HEADER_TOP,
        title,
        size=_HEADER_SIZE,
        color=_INK,
        weight="bold",
        ha="left",
        va="top",
        gid="flow:header",
    )
    rule = ax.plot(
        [0.10, width - 0.10],
        [height - 0.35, height - 0.35],
        color=_RULE,
        linewidth=0.65,
        solid_capstyle="round",
        zorder=0,
    )[0]
    rule.set_gid("flow:rule")

    for parent, child in edges:
        if parent not in x_of or child not in x_of:
            continue
        xp, yp = x_of[parent], y_of[parent]
        xc, yc = x_of[child], y_of[child]
        if parent in trunk_set and child in trunk_set:
            vertices = [(xp, yp - _CIRCLE_R), (xc, yc + _CIRCLE_R)]
            codes = [Path.MOVETO, Path.LINETO]
        elif parent in trunk_set:
            route_x = 2.50
            vertices = [
                (xp, yp - _CIRCLE_R),
                (xp, yp - _CIRCLE_R - 0.16),
                (route_x, yp - _CIRCLE_R - 0.16),
                (route_x, yc),
                (xc - _CIRCLE_R, yc),
            ]
            codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.LINETO]
        elif abs(yp - yc) < 1e-6:
            vertices = [(xp + _CIRCLE_R, yp), (xc - _CIRCLE_R, yc)]
            codes = [Path.MOVETO, Path.LINETO]
        else:
            route_x = xp + max(_CIRCLE_R + 0.12, 0.55 + 0.12)
            vertices = [
                (xp + _CIRCLE_R, yp),
                (route_x, yp),
                (route_x, yc),
                (xc - _CIRCLE_R, yc),
            ]
            codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO]
        edge = PathPatch(
            Path(vertices, codes),
            fill=False,
            edgecolor=_CONNECTOR,
            linewidth=0.9,
            capstyle="round",
            zorder=1,
        )
        edge.set_gid(f"flow:dag-edge:{parent}:{child}")
        ax.add_patch(edge)

    numbering = graph.get("numbering") or {}
    for node_id, node in nodes.items():
        x = x_of[node_id]
        y = y_of[node_id]
        circle = Circle(
            (x, y),
            radius=_CIRCLE_R,
            facecolor=_TEAL,
            edgecolor=_WHITE,
            linewidth=0.9,
            zorder=3,
            clip_on=False,
        )
        circle.set_gid(f"flow:dag-node:{node_id}")
        ax.add_patch(circle)
        _add_text(
            ax,
            x,
            y,
            str(numbering.get(node_id, "")),
            size=_NUMBER_SIZE,
            color=_WHITE,
            weight="bold",
            ha="center",
            va="center",
            gid=f"flow:dag-number:{node_id}",
            zorder=4,
        )
        if node_id in trunk_set:
            name_lines = _wrap_text(str(node.get("name", "")), 1.28, _NAME_SIZE)
            detail_lines = _wrap_text(str(node.get("detail", "")), 1.28, _DETAIL_SIZE)
            top = y + 0.04
            for line_index, line in enumerate(name_lines):
                _add_text(
                    ax,
                    x + 0.28,
                    top - line_index * _NAME_STEP,
                    line,
                    size=_NAME_SIZE,
                    color=_NAME_BLUE,
                    ha="left",
                    va="top",
                    gid=f"flow:dag-name:{node_id}:{line_index}",
                )
            detail_top = top - len(name_lines) * _NAME_STEP - 0.02
            for line_index, line in enumerate(detail_lines):
                _add_text(
                    ax,
                    x + 0.28,
                    detail_top - line_index * _DETAIL_STEP,
                    line,
                    size=_DETAIL_SIZE,
                    color=_DETAIL_GREY,
                    ha="left",
                    va="top",
                    gid=f"flow:dag-detail:{node_id}:{line_index}",
                )
        else:
            name_lines = _wrap_text(str(node.get("name", "")), 1.10, _NAME_SIZE)
            detail_lines = _wrap_text(str(node.get("detail", "")), 1.10, _DETAIL_SIZE)
            text_top = y - _CIRCLE_R - _TEXT_GAP
            for line_index, line in enumerate(name_lines):
                _add_text(
                    ax,
                    x,
                    text_top - line_index * _NAME_STEP,
                    line,
                    size=_NAME_SIZE,
                    color=_NAME_BLUE,
                    ha="center",
                    va="top",
                    gid=f"flow:dag-name:{node_id}:{line_index}",
                )
            if detail_lines:
                detail_top = text_top - len(name_lines) * _NAME_STEP - _DETAIL_GAP
                for line_index, line in enumerate(detail_lines):
                    _add_text(
                        ax,
                        x,
                        detail_top - line_index * _DETAIL_STEP,
                        line,
                        size=_DETAIL_SIZE,
                        color=_DETAIL_GREY,
                        ha="center",
                        va="top",
                        gid=f"flow:dag-detail:{node_id}:{line_index}",
                    )

    for index, terminal in enumerate(terminals):
        label = str(terminal.get("label", ""))
        if not label:
            continue
        branch_start = terminal.get("branch_start") or terminal["id"]
        label_x = x_of.get(branch_start, 2.62)
        if terminal["id"] == "synthetic:paired_summary":
            label_x = x_of[branch_start] + 0.30
            label_width = max(1.5, width - label_x - 0.15)
            label_ha = "left"
        else:
            label_width = 2.45
            label_ha = "center"
        label_lines = _wrap_text(label, label_width, _BRANCH_SIZE)
        label_y = (
            lane_y[terminal["id"]]
            + 0.28
            + max(0, len(label_lines) - 1) * _DETAIL_STEP
        )
        for line_index, line in enumerate(label_lines):
            _add_text(
                ax,
                label_x,
                label_y - line_index * _DETAIL_STEP,
                line,
                size=_BRANCH_SIZE,
                color=_BRANCH_GREY,
                weight="bold",
                ha=label_ha,
                va="bottom",
                gid=f"flow:dag-branch:{index}:{line_index}",
            )
    return fig


def _normalise(
    header: str,
    lanes: list[tuple[str, list[tuple[str, str]]]],
) -> tuple[str, list[_Lane]]:
    if not isinstance(header, str):
        raise TypeError("header must be a string")
    title = " ".join(header.split())

    if isinstance(lanes, (str, bytes)) or not isinstance(lanes, (list, tuple)):
        raise TypeError("lanes must be a sequence of (branch_name, nodes) pairs")
    if not lanes:
        raise ValueError("lanes must contain at least one analysis path")

    specs: list[_Lane] = []
    for lane_index, lane in enumerate(lanes):
        if isinstance(lane, (str, bytes)) or not isinstance(lane, (list, tuple)) or len(lane) != 2:
            raise TypeError(f"lane {lane_index + 1} must be a (branch_name, nodes) pair")
        branch, nodes = lane
        if branch is None:
            branch = ""
        if not isinstance(branch, str):
            raise TypeError(f"branch name of lane {lane_index + 1} must be a string")
        branch = " ".join(branch.split())
        if isinstance(nodes, (str, bytes)):
            raise TypeError(f"nodes of lane {lane_index + 1} must be a sequence")
        try:
            node_items = list(nodes)
        except TypeError as exc:
            raise TypeError(f"nodes of lane {lane_index + 1} must be a sequence") from exc
        if not node_items:
            raise ValueError(f"lane {lane_index + 1} has no nodes")

        normalised: list[_Node] = []
        for node_index, node in enumerate(node_items):
            if isinstance(node, (str, bytes)) or not isinstance(node, (list, tuple)) or len(node) != 2:
                raise TypeError(
                    f"node {node_index + 1} of lane {lane_index + 1} must be "
                    "(method_name, parameter_note)"
                )
            method, detail = node
            if not isinstance(method, str):
                raise TypeError(
                    f"method name of node {node_index + 1} in lane {lane_index + 1} must be a string"
                )
            method = " ".join(method.split())
            if not method:
                raise ValueError(
                    f"method name of node {node_index + 1} in lane {lane_index + 1} is empty"
                )
            if detail is None:
                detail = ""
            elif not isinstance(detail, str):
                raise TypeError(
                    f"parameter note of node {node_index + 1} in lane {lane_index + 1} must be a string"
                )
            paragraphs = [" ".join(part.split()) for part in detail.splitlines() if part.strip()]
            normalised.append(_Node(method=method, detail="\n".join(paragraphs)))
        specs.append(_Lane(label=branch, nodes=tuple(normalised)))
    return title, specs


def _split_nodes(nodes: tuple[_Node, ...]) -> list[list[_Node]]:
    """Split one path into balanced rows of at most eight milestones."""
    count = len(nodes)
    if count <= _MAX_PER_ROW:
        return [list(nodes)]
    row_count = ceil(count / _MAX_PER_ROW)
    base, extra = divmod(count, row_count)
    rows: list[list[_Node]] = []
    start = 0
    for row_index in range(row_count):
        size = base + (1 if row_index < extra else 0)
        rows.append(list(nodes[start : start + size]))
        start += size
    return rows


def _column_geometry(width: float, columns: int) -> tuple[list[float], float]:
    if columns == 1:
        return [width / 2.0], min(1.18, width - 0.34)

    text_width = min(1.18, _MAX_SHORT_PITCH - 0.17)
    right_edge = width - _RIGHT_PAD - text_width / 2.0
    pitch = min(_MAX_SHORT_PITCH, (right_edge - _TRACK_LEFT) / (columns - 1))
    text_width = min(1.18, max(0.66, pitch - 0.17))

    # Recompute the available right edge after the final text measure, then
    # centre short paths instead of stretching two or three nodes across 9.6 in.
    right_edge = width - _RIGHT_PAD - text_width / 2.0
    pitch = min(_MAX_SHORT_PITCH, (right_edge - _TRACK_LEFT) / (columns - 1))
    text_width = min(1.18, max(0.66, pitch - 0.17))
    span = (columns - 1) * pitch
    start = (_TRACK_LEFT + width - _RIGHT_PAD - text_width / 2.0 - span) / 2.0
    xs = [start + index * pitch for index in range(columns)]
    return xs, text_width


def _row_geometry(xs: list[float], count: int) -> list[float]:
    """Centre a short row on the shared column grid without changing pitch."""
    if count >= len(xs) or len(xs) == 1:
        return xs[:count]
    pitch = xs[1] - xs[0]
    offset = (len(xs) - count) * pitch / 2.0
    return [x + offset for x in xs[:count]]


def _prepare_row(nodes: list[_Node], text_width: float) -> _Row:
    names = [_wrap_text(node.method, text_width, _NAME_SIZE) for node in nodes]
    details = [_wrap_text(node.detail, text_width, _DETAIL_SIZE) for node in nodes]
    text_heights = []
    for name_lines, detail_lines in zip(names, details):
        height = len(name_lines) * _NAME_STEP
        if detail_lines:
            height += _DETAIL_GAP + len(detail_lines) * _DETAIL_STEP
        text_heights.append(height)
    text_height = max(max(text_heights), _STANDARD_TEXT_HEIGHT)
    block_height = _ABOVE + _CIRCLE_R + _TEXT_GAP + text_height + _BOTTOM_PAD
    return _Row(
        nodes=nodes,
        names=names,
        details=details,
        block_height=block_height,
    )


def _draw_fork(ax, lanes: list[_LaneLayout], xs: list[float]) -> None:
    if len(lanes) < 2:
        return
    top = max(lane.first_baseline for lane in lanes)
    bottom = min(lane.first_baseline for lane in lanes)
    trunk = ax.plot(
        [_FORK_X, _FORK_X],
        [bottom, top],
        color=_CONNECTOR,
        linewidth=0.9,
        solid_capstyle="round",
        zorder=1,
    )[0]
    trunk.set_gid("flow:fork")
    for lane_index, lane in enumerate(lanes):
        first_x = _row_geometry(xs, len(lane.rows[0].nodes))[0]
        rail = ax.plot(
            [_FORK_X, first_x],
            [lane.first_baseline, lane.first_baseline],
            color=_CONNECTOR,
            linewidth=0.9,
            solid_capstyle="round",
            zorder=1,
        )[0]
        rail.set_gid(f"flow:fork-rail:{lane_index}")
    _add_text(
        ax,
        0.10,
        (top + bottom) / 2.0,
        "并行分支",
        size=_DETAIL_SIZE,
        color=_BRANCH_GREY,
        ha="center",
        va="center",
        rotation=90,
        gid="flow:parallel-label",
    )


def _draw_row(
    ax,
    lane: _LaneLayout,
    lane_index: int,
    row_index: int,
    row: _Row,
    xs: list[float],
    lane_node_count: int,
) -> None:
    row_xs = _row_geometry(xs, len(row.nodes))
    first = row_xs[0]
    last = row_xs[-1]
    if len(row.nodes) > 1:
        track = ax.plot(
            [first, last],
            [row.baseline, row.baseline],
            color=_CONNECTOR,
            linewidth=1.0,
            solid_capstyle="round",
            zorder=1,
        )[0]
        track.set_gid(f"flow:track:{lane_index}:{row_index}")

    if lane.display_label:
        label = lane.display_label
        if row_index:
            label = f"{label} · 续"
        label_x = _BRANCH_X if row_index == 0 else row_xs[0] + 0.20
        available = ax.get_xlim()[1] - label_x - 0.16
        label = _ellipsise(label, available, _BRANCH_SIZE)
        _add_text(
            ax,
            label_x,
            row.baseline + 0.115,
            label,
            size=_BRANCH_SIZE,
            color=_BRANCH_GREY,
            weight="bold",
            ha="left",
            va="bottom",
            gid=f"flow:branch:{lane_index}:{row_index}",
        )

    global_index = 0
    for previous in lane.rows[:row_index]:
        global_index += len(previous.nodes)

    for column, (node, name_lines, detail_lines) in enumerate(zip(row.nodes, row.names, row.details)):
        x = row_xs[column]
        final = global_index + column == lane_node_count - 1
        fill = _ORANGE if final else _TEAL
        circle = Circle(
            (x, row.baseline),
            radius=_CIRCLE_R,
            facecolor=fill,
            edgecolor=_WHITE,
            linewidth=0.9,
            zorder=3,
            clip_on=False,
        )
        circle.set_gid(f"flow:node:{lane_index}:{row_index}:{column}")
        ax.add_patch(circle)
        _add_text(
            ax,
            x,
            row.baseline,
            str(global_index + column + 1),
            size=_NUMBER_SIZE,
            color=_WHITE,
            weight="bold",
            ha="center",
            va="center",
            gid=f"flow:number:{lane_index}:{row_index}:{column}",
            zorder=4,
        )

        text_top = row.baseline - _CIRCLE_R - _TEXT_GAP
        for line_index, line in enumerate(name_lines):
            _add_text(
                ax,
                x,
                text_top - line_index * _NAME_STEP,
                line,
                size=_NAME_SIZE,
                color=_NAME_BLUE,
                ha="center",
                va="top",
                gid=f"flow:name:{lane_index}:{row_index}:{column}:{line_index}",
            )
        if detail_lines:
            detail_top = text_top - len(name_lines) * _NAME_STEP - _DETAIL_GAP
            for line_index, line in enumerate(detail_lines):
                _add_text(
                    ax,
                    x,
                    detail_top - line_index * _DETAIL_STEP,
                    line,
                    size=_DETAIL_SIZE,
                    color=_DETAIL_GREY,
                    ha="center",
                    va="top",
                    gid=f"flow:detail:{lane_index}:{row_index}:{column}:{line_index}",
                )


def _draw_wrap_connector(
    ax,
    lane_index: int,
    row_index: int,
    previous: _Row,
    following: _Row,
    xs: list[float],
    text_width: float,
) -> None:
    """Link wrapped rows inside one lane, never between different lanes."""
    start_x = _row_geometry(xs, len(previous.nodes))[-1]
    end_x = _row_geometry(xs, len(following.nodes))[0]
    start_y = previous.baseline
    end_y = following.baseline
    route_y = (previous.bottom + following.top) / 2.0
    # Keep the return path clearly inside its own lane and away from the shared
    # fork trunk, so a wrapped row cannot look attached to another branch.
    route_x = max(_FORK_X + 0.22, end_x - 0.40)
    right_x = min(
        ax.get_xlim()[1] - 0.09,
        max(start_x + 0.22, start_x + text_width / 2.0 + 0.10),
    )

    vertices = [
        (start_x + _CIRCLE_R + 0.02, start_y),
        (right_x, start_y),
        (right_x, route_y),
        (route_x, route_y),
        (route_x, end_y),
        (end_x - _CIRCLE_R - 0.03, end_y),
    ]
    codes = [
        Path.MOVETO,
        Path.LINETO,
        Path.LINETO,
        Path.LINETO,
        Path.LINETO,
        Path.LINETO,
    ]
    route = PathPatch(
        Path(vertices, codes),
        fill=False,
        edgecolor=_CONTINUATION,
        linewidth=0.8,
        linestyle=(0, (2.2, 2.2)),
        capstyle="butt",
        joinstyle="round",
        zorder=1,
    )
    route.set_gid(f"flow:wrap:{lane_index}:{row_index}")
    ax.add_patch(route)

    arrow = FancyArrowPatch(
        (route_x, end_y),
        (end_x - _CIRCLE_R - 0.025, end_y),
        arrowstyle="-|>",
        mutation_scale=6,
        linewidth=0.8,
        color=_CONTINUATION,
        shrinkA=0,
        shrinkB=0,
        zorder=1,
    )
    arrow.set_gid(f"flow:wrap-arrow:{lane_index}:{row_index}")
    ax.add_patch(arrow)
    _add_text(
        ax,
        (start_x + end_x) / 2.0,
        route_y + 0.018,
        "续",
        size=_DETAIL_SIZE,
        color=_CONTINUATION,
        ha="center",
        va="bottom",
        gid=f"flow:continue-label:{lane_index}:{row_index}",
    )


def _add_text(
    ax,
    x: float,
    y: float,
    text: str,
    *,
    size: float,
    color: str,
    ha: str,
    va: str,
    gid: str,
    weight: str = "normal",
    rotation: float = 0.0,
    zorder: int = 4,
):
    artist = ax.text(
        x,
        y,
        text,
        fontsize=size,
        fontproperties=_FONT,
        color=color,
        fontweight=weight,
        ha=ha,
        va=va,
        rotation=rotation,
        rotation_mode="anchor",
        zorder=zorder,
        clip_on=False,
    )
    artist.set_gid(gid)
    return artist


def _char_width(ch: str) -> float:
    """Conservative width in em, including CJK and common report glyphs."""
    if ch.isspace():
        return 0.30
    if unicodedata.combining(ch):
        return 0.0
    if ch in "…—":
        return 1.0
    if ch == "–":
        return 0.55
    if ch in "ilI.,;:'!|`":
        return 0.24
    if ch in "mwMW@":
        return 0.80
    if ch.isdigit():
        return 0.58
    if "A" <= ch <= "Z":
        return 0.64
    if "a" <= ch <= "z":
        return 0.52
    if unicodedata.east_asian_width(ch) in {"W", "F"}:
        return 1.0
    return 0.48


def _display_width(text: str) -> float:
    return sum(_char_width(ch) for ch in text) * 1.02


def _text_width_in(text: str, size: float, *, bold: bool = False) -> float:
    if not text:
        return 0.0
    factor = 1.04 if bold else 1.0
    return _display_width(text) * factor * size / 72.0


def _wrap_text(text: str, max_width: float, size: float) -> list[str]:
    """Wrap CJK, Latin words, and parameter strings without overflowing a cell."""
    if not text:
        return []
    max_em = max(0.25, max_width * 72.0 / size)
    output: list[str] = []

    for paragraph in text.split("\n"):
        tokens = _TOKEN_RE.findall(" ".join(paragraph.split()))
        if not tokens:
            continue
        line = ""
        for token in tokens:
            if token.isspace():
                if line and not line.endswith(" "):
                    line += " "
                continue
            while token:
                candidate = line + token
                if _display_width(candidate.rstrip()) <= max_em:
                    line = candidate
                    token = ""
                    continue

                if not line.strip():
                    cut = _longest_prefix(token, max_em)
                    output.append(token[:cut])
                    token = token[cut:]
                    continue

                if token[0] in _NO_LINE_START:
                    line += token[0]
                    token = token[1:]
                    output.append(line.rstrip())
                    line = ""
                else:
                    output.append(line.rstrip())
                    line = ""
        if line.strip():
            output.append(line.rstrip())

    return output


def _longest_prefix(token: str, max_em: float) -> int:
    """Return a positive character count that fits, even for unbroken tokens."""
    width = 0.0
    for index, char in enumerate(token):
        next_width = width + _char_width(char) * 1.02
        if index and next_width > max_em:
            return index
        width = next_width
    return max(1, len(token))


def _ellipsise(text: str, max_width: float, size: float) -> str:
    if not text or _text_width_in(text, size, bold=True) <= max_width:
        return text
    ellipsis = "…"
    chars = list(text)
    while chars and _text_width_in("".join(chars) + ellipsis, size, bold=True) > max_width:
        chars.pop()
    return "".join(chars).rstrip(" ，。、；：") + ellipsis
