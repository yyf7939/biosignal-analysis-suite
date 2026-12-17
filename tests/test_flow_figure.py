"""Contract and layout tests for the unified report flow figure."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import unittest
from uuid import uuid4
import warnings

from matplotlib.colors import to_rgba
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from biosig.figstyle import save_figure
from biosig.flow_figure import draw_flow


TEAL = to_rgba("#0F6B73")
ORANGE = to_rgba("#B86418")


def _nodes(count: int) -> list[tuple[str, str]]:
    base = [
        ("输入", "原始 EEG · 32 通道"),
        ("质量检查", "坏道 / 工频"),
        ("带通滤波", "4–40 Hz"),
        ("陷波", "50 Hz"),
        ("重参考", "平均参考"),
        ("伪迹校正", "ICA · 8 成分"),
        ("事件分段", "−0.2–0.8 s"),
        ("Welch PSD", "2 s 窗 · 50% 重叠"),
        ("频带功率", "θ/α/β"),
        ("对数变换", "log10"),
        ("特征标准化", "z-score"),
        ("配对汇总", "n=20"),
    ]
    return base[:count]


def _node_patches(fig: Figure):
    return [patch for patch in fig.axes[0].patches if (patch.get_gid() or "").startswith("flow:node:")]


def _texts(fig: Figure, prefix: str = ""):
    return [text for text in fig.axes[0].texts if (text.get_gid() or "").startswith(prefix)]


def _artists(fig: Figure, prefix: str):
    return [
        artist
        for artist in fig.axes[0].get_children()
        if (artist.get_gid() or "").startswith(prefix)
    ]


def _remove_tree(folder: Path) -> None:
    for child in sorted(folder.rglob("*"), reverse=True):
        if child.is_dir():
            child.rmdir()
        else:
            child.unlink()
    folder.rmdir()


def _node_rows(fig: Figure) -> dict[tuple[int, int], list[int]]:
    rows: dict[tuple[int, int], list[int]] = defaultdict(list)
    for patch in _node_patches(fig):
        _, _, lane, row, column = patch.get_gid().split(":")
        rows[(int(lane), int(row))].append(int(column))
    return {key: sorted(value) for key, value in rows.items()}


def _assert_text_layout_clear(testcase: unittest.TestCase, fig: Figure) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = list(fig.axes[0].texts)
    boxes = [text.get_window_extent(renderer) for text in texts]
    for (left_text, left_box), (right_text, right_box) in combinations(zip(texts, boxes), 2):
        testcase.assertFalse(
            left_box.overlaps(right_box),
            msg=f"text collision: {left_text.get_gid()} / {right_text.get_gid()}",
        )
    canvas = fig.bbox
    for text, box in zip(texts, boxes):
        testcase.assertGreaterEqual(box.x0, -0.5, msg=f"left clipping: {text.get_gid()}")
        testcase.assertGreaterEqual(box.y0, -0.5, msg=f"bottom clipping: {text.get_gid()}")
        testcase.assertLessEqual(box.x1, canvas.width + 0.5, msg=f"right clipping: {text.get_gid()}")
        testcase.assertLessEqual(box.y1, canvas.height + 0.5, msg=f"top clipping: {text.get_gid()}")


class FlowFigureTests(unittest.TestCase):
    def test_two_node_contract_and_header(self):
        fig = draw_flow(
            "EEG · 32 通道\n256 Hz",
            [("", [("输入", "原始信号"), ("α 功率", "8–13 Hz")])],
        )
        self.addCleanup(plt.close, fig)
        self.assertIsInstance(fig, Figure)
        self.assertEqual(len(fig.axes), 1)
        self.assertAlmostEqual(float(fig.get_size_inches()[0]), 9.60, places=6)

        ax = fig.axes[0]
        self.assertAlmostEqual(float(ax.get_aspect()), 1.0)
        self.assertFalse(ax.axison)
        self.assertEqual(len(_node_patches(fig)), 2)

        header = _texts(fig, "flow:header")
        self.assertEqual(len(header), 1)
        self.assertEqual(header[0].get_text(), "EEG · 32 通道 256 Hz")
        self.assertNotIn("\n", header[0].get_text())

        patches = _node_patches(fig)
        self.assertEqual(to_rgba(patches[0].get_facecolor()), TEAL)
        self.assertEqual(to_rgba(patches[1].get_facecolor()), ORANGE)
        self.assertEqual(sum(to_rgba(p.get_facecolor()) == ORANGE for p in patches), 1)
        self.assertEqual([p.radius for p in patches], [patches[0].radius, patches[0].radius])

        # One data inch maps to the same display length on both axes, so a
        # Circle patch is round in the rendered figure rather than an ellipse.
        origin = ax.transData.transform((0.0, 0.0))
        one_x = ax.transData.transform((1.0, 0.0))
        one_y = ax.transData.transform((0.0, 1.0))
        self.assertAlmostEqual(one_x[0] - origin[0], one_y[1] - origin[1], places=6)

        numbers = [text.get_text() for text in _texts(fig, "flow:number:")]
        self.assertEqual(numbers, ["1", "2"])
        self.assertTrue(all(text.get_fontsize() >= 8.0 for text in ax.texts))
        self.assertEqual({text.get_fontsize() for text in _texts(fig, "flow:name:")}, {10.6})
        self.assertEqual({text.get_fontsize() for text in _texts(fig, "flow:detail:")}, {9.0})

        centers = sorted(patch.center[0] for patch in patches)
        self.assertLess(centers[1] - centers[0], 0.4 * float(fig.get_size_inches()[0]))
        self.assertAlmostEqual(
            (centers[0] + centers[1]) / 2.0,
            float(fig.get_size_inches()[0]) / 2.0,
            delta=0.05,
        )
        _assert_text_layout_clear(self, fig)

    def test_node_counts_split_into_balanced_rows(self):
        expected = {
            2: [2],
            6: [6],
            8: [8],
            9: [5, 4],
            12: [6, 6],
        }
        for count, sizes in expected.items():
            with self.subTest(count=count):
                fig = draw_flow(
                    "EEG · 32 通道 · 256 Hz",
                    [("", _nodes(count))],
                )
                self.addCleanup(plt.close, fig)
                self.assertAlmostEqual(float(fig.get_size_inches()[0]), 9.60, places=6)
                rows = _node_rows(fig)
                self.assertEqual([len(rows[(0, index)]) for index in range(len(rows))], sizes)
                self.assertTrue(all(len(columns) <= 8 for columns in rows.values()))

                patches = sorted(_node_patches(fig), key=lambda p: p.get_gid())
                orange = [patch for patch in patches if to_rgba(patch.get_facecolor()) == ORANGE]
                self.assertEqual(len(orange), 1)
                self.assertEqual(orange[0].get_gid(), f"flow:node:0:{len(sizes) - 1}:{sizes[-1] - 1}")
                self.assertTrue(
                    all(to_rgba(patch.get_facecolor()) == TEAL for patch in patches if patch is not orange[0])
                )

                numbers = [text.get_text() for text in _texts(fig, "flow:number:")]
                self.assertEqual(numbers, [str(index) for index in range(1, count + 1)])
                wraps = _artists(fig, "flow:wrap:")
                self.assertEqual(len(wraps), len(sizes) - 1)
                _assert_text_layout_clear(self, fig)

        single_row_heights = []
        double_row_heights = []
        for count in (2, 6, 8):
            fig = draw_flow("EEG · 32 通道 · 256 Hz", [("", _nodes(count))])
            self.addCleanup(plt.close, fig)
            single_row_heights.append(float(fig.get_size_inches()[1]))
        for count in (9, 12):
            fig = draw_flow("EEG · 32 通道 · 256 Hz", [("", _nodes(count))])
            self.addCleanup(plt.close, fig)
            double_row_heights.append(float(fig.get_size_inches()[1]))
        self.assertEqual(len(set(round(value, 6) for value in single_row_heights)), 1)
        self.assertEqual(len(set(round(value, 6) for value in double_row_heights)), 1)

    def test_parallel_lanes_fork_and_never_cross_connect(self):
        fig = draw_flow(
            "EEG · 32 通道 · 256 Hz · 并行分支",
            [
                ("静息基线", _nodes(9)),
                ("任务条件", _nodes(4)),
            ],
        )
        self.addCleanup(plt.close, fig)
        rows = _node_rows(fig)
        self.assertEqual(
            {key: len(value) for key, value in rows.items()},
            {(0, 0): 5, (0, 1): 4, (1, 0): 4},
        )

        patches = _node_patches(fig)
        orange = [patch for patch in patches if to_rgba(patch.get_facecolor()) == ORANGE]
        self.assertEqual(len(orange), 2)
        self.assertEqual(
            {patch.get_gid() for patch in orange},
            {"flow:node:0:1:3", "flow:node:1:0:3"},
        )

        self.assertEqual(len(_artists(fig, "flow:fork")), 3)  # trunk + two branch rails
        self.assertEqual(len(_texts(fig, "flow:parallel-label")), 1)
        self.assertEqual(len(_texts(fig, "flow:branch:0:0")), 1)
        self.assertEqual(len(_texts(fig, "flow:branch:0:1")), 1)
        self.assertEqual(len(_texts(fig, "flow:branch:1:0")), 1)
        self.assertEqual(len(_artists(fig, "flow:wrap:")), 1)
        self.assertEqual(len(_artists(fig, "flow:wrap:0:0")), 1)
        self.assertEqual(len(_artists(fig, "flow:wrap:1:")), 0)

        # Numbering restarts in each parallel branch and never implies a serial
        # continuation from one branch into the next.
        numbers = Counter(text.get_text() for text in _texts(fig, "flow:number:"))
        self.assertEqual(numbers["1"], 2)
        self.assertEqual(numbers["9"], 1)
        self.assertEqual(numbers["10"], 0)
        self.assertEqual(sum(numbers.values()), 13)
        _assert_text_layout_clear(self, fig)

    def test_empty_branch_labels_get_structural_names(self):
        fig = draw_flow(
            "EMG · 8 通道 · 1 kHz",
            [
                ("", _nodes(3)),
                ("", _nodes(4)),
            ],
        )
        self.addCleanup(plt.close, fig)
        labels = [text.get_text() for text in _texts(fig, "flow:branch:")]
        self.assertEqual(labels, ["分支 1", "分支 2"])

    def test_long_chinese_labels_wrap_without_collisions(self):
        long_nodes = [
            ("原始脑电输入与通道检查", "32 通道 · 256 Hz · 单位 µV"),
            ("零相位带通滤波", "4–40 Hz · 保留事件对齐"),
            ("独立成分分析伪迹校正", "自动识别眼电与肌电成分 · 8 个成分"),
            ("事件锁时分段与基线校正", "−0.2–0.8 s · 基线 −0.2–0 s"),
            ("Welch 功率谱密度估计", "2 s 汉宁窗 · 50% 重叠 · 1 Hz 分辨率"),
            ("频带功率与对数变换", "θ 4–8 Hz / α 8–13 Hz / β 13–30 Hz"),
            ("受试者层面配对统计", "500 次置换 · 双侧检验 · FDR 校正"),
            ("结果", "α 功率变化"),
        ]
        fig = draw_flow("EEG · 32 通道 · 256 Hz · 长标签", [("", long_nodes)])
        self.addCleanup(plt.close, fig)

        self.assertTrue(_texts(fig, "flow:name:0:0:0:1"), "long method names should wrap")
        self.assertTrue(_texts(fig, "flow:detail:0:0:2:1"), "long parameter notes should wrap")
        _assert_text_layout_clear(self, fig)

    def test_existing_save_figure_crops_without_layout_warning(self):
        fig = draw_flow(
            "EEG · 32 通道 · 256 Hz · 4 类运动想象",
            [("", _nodes(9))],
        )
        # Keep the transient output inside the checkout: DSH's workspace-write
        # sandbox denies writes outside it.  A plain mkdir is used instead of
        # TemporaryDirectory because the latter's restricted directory mode is
        # not writable through this sandbox on Windows.
        folder = Path(__file__).resolve().parent / f".tmp-flow-{uuid4().hex}"
        folder.mkdir()
        self.addCleanup(lambda: _remove_tree(folder))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            paths = save_figure(fig, folder / "flow", formats=("png", "svg"))
        self.assertTrue(Path(paths["png"]).is_file())
        self.assertTrue(Path(paths["svg"]).is_file())
        self.assertGreater(Path(paths["png"]).stat().st_size, 2_000)
        self.assertGreater(Path(paths["svg"]).stat().st_size, 2_000)
        self.assertFalse(any("tight_layout" in str(warning.message) for warning in caught))

    def test_invalid_structures_are_rejected(self):
        with self.assertRaises(ValueError):
            draw_flow("EEG", [])
        with self.assertRaises(ValueError):
            draw_flow("EEG", [("", [])])
        with self.assertRaises(ValueError):
            draw_flow("EEG", [("", [("", "参数")])])
        with self.assertRaises(TypeError):
            draw_flow("EEG", [("分支", "不是节点列表")])


if __name__ == "__main__":
    unittest.main()
