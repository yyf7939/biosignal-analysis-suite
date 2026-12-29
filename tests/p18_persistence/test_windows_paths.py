"""Windows path-length regressions for the atomic persistence layer.

The P0 defect: ``atomic_write_*`` used ``.tmp-{target.name}-{uuid4().hex}`` as
its sibling temp name.  That adds the full target name plus 32 hex characters,
so a deep checkout (or a deep run directory) crossed the legacy 260-character
MAX_PATH limit at *publish* time and raised ``FileNotFoundError``.  A strict
delivery check then saw a failed run and returned exit code 1 instead of the
expected 2 for a partial delivery.

These tests pin the fix: short sibling temp names, cleanup after a failed
publish, retry on a (theoretical) temp-name collision, and atomic writes /
blobs / checkpoints / run-directory locking that keep working past MAX_PATH.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from biosig.persistence import (
    BlobStore,
    PersistenceError,
    RunLock,
    _TEMP_PREFIX,
    _canonical_native_path,
    _is_within_root,
    _normalise_canonical,
    _safe_relative,
    _temp_path,
    _win_native,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_npy,
    create_run_directory,
    open_resume_directory,
)
from tests._temp import workspace_temp_dir
from tests.p02_delivery.test_cli_delivery import _write_eeg, _write_request

# Windows counts the terminating NUL, and directories have an even tighter
# limit (MAX_PATH - 12).  Both are irrelevant on POSIX, where paths are long.
LEGACY_MAX_PATH = 260
LEGACY_MAX_DIRECTORY = 248
OLD_TEMP_OVERHEAD = len(".tmp-") + 1 + 32  # prefix + separator + uuid4().hex

windows_only = unittest.skipUnless(os.name == "nt", "Windows MAX_PATH regression")


def _make_dirs(path: Path) -> None:
    """Create nested directories even when the full path exceeds MAX_PATH."""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        if os.name != "nt":
            raise
        os.makedirs(_win_native(path), exist_ok=True)


def _pad_to(base: Path, minimum: int, width: int = 200) -> Path:
    """Append one exactly-sized directory level so ``str(path)`` >= minimum.

    Tests run both under a shallow checkout and under a deep one, so the depth
    is computed instead of hard-coded.
    """
    path = base
    while len(str(path)) < minimum:
        missing = minimum - len(str(path)) - 1
        if missing <= 0:
            break
        path = path / ("d" * min(missing, width))
        _make_dirs(path)
    return path


def _rmtree_durable(path: Path) -> None:
    """Remove a tree whose depth exceeds what shutil.rmtree can address."""
    target = _win_native(path)
    try:
        entries = list(os.scandir(target))
    except (FileNotFoundError, NotADirectoryError):
        try:
            os.unlink(target)
        except OSError:
            pass
        return
    for entry in entries:
        if _is_reparse_point(entry):
            _remove_reparse_point(entry)
            continue
        _rmtree_durable(Path(entry.path))
    try:
        os.rmdir(target)
    except OSError:
        pass


def _is_reparse_point(entry: os.DirEntry) -> bool:
    try:
        info = entry.stat(follow_symlinks=False)
    except OSError:
        return False
    attributes = getattr(info, "st_file_attributes", 0)
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _remove_reparse_point(entry: os.DirEntry) -> None:
    """Delete the link/junction itself, never walk into its target."""
    try:
        directory = entry.is_dir(follow_symlinks=False)
    except OSError:
        directory = False
    try:
        if directory:
            os.rmdir(entry.path)
        else:
            os.unlink(entry.path)
    except OSError:
        pass


def _make_junction(link: Path, target: Path) -> None:
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise unittest.SkipTest(f"cannot create a junction: {result.stderr or result.stdout}")


@contextmanager
def _deep_temp(prefix: str):
    """workspace_temp_dir plus cleanup that understands >MAX_PATH trees."""
    with workspace_temp_dir(prefix) as raw:
        try:
            yield Path(raw)
        finally:
            _rmtree_durable(Path(raw))


class TempNameTests(unittest.TestCase):
    """Platform-independent guarantees for the sibling temp file."""

    def test_temp_name_is_short_and_does_not_embed_the_target_name(self) -> None:
        target = Path("artifact-" + "x" * 108 + ".json")
        temp = _temp_path(target)
        self.assertEqual(temp.parent, target.parent)
        self.assertTrue(temp.name.startswith(_TEMP_PREFIX))
        self.assertLessEqual(len(temp.name), 20)
        self.assertNotIn("xxxx", temp.name)
        # The old scheme embedded the whole 117-character target name.
        self.assertGreater(len(".tmp-" + target.name + "-" + uuid.uuid4().hex), 150)

    def test_temp_names_are_unique(self) -> None:
        target = Path("report.json")
        names = {_temp_path(target).name for _ in range(500)}
        self.assertEqual(len(names), 500)

    def test_temp_collision_retries_with_a_fresh_name(self) -> None:
        with workspace_temp_dir("p18-temp-collision-") as raw:
            target = Path(raw) / "artifact.json"
            first = uuid.UUID(bytes=b"\x01" * 16)
            second = uuid.UUID(bytes=b"\x02" * 16)
            taken = target.parent / f"{_TEMP_PREFIX}{first.hex[:12]}"
            taken.write_text("sentinel", encoding="utf-8")
            with patch(
                "biosig.persistence.uuid.uuid4", side_effect=[first, second]
            ):
                atomic_write_json(target, {"ok": True})
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"ok": True})
            # A pre-existing file must never be overwritten or deleted.
            self.assertEqual(taken.read_text(encoding="utf-8"), "sentinel")
            leftovers = sorted(p.name for p in target.parent.glob(f"{_TEMP_PREFIX}*"))
            self.assertEqual(leftovers, [taken.name])

    def test_failed_publish_cleans_up_the_temp_file(self) -> None:
        with workspace_temp_dir("p18-temp-cleanup-") as raw:
            target = Path(raw) / "artifact.json"
            with patch("biosig.persistence.os.replace", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    atomic_write_json(target, {"a": 1})
            self.assertFalse(target.exists())
            self.assertEqual(
                [p.name for p in target.parent.glob(f"{_TEMP_PREFIX}*")], []
            )


class NativePathTests(unittest.TestCase):
    def test_short_paths_keep_their_original_form(self) -> None:
        self.assertEqual(_win_native("relative/file.json"), "relative/file.json")

    @windows_only
    def test_long_paths_use_the_extended_length_prefix(self) -> None:
        long_path = Path("D:/tmp/" + "n" * 300 + ".json")
        self.assertTrue(_win_native(long_path).startswith("\\\\?\\"))
        unc = Path("//server/share/" + "n" * 300 + ".json")
        self.assertTrue(_win_native(unc).startswith("\\\\?\\UNC\\"))

    def test_posix_paths_are_never_rewritten(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX-only assertion")
        long_path = "/" + "/".join(["n" * 40] * 8) + ".json"
        self.assertEqual(_win_native(long_path), long_path)


class DeepPathAtomicWriteTests(unittest.TestCase):
    """The regression that used to make strict partial delivery return 1."""

    @windows_only
    def test_atomic_json_at_depth_where_the_old_temp_name_overflowed(self) -> None:
        with _deep_temp("p18-deep-publish-") as raw:
            # Target stays inside MAX_PATH; only the old temp name overflowed.
            base = _pad_to(raw, 150)
            target = base / ("artifact-" + "n" * 62 + ".json")  # 76-char name
            old_temp_length = len(str(target)) + OLD_TEMP_OVERHEAD
            # Deep enough that the old temp name overflowed, yet the final
            # target itself is still inside the legacy limit.
            self.assertLess(len(str(target)), 240)
            self.assertGreater(old_temp_length, LEGACY_MAX_PATH)
            self.assertLessEqual(len(str(target)) + 16, LEGACY_MAX_PATH)

            atomic_write_json(target, {"deep": True})
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"deep": True})
            self.assertEqual(list(base.glob(f"{_TEMP_PREFIX}*")), [])

            atomic_write_bytes(target, b"replaced")
            self.assertEqual(target.read_bytes(), b"replaced")

    @windows_only
    def test_atomic_npy_and_blob_roundtrip_beyond_max_path(self) -> None:
        with _deep_temp("p18-vlong-") as raw:
            base = _pad_to(raw, 250)
            target = base / ("array-" + "a" * 40 + ".npy")
            self.assertGreater(len(str(target)), 300)

            array = np.arange(4096, dtype=np.float64).reshape(64, 64)
            atomic_write_npy(target, array)
            saved = np.load(_win_native(target), allow_pickle=False)
            np.testing.assert_array_equal(saved, array)

            blobs = BlobStore(base / "run")
            ref = blobs.write_array(array)
            loaded = blobs.load_array(ref)
            np.testing.assert_array_equal(loaded, array)

            checkpoint = blobs.write_checkpoint(
                "deep-step", {"array": array}, metrics={"n": 4096}
            )
            restored = blobs.read_checkpoint(checkpoint)
            np.testing.assert_array_equal(restored["outputs"]["array"], array)
            self.assertEqual(restored["metrics"], {"n": 4096})

    @windows_only
    def test_run_directory_lock_and_resume_beyond_directory_limit(self) -> None:
        with _deep_temp("p18-deep-run-") as raw:
            base = _pad_to(raw, 235)
            run_dir = base / "runs" / "partial-strict-0123abcd"
            self.assertGreater(len(str(run_dir)), LEGACY_MAX_DIRECTORY)

            resolved, run_id = create_run_directory(workdir=run_dir)
            self.assertEqual(run_id, "partial-strict-0123abcd")
            self.assertTrue(os.path.isdir(_win_native(resolved)))

            with RunLock(resolved) as lock:
                self.assertTrue(lock.acquired)
                # A second writer must be refused while the lock is held.
                with self.assertRaises(Exception):
                    RunLock(resolved).acquire()
            self.assertFalse(lock.acquired)

            resumed = open_resume_directory(resolved)
            self.assertEqual(Path(resumed).name, "partial-strict-0123abcd")

            # Re-creating a non-empty run directory must still be refused.
            atomic_write_json(resolved / "manifest.json", {"run_id": run_id})
            with self.assertRaises(Exception):
                create_run_directory(workdir=run_dir)


class StrictDeliveryDeepPathTests(unittest.TestCase):
    """End-to-end guard for the reported 2 -> 1 exit-code regression."""

    @windows_only
    def test_strict_partial_delivery_keeps_exit_code_two_at_depth(self) -> None:
        import io
        from contextlib import redirect_stderr, redirect_stdout

        from biosig.cli import main as cli_main

        with _deep_temp("p18-delivery-") as raw:
            artifact_name = "a" * 53 + ".json"  # same 58-char shape as real artifacts
            base = None
            out = None
            for width in range(0, 160):
                candidate = (raw / ("d" * width)) if width else raw
                candidate_out = candidate / "runs" / "partial-strict"
                artifact_length = len(
                    str(candidate_out / "artifacts" / artifact_name)
                )
                if (
                    artifact_length + OLD_TEMP_OVERHEAD > LEGACY_MAX_PATH
                    and artifact_length + 16 <= LEGACY_MAX_PATH - 1
                ):
                    base, out = candidate, candidate_out
                    break
            self.assertIsNotNone(base, "could not construct an in-limit deep path")
            _make_dirs(base)
            (base / "data").mkdir(exist_ok=True)
            _write_eeg(base / "data" / "eeg_a.npz", ["C3", "C4"])
            _write_eeg(base / "data" / "eeg_b.npz", ["C3", "C4"], seed=6)
            _write_request(
                base / "partial.json",
                "p02_partial",
                "EEG 心算任务与背景的配对频谱分析",
                [
                    {"signal_id": "s1b", "path": "data/eeg_a.npz", "modality_hint": "EEG",
                     "metadata": {"subject_id": "S1", "task": "background"}},
                    {"signal_id": "s1a", "path": "data/eeg_a.npz", "modality_hint": "EEG",
                     "metadata": {"subject_id": "S1", "task": "arithmetic"}},
                    {"signal_id": "s2b", "path": "data/eeg_b.npz", "modality_hint": "EEG",
                     "metadata": {"subject_id": "S2", "task": "background"}},
                ],
                metadata={"paired_analysis": True},
            )
            argv = [
                "run",
                "--request", str(base / "partial.json"),
                "--out", str(out),
                "--require-complete",
            ]
            preview = io.StringIO()
            with redirect_stdout(preview):
                self.assertEqual(cli_main(["plan", "--request", argv[2], "--json"]), 0)
            argv.extend(["--confirm-plan", json.loads(preview.getvalue())["metadata"]["analysis_preview"]["confirmation_token"]])
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = cli_main(argv)

            self.assertEqual(code, 2, msg=stderr.getvalue())
            self.assertIn("delivery=partial exit=2", stderr.getvalue())
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "degraded")
            self.assertEqual(manifest["delivery_status"], "partial")
            self.assertFalse(
                [s for s in manifest["steps"] if s["status"] == "failed"], manifest["notes"]
            )


class CanonicalContainmentTests(unittest.TestCase):
    """A deep path must be resolved for real before containment is accepted."""

    @windows_only
    def test_junction_escape_from_deep_root_is_rejected(self) -> None:
        with _deep_temp("p18-junction-") as raw:
            root = _pad_to(raw, 226)  # candidate below ends up >240 chars
            (root / "blobs").mkdir(parents=True)
            outside = raw / "outside"
            outside.mkdir()
            (outside / "x.npy").write_bytes(b"not a real blob")
            junction = root / "blobs" / "esc"
            _make_junction(junction, outside)

            store = BlobStore(root)
            with self.assertRaises(PersistenceError) as caught:
                store.read_checkpoint(
                    {"path": "blobs/esc/x.npy", "sha256": "sha256:0", "step_id": "s"}
                )
            self.assertIn("escapes the run directory", str(caught.exception))

    @windows_only
    def test_sibling_with_common_prefix_is_rejected(self) -> None:
        with _deep_temp("p18-prefix-") as raw:
            deep = _pad_to(raw, 218)  # candidate below ends up >240 chars
            root = deep / "run"
            sibling = deep / "run-evil"
            _make_dirs(root / "blobs")
            _make_dirs(sibling)
            (sibling / "x.npy").write_bytes(b"outside")
            _make_junction(root / "blobs" / "esc2", sibling)

            store = BlobStore(root)
            with self.assertRaises(PersistenceError) as caught:
                store.read_checkpoint(
                    {"path": "blobs/esc2/x.npy", "sha256": "sha256:0", "step_id": "s"}
                )
            self.assertIn("escapes the run directory", str(caught.exception))

            # A prefix-only textual check would wrongly accept "run-evil".
            self.assertFalse(
                _is_within_root(
                    _normalise_canonical(str(root)), _normalise_canonical(str(sibling))
                )
            )
            self.assertTrue(
                _is_within_root(
                    _normalise_canonical(str(root)),
                    _normalise_canonical(str(root / "blobs" / "array.npy")),
                )
            )

    @windows_only
    def test_valid_deep_file_is_accepted_after_canonicalisation(self) -> None:
        with _deep_temp("p18-canonical-ok-") as raw:
            root = _pad_to(raw, 226) / "run"
            blobs = BlobStore(root)
            array = np.arange(1024, dtype=np.float64)
            ref = blobs.write_array(array)
            self.assertGreater(len(str(root / ref["path"])), 240)
            resolved = _safe_relative(blobs.root, ref["path"])
            self.assertTrue(os.path.isfile(_win_native(resolved)))
            np.testing.assert_array_equal(blobs.load_array(ref), array)

    @windows_only
    def test_unresolvable_path_is_rejected_instead_of_trusted(self) -> None:
        with _deep_temp("p18-unresolvable-") as raw:
            root = _pad_to(raw, 226) / "run"
            _make_dirs(root / "blobs")
            target = root / "blobs" / ("a" * 40 + ".npy")
            self.assertGreater(len(str(target)), 240)
            with open(_win_native(target), "wb") as fh:
                fh.write(b"x")
            real_realpath = os.path.realpath

            def _refuse_blob(path, *args, **kwargs):
                if os.fspath(path).endswith(".npy"):
                    raise OSError("resolution refused")
                return real_realpath(path, *args, **kwargs)

            with patch(
                "biosig.persistence.os.path.realpath", side_effect=_refuse_blob
            ):
                with self.assertRaises(PersistenceError) as caught:
                    _safe_relative(root.resolve(), target.relative_to(root))
            self.assertIn("cannot resolve", str(caught.exception))

    @windows_only
    def test_canonical_path_uses_win32_final_path(self) -> None:
        with _deep_temp("p18-final-path-") as raw:
            root = _pad_to(raw, 226) / "run"
            _make_dirs(root / "blobs")
            target = root / "blobs" / ("b" * 40 + ".npy")
            with open(_win_native(target), "wb") as fh:
                fh.write(b"x")
            canonical = _canonical_native_path(target)
            self.assertIsInstance(canonical, str)
            self.assertEqual(canonical, _normalise_canonical(str(target)).lower())
            self.assertTrue(canonical.startswith(os.path.normcase(os.path.normpath(str(raw)))))


if __name__ == "__main__":
    unittest.main()
