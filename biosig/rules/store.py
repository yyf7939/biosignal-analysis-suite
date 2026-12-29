"""Versioned, append-only rule store.

Layout::

    rules/
      active.json                  # pointer: version, hash, activation stage
      seed_rules.yaml              # bootstrap seed (never mutated automatically)
      versions/<version>/
        rules.yaml                 # immutable rule snapshot
        manifest.json              # hash, parent, author, diff summary
      proposals/<proposal_id>.json # mutable only through RuleService
      conflicts/<conflict_id>.json
      audit/audit.jsonl            # hash-chained audit log
      benchmarks/cases.json        # rule-level regression cases

Writes are serialized with a lock file and committed with ``os.replace``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

try:
    import yaml
except ImportError:  # pragma: no cover - dependency error is explicit at runtime
    yaml = None  # type: ignore[assignment]

from ..contracts import checksum, jsonable, utc_now
from .models import RuleProposal, RuleRecord, RuleValidationError, validate_rule


class RuleStoreError(RuntimeError):
    pass


_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_SOURCE_ROOT = _PACKAGE_ROOT.parent
_STORE_SUBDIRS = ("versions", "proposals", "conflicts", "audit", "benchmarks")


def user_rules_dir() -> Path:
    """Return the writable per-user rule-store location for an installed wheel.

    The location follows the platform convention rather than the current
    working directory, so a wheel installed read-only (or launched from an
    arbitrary directory) still has a writable store:

    * Windows: ``%LOCALAPPDATA%/biosig/rules``
    * macOS: ``~/Library/Application Support/biosig/rules``
    * Linux/other: ``$XDG_DATA_HOME/biosig/rules`` (or ``~/.local/share/...``)
    """

    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        base = os.environ.get("XDG_DATA_HOME")
        root = Path(base) if base else Path.home() / ".local" / "share"
    return root / "biosig" / "rules"


def packaged_rules_dir() -> Path:
    """Return the immutable baseline rule store bundled in the package."""

    return _PACKAGE_ROOT / "resources" / "rules"


def default_rules_root() -> Path:
    """Resolve the default writable rule store.

    A source checkout that still has the historical ``rules/`` directory keeps
    using it, so existing versions and audit records remain authoritative.  An
    installed wheel has no source checkout and therefore uses the per-user data
    directory.  ``BIOSIG_RULES_DIR`` always overrides either default.
    """

    source_rules = _SOURCE_ROOT / "rules"
    if (_SOURCE_ROOT / "pyproject.toml").is_file() and (source_rules / "active.json").is_file():
        return source_rules
    return user_rules_dir()


@dataclass
class RulesetSnapshot:
    version: str
    hash: str
    rules: list[RuleRecord]
    activation: dict[str, Any]
    manifest: dict[str, Any]
    path: Path
    evaluated_at: str | None = None

    def rule_map(self) -> dict[str, RuleRecord]:
        return {rule.rule_id: rule for rule in self.rules}

    def effective_rules(self, now: str | None = None) -> list[RuleRecord]:
        now = now or self.evaluated_at or utc_now()
        result = []
        for rule in self.rules:
            if rule.status != "active":
                continue
            if rule.effective_from and now < rule.effective_from:
                continue
            if rule.expires_at and now > rule.expires_at:
                continue
            result.append(rule)
        return result


def _canonical_hash(rules: list[RuleRecord]) -> str:
    payload = [rule.to_dict() for rule in sorted(rules, key=lambda r: r.rule_id)]
    return checksum(payload)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _load_yaml(path: Path) -> Any:
    if yaml is None:
        raise RuleStoreError("PyYAML is required to read rule files (pip install pyyaml)")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _dump_yaml(payload: Any) -> str:
    if yaml is None:
        raise RuleStoreError("PyYAML is required to write rule files (pip install pyyaml)")
    return yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)


def _validate_packaged_baseline(source: Path) -> dict[str, Any]:
    """Validate the bundled pointer and rule hash before copying it."""

    active_path = source / "active.json"
    if not active_path.is_file():
        raise RuleStoreError(
            f"packaged baseline rules are missing ({active_path}); reinstall the wheel"
        )
    try:
        active = json.loads(active_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuleStoreError(f"packaged baseline active.json is unreadable: {exc}") from exc
    version = active.get("ruleset_version")
    if not isinstance(version, str) or not version:
        raise RuleStoreError("packaged baseline active.json has no ruleset_version")
    relative = Path(str(active.get("path") or f"versions/{version}"))
    if relative.is_absolute() or ".." in relative.parts:
        raise RuleStoreError("packaged baseline active.json contains an unsafe path")
    rules_path = source / relative / "rules.yaml"
    if not rules_path.is_file():
        raise RuleStoreError(f"packaged baseline ruleset is missing: {rules_path}")
    payload = _load_yaml(rules_path)
    rules = [RuleRecord.from_dict(item) for item in payload.get("rules", [])]
    actual = _canonical_hash(rules)
    expected = active.get("rules_hash") or active.get("checksum")
    if expected and actual != expected:
        raise RuleStoreError("packaged baseline rule checksum mismatch; refusing to install it")
    return active


class RuleStore:
    def __init__(self, root: str | Path | None = None, auto_bootstrap: bool = True) -> None:
        env_root = os.environ.get("BIOSIG_RULES_DIR")
        if root is not None:
            selected = Path(root)
            self.root_origin = "explicit"
        elif env_root:
            selected = Path(env_root)
            self.root_origin = "BIOSIG_RULES_DIR"
        else:
            selected = default_rules_root()
            self.root_origin = "source-checkout" if selected == _SOURCE_ROOT / "rules" else "user-data"
        self.root = selected.expanduser().resolve()
        self.bootstrapped_from_package = False
        self.root.mkdir(parents=True, exist_ok=True)
        if auto_bootstrap and not (self.root / "active.json").exists():
            self._bootstrap_default()
        for sub in _STORE_SUBDIRS:
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------- initialization
    def _has_content(self) -> bool:
        """Return whether the store has any unmanaged files.

        Empty managed subdirectories (and the lock file created below) do not
        count, so a previously interrupted empty initialization can retry.
        """

        for entry in self.root.iterdir():
            if entry.name == ".lock":
                continue
            if entry.is_dir() and entry.name in _STORE_SUBDIRS:
                if any(path.is_file() for path in entry.rglob("*")):
                    return True
                continue
            return True
        return False

    def _bootstrap_default(self) -> None:
        seed = self.root / "seed_rules.yaml"
        if seed.is_file():
            # Historical source stores and explicitly supplied seeds keep their
            # existing bootstrap semantics; never replace their content.
            self.bootstrap(seed)
            return
        if self._has_content():
            raise RuleStoreError(
                f"rule store {self.root} has files but no active.json; refusing to overwrite it. "
                "Restore active.json or point BIOSIG_RULES_DIR to a new directory."
            )
        self._install_packaged_baseline()

    def _install_packaged_baseline(self) -> RulesetSnapshot:
        source = packaged_rules_dir()
        _validate_packaged_baseline(source)
        with self.lock():
            if (self.root / "active.json").exists():
                return self.load_active()
            if self._has_content():
                raise RuleStoreError(
                    f"rule store {self.root} changed during initialization; refusing to overwrite it"
                )
            files = sorted(path for path in source.rglob("*") if path.is_file())
            if not files:
                raise RuleStoreError(f"packaged baseline is empty: {source}")
            # Publish active.json before the seed.  A partially copied store
            # never looks initialized (and never falls back to an older seed
            # bootstrap) if the copy is interrupted.
            files.sort(
                key=lambda path: (
                    1 if path.name == "active.json" else 2 if path.name == "seed_rules.yaml" else 0,
                    str(path.relative_to(source)),
                )
            )
            for source_path in files:
                relative = source_path.relative_to(source)
                target = self.root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise RuleStoreError(f"refusing to overwrite existing rule file: {target}")
                temporary = target.with_name(target.name + f".tmp.{os.getpid()}.{time.time_ns()}")
                shutil.copyfile(source_path, temporary)
                os.replace(temporary, target)
            snapshot = self.load_active()
            self.append_audit(
                "bootstrap",
                {
                    "source": "packaged_baseline",
                    "ruleset_version": snapshot.version,
                    "rules_hash": snapshot.hash,
                    "root_origin": self.root_origin,
                },
            )
            self.bootstrapped_from_package = True
            return snapshot

    # ------------------------------------------------------------------ lock
    @contextlib.contextmanager
    def lock(self, timeout_s: float = 30.0) -> Iterator[None]:
        lock_path = self.root / ".lock"
        deadline = time.time() + timeout_s
        fd: int | None = None
        while fd is None:
            try:
                fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()} {utc_now()}".encode("utf-8"))
            except FileExistsError:
                if time.time() > deadline:
                    raise RuleStoreError(f"rule store is locked: {lock_path}")
                time.sleep(0.05)
        try:
            yield
        finally:
            if fd is not None:
                os.close(fd)
            with contextlib.suppress(FileNotFoundError):
                lock_path.unlink()

    # ------------------------------------------------------------- bootstrap
    def bootstrap(self, seed_path: str | Path, version: str = "2026.12.14.1") -> RulesetSnapshot:
        seed_path = Path(seed_path)
        payload = _load_yaml(seed_path)
        rules = [RuleRecord.from_dict(item) for item in payload.get("rules", [])]
        for rule in rules:
            if rule.status == "draft":
                rule.status = "active"
            errors = validate_rule(rule) if rule.status != "draft" else []
            if errors:
                raise RuleValidationError(f"{rule.rule_id}: {'; '.join(errors)}")
        with self.lock():
            if (self.root / "active.json").exists():
                return self.load_active()
            self._write_version(version, rules, parent=None, author="bootstrap", note="initial seed")
            self._write_active(
                version,
                _canonical_hash(rules),
                stage="active",
                percent=100,
                approved_by="bootstrap",
                note="initial seed",
                expected_current=None,
            )
        return self.load_active()

    # --------------------------------------------------------------- reading
    def load_active(self) -> RulesetSnapshot:
        active_path = self.root / "active.json"
        if not active_path.exists():
            raise RuleStoreError("no active ruleset; call bootstrap() first")
        active = json.loads(active_path.read_text(encoding="utf-8"))
        version = active["ruleset_version"]
        version_dir = self.root / active.get("path", f"versions/{version}")
        rules_path = version_dir / "rules.yaml"
        manifest_path = version_dir / "manifest.json"
        if not rules_path.exists():
            raise RuleStoreError(f"active ruleset is missing: {rules_path}")
        payload = _load_yaml(rules_path)
        rules = [RuleRecord.from_dict(item) for item in payload.get("rules", [])]
        actual_hash = _canonical_hash(rules)
        expected_hash = active.get("rules_hash") or active.get("checksum")
        if expected_hash and actual_hash != expected_hash:
            raise RuleStoreError(
                "active ruleset checksum mismatch; refusing to route with a modified rule file"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        return RulesetSnapshot(
            version=version,
            hash=actual_hash,
            rules=rules,
            activation=active.get("activation", {"stage": "active", "percent": 100}),
            manifest=manifest,
            path=version_dir,
        )

    def list_versions(self) -> list[dict[str, Any]]:
        result = []
        for manifest_path in sorted((self.root / "versions").glob("*/manifest.json")):
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            payload["path"] = str(manifest_path.parent)
            result.append(payload)
        return result

    def load_version(self, version: str) -> RulesetSnapshot:
        version_dir = self.root / "versions" / version
        manifest_path = version_dir / "manifest.json"
        rules_path = version_dir / "rules.yaml"
        if not manifest_path.exists() or not rules_path.exists():
            raise RuleStoreError(f"unknown ruleset version: {version}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rules = [RuleRecord.from_dict(item) for item in _load_yaml(rules_path).get("rules", [])]
        actual_hash = _canonical_hash(rules)
        if manifest.get("rules_hash") and manifest["rules_hash"] != actual_hash:
            raise RuleStoreError(f"ruleset {version} checksum mismatch")
        return RulesetSnapshot(
            version=version,
            hash=actual_hash,
            rules=rules,
            activation={"stage": "archived", "percent": 0},
            manifest=manifest,
            path=version_dir,
        )

    def get_rule(self, rule_id: str, version: str | None = None) -> RuleRecord:
        snapshot = self.load_version(version) if version else self.load_active()
        for rule in snapshot.rules:
            if rule.rule_id == rule_id:
                return rule
        raise KeyError(f"unknown rule: {rule_id}")

    # --------------------------------------------------------------- writing
    def next_version(self) -> str:
        prefix = time.strftime("%Y.%m.%d")
        existing = [p.name for p in (self.root / "versions").iterdir() if p.is_dir()]
        counters = []
        for name in existing:
            match = re.fullmatch(rf"{re.escape(prefix)}\.(\d+)", name)
            if match:
                counters.append(int(match.group(1)))
        return f"{prefix}.{(max(counters) + 1) if counters else 1}"

    def _write_version(
        self,
        version: str,
        rules: list[RuleRecord],
        parent: str | None,
        author: str,
        note: str,
    ) -> Path:
        version_dir = self.root / "versions" / version
        if version_dir.exists():
            raise RuleStoreError(f"version already exists: {version}")
        version_dir.mkdir(parents=True)
        rules_hash = _canonical_hash(rules)
        _atomic_write(
            version_dir / "rules.yaml",
            _dump_yaml({"schema_version": "1.0", "rules": [r.to_dict() for r in rules]}),
        )
        manifest = {
            "ruleset_version": version,
            "rules_hash": rules_hash,
            "parent": parent,
            "created_at": utc_now(),
            "author": author,
            "note": note,
            "rule_count": len(rules),
            "rule_ids": [r.rule_id for r in rules],
            "status_counts": {
                status: sum(1 for r in rules if r.status == status)
                for status in sorted({r.status for r in rules})
            },
        }
        _atomic_write(version_dir / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        return version_dir

    def _write_active(
        self,
        version: str,
        rules_hash: str,
        stage: str,
        percent: int,
        approved_by: str,
        note: str,
        expected_current: str | None,
    ) -> None:
        active_path = self.root / "active.json"
        current = json.loads(active_path.read_text(encoding="utf-8")) if active_path.exists() else {}
        if expected_current is not None and current.get("ruleset_version") != expected_current:
            raise RuleStoreError(
                f"active ruleset changed concurrently: expected {expected_current}, "
                f"found {current.get('ruleset_version')}"
            )
        if stage not in {"shadow", "canary", "active"}:
            raise RuleStoreError(f"invalid activation stage: {stage}")
        if not 0 <= percent <= 100:
            raise RuleStoreError("percent must be in [0, 100]")
        payload: dict[str, Any] = {
            "ruleset_version": version,
            "path": f"versions/{version}",
            "rules_hash": rules_hash,
            "activation": {
                "stage": stage,
                "percent": percent,
                "salt": current.get("activation", {}).get("salt", "biosig"),
            },
            "previous": (
                current.get("previous")
                if current.get("ruleset_version") == version
                else current.get("ruleset_version")
            ),
            "approved_by": approved_by,
            "activated_at": utc_now(),
            "note": note,
        }
        _atomic_write(active_path, json.dumps(payload, ensure_ascii=False, indent=2))
        self.append_audit(
            "activate" if stage != "shadow" else "shadow",
            {
                "ruleset_version": version,
                "rules_hash": rules_hash,
                "stage": stage,
                "percent": percent,
                "approved_by": approved_by,
                "previous": current.get("ruleset_version"),
                "note": note,
            },
        )

    def activate_version(
        self,
        version: str,
        stage: str,
        approved_by: str,
        note: str,
        percent: int | None = None,
        expected_current: str | None = None,
    ) -> RulesetSnapshot:
        with self.lock():
            snapshot = self.load_version(version)
            if stage == "shadow":
                percent = 0
            elif stage == "canary":
                percent = 10 if percent is None else percent
            else:
                percent = 100 if percent is None else percent
            self._write_active(
                version,
                snapshot.hash,
                stage=stage,
                percent=percent,
                approved_by=approved_by,
                note=note,
                expected_current=expected_current,
            )
        return self.load_active()

    def promote(
        self,
        stage: str,
        approved_by: str,
        note: str,
        percent: int | None = None,
        expected_current: str | None = None,
    ) -> RulesetSnapshot:
        active = self.load_active()
        return self.activate_version(
            active.version,
            stage=stage,
            approved_by=approved_by,
            note=note,
            percent=percent,
            expected_current=expected_current or active.version,
        )

    def rollback(
        self, to_version: str, approved_by: str, note: str, expected_current: str | None = None
    ) -> RulesetSnapshot:
        with self.lock():
            snapshot = self.load_version(to_version)
            self._write_active(
                to_version,
                snapshot.hash,
                stage="active",
                percent=100,
                approved_by=approved_by,
                note=f"rollback: {note}",
                expected_current=expected_current,
            )
            self.append_audit(
                "rollback",
                {"to_version": to_version, "approved_by": approved_by, "note": note},
            )
        return self.load_active()

    def add_rules_as_version(
        self,
        new_rules: list[RuleRecord],
        base_version: str | None = None,
        author: str = "rule-service",
        note: str = "",
        activate: bool = False,
        stage: str = "shadow",
        approved_by: str = "",
    ) -> RulesetSnapshot:
        with self.lock():
            base = self.load_version(base_version) if base_version else self.load_active()
            merged = {rule.rule_id: rule for rule in base.rules}
            for rule in new_rules:
                merged[rule.rule_id] = rule
            rules = sorted(merged.values(), key=lambda r: r.rule_id)
            version = self.next_version()
            self._write_version(version, rules, parent=base.version, author=author, note=note)
            if activate:
                self._write_active(
                    version,
                    _canonical_hash(rules),
                    stage=stage,
                    percent=0 if stage == "shadow" else (10 if stage == "canary" else 100),
                    approved_by=approved_by or author,
                    note=note,
                    expected_current=base.version,
                )
        return self.load_version(version) if not activate else self.load_active()

    # ------------------------------------------------------------- proposals
    def save_proposal(self, proposal: RuleProposal) -> None:
        proposal.updated_at = utc_now()
        _atomic_write(
            self.root / "proposals" / f"{proposal.proposal_id}.json",
            json.dumps(proposal.to_dict(), ensure_ascii=False, indent=2),
        )

    def load_proposal(self, proposal_id: str) -> RuleProposal:
        path = self.root / "proposals" / f"{proposal_id}.json"
        if not path.exists():
            raise KeyError(f"unknown proposal: {proposal_id}")
        return RuleProposal.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def list_proposals(self) -> list[RuleProposal]:
        result = []
        for path in sorted((self.root / "proposals").glob("*.json")):
            try:
                result.append(RuleProposal.from_dict(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, json.JSONDecodeError, KeyError):
                continue
        return result

    # ---------------------------------------------------------------- audit
    def append_audit(self, event: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        audit_dir = self.root / "audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        path = audit_dir / "audit.jsonl"
        prev_hash = "genesis"
        seq = 1
        if path.exists() and path.stat().st_size:
            last = path.read_text(encoding="utf-8").strip().splitlines()[-1]
            try:
                last_entry = json.loads(last)
                prev_hash = last_entry.get("hash", "genesis")
                seq = int(last_entry.get("seq", 0)) + 1
            except json.JSONDecodeError:
                prev_hash = "corrupt"
        entry = {
            "seq": seq,
            "at": utc_now(),
            "event": event,
            "payload": jsonable(payload),
            "prev_hash": prev_hash,
        }
        entry["hash"] = hashlib.sha256(
            json.dumps(entry, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def read_audit(self, limit: int = 100) -> list[dict[str, Any]]:
        path = self.root / "audit" / "audit.jsonl"
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        entries = [json.loads(line) for line in lines if line.strip()]
        return entries[-limit:]

    def verify_audit(self) -> tuple[bool, str]:
        path = self.root / "audit" / "audit.jsonl"
        if not path.exists():
            return True, "empty"
        prev = "genesis"
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            entry = json.loads(line)
            claimed = entry.pop("hash", None)
            actual = hashlib.sha256(
                json.dumps(entry, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            if entry.get("seq") != i or entry.get("prev_hash") != prev or claimed != actual:
                return False, f"audit chain broken at line {i}"
            prev = claimed
        return True, "ok"

    # -------------------------------------------------------------- conflicts
    def save_conflict(self, conflict: Mapping[str, Any]) -> str:
        conflict_id = conflict.get("conflict_id") or f"conflict_{int(time.time() * 1000)}"
        payload = dict(conflict)
        payload["conflict_id"] = conflict_id
        payload["created_at"] = utc_now()
        _atomic_write(
            self.root / "conflicts" / f"{conflict_id}.json",
            json.dumps(jsonable(payload), ensure_ascii=False, indent=2),
        )
        return conflict_id

    def list_conflicts(self) -> list[dict[str, Any]]:
        result = []
        for path in sorted((self.root / "conflicts").glob("*.json")):
            try:
                result.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return result

    # ------------------------------------------------------------------ diff
    def diff(self, version_a: str, version_b: str) -> dict[str, Any]:
        a = self.load_version(version_a).rule_map()
        b = self.load_version(version_b).rule_map()
        added = sorted(set(b) - set(a))
        removed = sorted(set(a) - set(b))
        changed = []
        for rule_id in sorted(set(a) & set(b)):
            if a[rule_id].checksum != b[rule_id].checksum:
                changed.append(
                    {
                        "rule_id": rule_id,
                        "from_status": a[rule_id].status,
                        "to_status": b[rule_id].status,
                        "from_checksum": a[rule_id].checksum,
                        "to_checksum": b[rule_id].checksum,
                    }
                )
        return {
            "from": version_a,
            "to": version_b,
            "added": added,
            "removed": removed,
            "changed": changed,
            "counts": {"added": len(added), "removed": len(removed), "changed": len(changed)},
        }

    def copy_to(self, target: str | Path) -> None:
        target = Path(target)
        if target.exists():
            raise RuleStoreError(f"target already exists: {target}")
        shutil.copytree(self.root, target)
