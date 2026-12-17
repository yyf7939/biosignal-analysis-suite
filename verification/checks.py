"""Check recording and result aggregation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .common import jsonable

LEVEL_NAMES = {
    1: "L1 evidence and provenance",
    2: "L2 independent numerical recomputation",
    3: "L3 representative small-case pipeline",
}


@dataclass
class Check:
    check_id: str
    level: int
    dataset: str
    title: str
    status: str
    severity: str = "info"
    expected: Any = None
    actual: Any = None
    tolerance: Any = None
    message: str = ""
    evidence: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(
            {
                "check_id": self.check_id,
                "level": self.level,
                "level_name": LEVEL_NAMES.get(self.level, str(self.level)),
                "dataset": self.dataset,
                "title": self.title,
                "status": self.status,
                "severity": self.severity,
                "expected": self.expected,
                "actual": self.actual,
                "tolerance": self.tolerance,
                "message": self.message,
                "evidence": self.evidence,
                "metrics": self.metrics,
            }
        )


class Recorder:
    def __init__(self) -> None:
        self.checks: list[Check] = []
        self.started_at = datetime.now(timezone.utc)

    def add(
        self,
        check_id: str,
        level: int,
        dataset: str,
        title: str,
        status: str,
        *,
        severity: str = "info",
        expected: Any = None,
        actual: Any = None,
        tolerance: Any = None,
        message: str = "",
        evidence: list[str] | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> Check:
        if status not in {"pass", "warn", "fail", "skip", "missing"}:
            raise ValueError(f"invalid check status: {status}")
        check = Check(
            check_id=check_id,
            level=level,
            dataset=dataset,
            title=title,
            status=status,
            severity=severity,
            expected=expected,
            actual=actual,
            tolerance=tolerance,
            message=message,
            evidence=evidence or [],
            metrics=metrics or {},
        )
        self.checks.append(check)
        return check

    def passed(self, check_id: str, level: int, dataset: str, title: str, **kwargs: Any) -> Check:
        return self.add(check_id, level, dataset, title, "pass", **kwargs)

    def warn(self, check_id: str, level: int, dataset: str, title: str, **kwargs: Any) -> Check:
        kwargs.setdefault("severity", "medium")
        return self.add(check_id, level, dataset, title, "warn", **kwargs)

    def failed(self, check_id: str, level: int, dataset: str, title: str, **kwargs: Any) -> Check:
        kwargs.setdefault("severity", "high")
        return self.add(check_id, level, dataset, title, "fail", **kwargs)

    def skipped(self, check_id: str, level: int, dataset: str, title: str, **kwargs: Any) -> Check:
        return self.add(check_id, level, dataset, title, "skip", **kwargs)

    def missing(self, check_id: str, level: int, dataset: str, title: str, **kwargs: Any) -> Check:
        kwargs.setdefault("severity", "high")
        return self.add(check_id, level, dataset, title, "missing", **kwargs)

    def counts(self) -> dict[str, int]:
        counts = {"pass": 0, "warn": 0, "fail": 0, "skip": 0, "missing": 0}
        for check in self.checks:
            counts[check.status] += 1
        counts["total"] = len(self.checks)
        return counts

    def overall(self, strict: bool = False) -> str:
        counts = self.counts()
        if counts["fail"] or (strict and counts["warn"]):
            return "fail"
        if counts["missing"] or (strict and counts["skip"]):
            return "incomplete"
        if counts["warn"]:
            return "pass_with_findings"
        if counts["skip"]:
            return "pass_with_skips"
        return "pass"

    def by_level(self) -> dict[str, dict[str, int]]:
        result: dict[str, dict[str, int]] = {}
        for check in self.checks:
            key = str(check.level)
            bucket = result.setdefault(key, {"pass": 0, "warn": 0, "fail": 0, "skip": 0, "missing": 0})
            bucket[check.status] += 1
        return result

    @property
    def finished_at(self) -> datetime:
        return datetime.now(timezone.utc)

