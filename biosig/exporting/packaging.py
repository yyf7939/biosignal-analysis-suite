"""Resolve local dependency metadata without pip, network access or importing wheels."""
from __future__ import annotations

import hashlib
import platform
import shutil
from collections import defaultdict
from dataclasses import dataclass
from email.message import Message
from email.parser import BytesParser
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import parse_tag, sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version


@dataclass(frozen=True)
class _Distribution:
    name: str
    version: Version
    requires: tuple[Requirement, ...]
    license: str
    wheel: Path | None = None


def _name(value: str) -> str:
    name = canonicalize_name(value, validate=True)
    return {"sklearn": "scikit-learn", "yaml": "pyyaml", "pil": "pillow"}.get(name, name)


def _pins(state: dict, direct: set[str]) -> tuple[dict, dict]:
    runtime = state["provenance"]["runtime"]
    versions, sources = {}, {}
    for label, packages in (("provenance.runtime", runtime["packages"]),
                            ("execution.additional_packages", state["execution"].get("additional_packages", {}))):
        for raw, value in packages.items():
            name = _name(raw)
            if value in (None, "", "unknown", "not installed"):
                continue
            version = Version(value)
            if name in versions and versions[name] != version:
                raise ValueError(f"{name} 的历史版本不一致")
            versions[name], sources[name] = version, label
    missing = direct - versions.keys()
    if missing:
        raise ValueError("历史记录缺少直接依赖版本，无法固化 " + ", ".join(sorted(missing)))
    return versions, sources


def _license(info: Message) -> str:
    expression = info.get("License-Expression")
    if expression:
        return str(expression).strip()
    labels = [str(c).split(" :: ")[-1] for c in info.get_all("Classifier", [])
              if str(c).startswith("License :: ")]
    if labels:
        return ", ".join(labels)
    text = str(info.get("License", "")).strip()
    if text and text.upper() != "UNKNOWN":
        return text.splitlines()[0][:160]
    return "见发行包内的许可文件" if info.get("License-File") else ""


def _distribution(name: str, version: Version, info: Message, wheel: Path | None) -> _Distribution:
    if _name(str(info.get("Name", ""))) != name or Version(str(info.get("Version", ""))) != version:
        raise ValueError(f"{name} 的发行名称或版本与元数据不符")
    spec = SpecifierSet(str(info.get("Requires-Python", "")))
    if not spec.contains(platform.python_version(), prereleases=True):
        raise ValueError(f"{name}=={version} 需要 Python {spec}")
    requires = tuple(Requirement(str(raw)) for raw in info.get_all("Requires-Dist", []))
    return _Distribution(name, version, requires, _license(info), wheel)


def _index(folder: Path | None, tags: dict) -> dict:
    index = defaultdict(list)
    if folder is None:
        return index
    if not folder.is_dir():
        raise ValueError("本地 wheel 目录不存在")
    root = folder.resolve(strict=True)
    for path in sorted(root.glob("*.whl")):
        try:
            name, version, _, declared = parse_wheel_filename(path.name)
        except ValueError:
            continue
        supported = tags.keys() & declared
        if supported and path.is_file() and not path.is_symlink() and path.resolve().parent == root:
            index[name].append((version, min(tags[t] for t in supported), path))
    return index


def _wheel(name: str, version: Version, path: Path, offline: bool) -> _Distribution:
    with ZipFile(path) as archive:
        entries = archive.namelist()
        metadata_files = [n for n in entries if n.count("/") == 1 and n.endswith(".dist-info/METADATA")]
        if len(metadata_files) != 1:
            raise ValueError("wheel 缺少唯一的 METADATA")
        prefix = metadata_files[0].removesuffix("METADATA")

        def headers(filename):
            key = prefix + filename
            if entries.count(key) != 1 or archive.getinfo(key).file_size > 8 * 1024 * 1024:
                raise ValueError(f"wheel 的 {filename} 缺失、重复或过大")
            return BytesParser().parsebytes(archive.read(key), headersonly=True)

        info, wheel = headers("METADATA"), headers("WHEEL")
        tags = {t for tag in wheel.get_all("Tag", []) for t in parse_tag(str(tag))}
        if tags != parse_wheel_filename(path.name)[3]:
            raise ValueError("wheel 平台标签与文件名不一致")
        dist = _distribution(name, version, info, path)
        if offline:
            for item in info.get_all("License-File", []):
                if not any(prefix + folder + str(item) in entries for folder in ("licenses/", "")):
                    raise ValueError("wheel 未包含声明的许可文件")
            if not dist.license:
                raise ValueError("wheel 缺少许可声明，请核对再分发条件")
        return dist


def _resolve(direct: set[str], pins: dict, index: dict, offline: bool) -> dict[str, _Distribution]:
    """Follow active markers and extras, backtracking only over local candidates."""
    read_wheel = lru_cache(maxsize=None)(_wheel)

    def candidates(name, spec, errors):
        def acceptable(version):
            return (name not in pins or pins[name] == version) and spec.contains(version, prereleases=True)

        if not offline:
            try:
                info = metadata.distribution(name).metadata
                version = Version(str(info.get("Version", "")))
                if acceptable(version):
                    yield _distribution(name, version, info, None)
            except metadata.PackageNotFoundError:
                pass
            except (OSError, ValueError) as exc:
                errors.append(f"{name} 已安装元数据不可用，{exc}")
        for version, _, path in sorted(index.get(name, ()), key=lambda item: (item[0], -item[1]), reverse=True):
            if not acceptable(version):
                continue
            try:
                yield read_wheel(name, version, path, offline)
            except (OSError, ValueError, BadZipFile, KeyError, RuntimeError) as exc:
                errors.append(f"{path.name} 不可用，{exc}")

    def solve(pending, chosen, expanded):
        while pending:
            req = pending.pop()
            name = _name(req.name)
            if req.url:
                raise ValueError(f"{name} 引用了外部地址，无法生成独立版本锁")
            if name not in chosen:
                errors = []
                for candidate in candidates(name, req.specifier, errors):
                    try:
                        return solve([*pending, req], {**chosen, name: candidate}, expanded.copy())
                    except ValueError as exc:
                        errors.append(str(exc))
                if errors:
                    raise ValueError("；".join(dict.fromkeys(errors)))
                pin = f"=={pins[name]}" if name in pins else ""
                source = "本地 wheel 目录" if offline else "已安装环境和本地 wheel 目录"
                raise ValueError(f"{source} 缺少兼容的 {name}{pin}（要求 {req.specifier or '任意版本'}）")
            dist = chosen[name]
            if not req.specifier.contains(dist.version, prereleases=True):
                raise ValueError(f"{name}=={dist.version} 不满足依赖约束 {req.specifier}")
            for extra in ["", *sorted(req.extras)]:
                if (name, extra) in expanded:
                    continue
                expanded.add((name, extra))
                for dependency in dist.requires:
                    if not dependency.marker or dependency.marker.evaluate({"extra": extra}):
                        pending.append(dependency)
        return chosen

    return solve([Requirement(n) for n in sorted(direct, reverse=True)], {}, set())


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_dependencies(state: dict, packages: set[str], *, offline: bool,
                         wheelhouse: Path | None = None) -> dict:
    """Resolve for the current interpreter, using only local metadata and trusted wheels."""
    if offline and wheelhouse is None:
        raise ValueError("离线包需要用 --wheelhouse 指定可信的本地 wheel 目录")
    try:
        direct = {_name(n) for n in packages}
        pins, origins = _pins(state, direct)
        tags = {tag: rank for rank, tag in enumerate(sys_tags())}
        chosen = _resolve(direct, pins, _index(wheelhouse, tags), offline)
        entries, files = [], {}
        for name, dist in sorted(chosen.items()):
            origin = "local-wheel" if dist.wheel else "installed"
            row = {
                "name": name, "version": str(dist.version), "direct": name in direct,
                "version_source": origins.get(name, origin), "metadata_source": origin,
                "license": dist.license or "未声明",
            }
            if offline:
                if dist.wheel is None:
                    raise ValueError(f"{name} 缺少离线安装文件")
                row.update(wheel=dist.wheel.name, sha256=_digest(dist.wheel))
                files[name] = dist.wheel
            entries.append(row)
        target = {
            "python": platform.python_version(), "implementation": platform.python_implementation(),
            "system": platform.system(), "machine": platform.machine(), "tag": str(next(iter(tags))),
            "historical_python": state["provenance"]["runtime"].get("python"),
        }
        return {"offline": offline, "target": target, "packages": entries, "_files": files}
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError(f"依赖记录或本地安装文件不可用，{exc}") from exc


def describe_dependencies(resolution: dict) -> dict:
    """Expose only portable metadata. Private wheel locations stay in memory."""
    return {key: resolution[key] for key in ("offline", "target", "packages")}


def write_dependencies(dest: Path, resolution: dict) -> None:
    """Write into the caller's new staging directory, never the source run."""
    target = resolution["target"]
    offline = resolution["offline"]
    lines = [f"# {target['implementation']} {target['python']}  {target['tag']}"]
    notices = [
        "# 第三方 Python 依赖", "",
        "许可说明来自发行包元数据。分发前请核对各依赖的完整许可及归属要求。", "",
    ]
    try:
        if offline:
            (dest / "wheelhouse").mkdir()
            lines.extend(["--no-index", "--only-binary :all:"])
            notices.extend(["离线安装文件保持原样，许可文件随各自的 wheel 一并提供。", ""])
        for row in resolution["packages"]:
            name = row["name"]
            pin = f"{name}=={row['version']}"
            license_text = " ".join(row["license"].split()).replace("\x60", "'")
            notices.append(f"- {pin} · 许可声明 \x60{license_text}\x60")
            if offline:
                path = resolution["_files"][name]
                if path.is_symlink() or path.name != row["wheel"]:
                    raise ValueError(f"{name} 的 wheel 路径发生变化")
                copied = dest / "wheelhouse" / path.name
                with path.open("rb") as source, copied.open("xb") as output:
                    shutil.copyfileobj(source, output)
                if _digest(copied) != row["sha256"]:
                    raise ValueError(f"{name} 的 wheel 摘要发生变化，请核对文件")
                pin += " --hash=sha256:" + row["sha256"]
            lines.append(pin)
        for filename, content in (("requirements.lock", lines), ("THIRD_PARTY_NOTICES.md", notices)):
            with (dest / filename).open("x", encoding="utf-8", newline="\n") as stream:
                stream.write("\n".join(content) + "\n")
    except OSError as exc:
        raise ValueError(f"无法写入依赖文件，{exc}") from exc
