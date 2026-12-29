"""Read a trusted source tree, wheel or source ZIP as data. Never import it."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, BadZipFile

from ..contracts import checksum


# Must mirror reproduction.execution_identity, including non-Python resources.
_SUFFIXES = {".py", ".css", ".svg", ".yaml", ".json"}


def _directory(path):
    root = path if (path / "__init__.py").is_file() else path / "biosig"
    if not (root / "__init__.py").is_file():
        raise ValueError("源码目录须包含 biosig/__init__.py")
    files = {}
    for file in root.rglob("*"):
        if file.is_symlink() or not file.resolve().is_relative_to(root.resolve()):
            raise ValueError("源码目录不可包含链接或外部文件")
        if file.suffix in _SUFFIXES and file.is_file():
            files[file.relative_to(root).as_posix()] = file.read_bytes()
    return files


def _zip(path):
    try:
        with ZipFile(path) as archive:
            members = [(PurePosixPath(i.filename.replace(chr(92), "/")), i)
                       for i in archive.infolist() if not i.is_dir()]
            roots = {p.parent for p, _ in members if p.parts[-2:] == ("biosig", "__init__.py")}
            if len(roots) != 1:
                raise ValueError("归档需要唯一的 biosig 源码目录")
            root = roots.pop()
            files = {}
            size = 0
            for p, info in members:
                if not p.is_relative_to(root) or p.suffix not in _SUFFIXES:
                    continue
                name = p.relative_to(root).as_posix()
                size += info.file_size
                if (p.is_absolute() or ".." in p.parts or name in files or size > 256 * 1024**2
                        or info.flag_bits & 1 or info.external_attr >> 28 == 10):
                    raise ValueError("归档含重复、链接、加密、异常路径或过大源码")
                files[name] = archive.read(info)
            return files
    except BadZipFile as exc:
        raise ValueError("历史源码应为目录、源码 ZIP 或 wheel") from exc


def read_source(state: dict, path: Path | None) -> dict[str, str]:
    """Return exactly the immutable bytes checked, decoded only after verification."""
    root = path if path is not None else Path(__file__).resolve().parents[1]
    files = _directory(root) if root.is_dir() else _zip(root)
    expected = state["execution"]["package_sha256"]
    actual = checksum({name: sha256(data).hexdigest() for name, data in files.items()})
    if actual != expected:
        raise ValueError(f"源码与历史运行不符。需要 {expected}，实际 {actual}。"
                         "请通过 --source 指定相符的本地源码目录、源码 ZIP 或 wheel")
    return {name: data.decode("utf-8-sig") for name, data in files.items() if name.endswith(".py")}
