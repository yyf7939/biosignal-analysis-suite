"""Extract the selected definitions from verified Python sources without importing them.

The packaged modules keep their relative imports. Only builtin capability classes
are entry points. The original registry, planner and report pipeline are not used.
"""
from __future__ import annotations

import ast
from collections import defaultdict, deque
from pathlib import Path
import sys

from ..fnirs_options import GROUP, SPACE

_DISTRIBUTIONS = {"scipy": "scipy", "numpy": "numpy", "sklearn": "scikit-learn",
                  "h5py": "h5py", "matplotlib": "matplotlib", "yaml": "PyYAML",
                  "PIL": "pillow", "mne": "mne", "joblib": "joblib"}
_SKIP_MODULES = {"registry", "orchestrator", "planner", "cli", "rules", "exporting"}
_NETWORK_CLEAN = {"short", "physio", "tddr", "wavelet", "spline"}


def _backend(name):
    if name in GROUP:
        return "fnirs_group"
    if name in SPACE:
        return "fnirs_space"
    if name in ("block", "glm"):
        return "fnirs_task"
    return "fnirs_network"


def _registration(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "register":
        if len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
            return node.args[0].value
    return None


class _Specialize(ast.NodeTransformer):
    """Remove only branches whose condition is fixed for every call in this export."""

    def __init__(self, methods, metrics, optical):
        self.methods = methods
        self.metrics = metrics
        self.optical = optical

    def _fixed(self, test):
        value = ast.unparse(test)
        if value == 'signal.modality == \'FNIRS\'' and not self.optical:
            return False
        if self.metrics and isinstance(test, ast.BinOp) and isinstance(test.op, ast.BitAnd):
            if isinstance(test.left, ast.Name) and test.left.id == "selected" and isinstance(test.right, ast.Set):
                return bool(self.metrics & ast.literal_eval(test.right))
        if not isinstance(test, ast.Compare) or len(test.ops) != 1:
            return None
        op, rhs = test.ops[0], test.comparators[0]
        if (self.metrics and isinstance(test.left, ast.Constant) and isinstance(op, ast.In)
                and isinstance(rhs, ast.Name) and rhs.id == "selected"):
            return test.left.value in self.metrics
        if not self.methods or not isinstance(test.left, ast.Name) or test.left.id != "method":
            return None
        if isinstance(op, ast.Eq) and isinstance(rhs, ast.Constant):
            choices = {rhs.value}
        elif isinstance(op, ast.In) and isinstance(rhs, (ast.Tuple, ast.Set, ast.List)):
            choices = set(ast.literal_eval(rhs))
        elif isinstance(op, ast.In) and isinstance(rhs, ast.Name) and rhs.id == "_CLEAN":
            choices = _NETWORK_CLEAN
        else:
            return None
        if not self.methods & choices:
            return False
        return True if self.methods <= choices else None

    def visit_If(self, node):
        known = self._fixed(node.test)
        self.generic_visit(node)
        if known is None:
            return node
        return node.body if known else node.orelse or [ast.Pass()]

    def visit_IfExp(self, node):
        known = self._fixed(node.test)
        self.generic_visit(node)
        if known is None:
            return node
        return node.body if known else node.orelse


class _RuntimeOptions(_Specialize):
    """Drop template branches for disabled readers and presentation features."""

    def __init__(self, optical, pipeline):
        super().__init__(set(), set(), optical)
        self.flags = pipeline

    def _fixed(self, test):
        if isinstance(test, ast.Name) and test.id == "optical" and not self.optical:
            return False
        if isinstance(test, ast.BoolOp):
            values = [self._fixed(v) for v in test.values]
            if isinstance(test.op, ast.And) and False in values:
                return False
            if None not in values:
                return all(values) if isinstance(test.op, ast.And) else any(values)
        if (isinstance(test, ast.Call) and ast.unparse(test.func) == "pipeline.get"
                and len(test.args) == 1 and isinstance(test.args[0], ast.Constant)
                and test.args[0].value in ("figures", "report")):
            return self.flags[test.args[0].value]
        return None


class _ExcludeTraining(ast.NodeTransformer):
    def visit_Expr(self, node):
        call = node.value
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "_predict":
            return ast.parse('raise ValueError("固定包不支持重新训练")').body[0]
        return node


def _defined(node):
    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return {node.name}
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return {n.id for target in targets for n in ast.walk(target)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    return set()


def _alias(item):
    return item.asname or item.name.split(".")[0]


def _slice(tree, wanted):
    """Follow global references, preserving definition order and local imports."""
    defs = {symbol: node for node in tree.body for symbol in _defined(node)}
    needed, included = set(wanted), set()
    pending = list(needed)
    while pending:
        node = defs.get(pending.pop())
        if node is None or node in included:
            continue
        included.add(node)
        for ref in ast.walk(node):
            if isinstance(ref, ast.Name) and isinstance(ref.ctx, ast.Load) and ref.id not in needed:
                pending.append(ref.id)
                needed.add(ref.id)
    body = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
            names = [item for item in node.names if future or _alias(item) in needed]
            if names:
                if isinstance(node, ast.Import):
                    body.append(ast.Import(names=names))
                else:
                    body.append(ast.ImportFrom(module=node.module, names=names, level=node.level))
        elif node in included:
            body.append(node)
    missing = wanted - defs.keys()
    if missing:
        raise ValueError(f"缺失历史定义 {sorted(missing)}")
    return ast.Module(body=body, type_ignores=[])


def _inspect_imports(tree, path, packages):
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            if (not node.module or node.level > len(path.split("/"))
                    or node.module.split(".")[0] in _SKIP_MODULES):
                raise ValueError(f"无法隔离 {path} 的导入 {ast.unparse(node)}")
            parts = path.split("/")[:-node.level] + node.module.split(".")
            yield "/".join(parts) + ".py", {item.name for item in node.names}
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [item.name for item in node.names] if isinstance(node, ast.Import) else [node.module]
            for name in names:
                root = name.split(".")[0]
                if root in _DISTRIBUTIONS:
                    packages.add(_DISTRIBUTIONS[root])
                elif root != "__future__" and root not in sys.stdlib_module_names:
                    raise ValueError(f"未登记的第三方依赖 {name}，来源 {path}")


def _entry_points(sources, requested):
    index = {}
    for path, text in sorted(sources.items()):
        if not path.startswith("capabilities/") or "@register(" not in text:
            continue
        for node in ast.parse(text, filename=path).body:
            if isinstance(node, ast.ClassDef):
                for deco in node.decorator_list:
                    key = _registration(deco)
                    if key in requested:
                        if key in index:
                            raise ValueError(f"历史能力重复注册 {key}")
                        index[key] = (path, node.name)
    return index


def collect(sources: dict[str, str], pipeline: dict, config: dict):
    """Return package-relative text files and direct distribution names."""
    steps = pipeline["steps"]
    caps = {step["capability"] for step in steps}
    optical = any(row["modality"] == "FNIRS" for row in pipeline["sources"])
    index = _entry_points(sources, caps)
    backends = defaultdict(set)
    # Shared classes must not infer one record's fixed switches from another.
    settings = {frozenset(config[s["step_id"]].get("metrics", [])) for s in steps
                if s["capability"] == "feature.emg_basic"}
    metrics = set(next(iter(settings))) if len(settings) == 1 else set()
    consumers = {ref for step in steps for ref in step["inputs"].values()}
    eeg_sets = {frozenset(row["metric"] for row in pipeline["outputs"] if row["step"] == s["step_id"])
                for s in steps if s["capability"] == "feature.eeg_basic"}
    eeg = next(iter(eeg_sets)) if len(eeg_sets) == 1 else None
    if any(s["capability"] == "feature.eeg_basic" and s["step_id"] + ".features" in consumers
           for s in steps):
        eeg = None
    wanted = defaultdict(set)
    wanted["ingest.py"].add("_events_from_payload")
    wanted["contracts.py"].update({"Signal", "SignalRecord", "Event", "AnalysisRequest",
                                   "RunContext", "SkipStep", "jsonable", "checksum"})
    if optical:
        wanted["fnirs_io.py"].update({"load_optical_file", "load_fnirs_npz", "normalize_fnirs_signal"})

    bindings, instances = [], []
    for key in sorted(caps):
        if key.startswith("fnirs."):
            method = key.split(".", 1)[1]
            backends[_backend(method)].add(method)
            path, symbol = "capabilities/fnirs_advanced.py", "OpticalMethod"
            args = repr(method)
        elif key in index:
            (path, symbol), args = index[key], ""
        else:
            raise ValueError(f"缺少原始能力适配 {key}")
        wanted[path].add(symbol)
        alias = f"_C{len(instances)}"
        bindings.append(f"from .{path[:-3].replace('/', '.')} import {symbol} as {alias}")
        instances.append(f"    {key!r}: {alias}({args}),")
    for module in backends:
        wanted[f"capabilities/{module}.py"].add("analyze")
    bindings += ["", "_STEPS = {", *instances, "}", "", "def get_capability(name):",
                 "    return _STEPS[name]", ""]
    files = {"bindings.py": "\n".join(bindings), "capabilities/__init__.py": ""}
    packages = {"numpy"}
    templates = Path(__file__).with_name("runtime")
    for path in ("__init__.py", "inputs.py", "outputs.py", "presentation.py"):
        if path == "presentation.py" and not (pipeline["report"] or pipeline["figures"]):
            continue
        tree = ast.parse((templates / path).read_text(encoding="utf-8-sig"), filename=path)
        _RuntimeOptions(optical, pipeline).visit(tree)
        if path == "presentation.py":
            tree = _slice(tree, {"render"})
        files[path] = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
        for target, names in _inspect_imports(tree, path, packages):
            if target not in {"bindings.py", "inputs.py", "outputs.py", "presentation.py"}:
                wanted[target].update(names)

    pending = deque(wanted)
    while pending:
        path = pending.popleft()
        if path not in sources:
            raise ValueError(f"历史源码缺失 {path}")
        tree = ast.parse(sources[path], filename=path)
        if path == "capabilities/fnirs_advanced.py":
            lines = ["def _backend(method):"]
            for module, methods in sorted(backends.items()):
                lines += [f"    if method in {sorted(methods)!r}:",
                          f"        from .{module} import analyze",
                          "        return analyze"]
            lines.append("    raise ValueError(method)")
            tree.body = [n for n in tree.body if getattr(n, "name", None) != "_backend"]
            tree.body.extend(ast.parse("\n".join(lines)).body)
            # Static backend dispatch has the same analyze signature as the source module.
            for n in ast.walk(tree):
                if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "analyze"
                        and ast.unparse(n.func.value) == "_backend(method)"):
                    n.func = n.func.value
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                node.decorator_list = [d for d in node.decorator_list if not _registration(d)]
        methods = set(backends.get(Path(path).stem, ()))
        if path == "capabilities/fnirs_task.py" and "activation" in backends.get("fnirs_space", ()):
            methods.add("block")  # activation validates its windows with validate("block", ...)
        if path == "capabilities/features.py" and metrics:
            for n in tree.body:
                if isinstance(n, ast.ClassDef) and n.name == "EMGBasic":
                    _Specialize(set(), metrics, optical).visit(n)
        if path == "capabilities/features.py" and eeg and None not in eeg:
            for n in tree.body:
                if isinstance(n, ast.ClassDef) and n.name == "EEGBasic":
                    for call in ast.walk(n):
                        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                                and call.func.id == "_continuous_features" and len(call.args) == 3
                                and isinstance(call.args[2], ast.Dict)):
                            values = call.args[2]
                            subset = [(k, v) for k, v in zip(values.keys, values.values)
                                      if isinstance(k, ast.Constant) and k.value in eeg]
                            if len(subset) != len(eeg):
                                raise ValueError("历史脑电指标无法单独提取")
                            values.keys, values.values = map(list, zip(*subset))
        if methods or path == "capabilities/qc.py":
            _Specialize(methods, set(), optical).visit(tree)
        if path == "capabilities/fnirs_group.py":
            _ExcludeTraining().visit(tree)
        selected = _slice(tree, wanted[path])
        for target, names in _inspect_imports(selected, path, packages):
            if not names <= wanted[target]:
                wanted[target].update(names)
                pending.append(target)
        files[path] = ast.unparse(ast.fix_missing_locations(selected)) + "\n"
    for path, text in files.items():
        for target, names in _inspect_imports(ast.parse(text, filename=path), path, packages):
            if target not in files:
                raise ValueError(f"独立源码缺少 {path} 所需模块 {target}")
    return files, packages
