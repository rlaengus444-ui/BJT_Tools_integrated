"""Load selected production definitions without bootstrapping the GUI app."""

import ast
import base64
import zlib
from pathlib import Path


def model_source_files(source_path):
    """Resolve a current model package or the original standalone source."""
    source = Path(source_path)
    if b"from bjt_model import" not in source.read_bytes():
        return []
    for parent in (source.parent, source.parent.parent):
        package = parent / "bjt_model"
        if (package / "stl.py").is_file():
            return sorted(package.glob("*.py"))
    raise FileNotFoundError(f"Missing bjt_model package for {source}")


def stl_source(source_path):
    return next((path for path in model_source_files(source_path) if path.name == "stl.py"), Path(source_path))


def load_stl_definitions(source_path, names, namespace=None):
    source = stl_source(source_path)
    if source == Path(source_path):
        return load_definitions(source, names, namespace)
    context = dict(namespace or {}, __file__=str(source))
    common_names = [name for name in names if name in ("CancelledError", "check_cancel")]
    if common_names:
        context = load_definitions(source.with_name("common.py"), common_names, context)
    if "recon_core" in context:
        context["check_writer_cancel"] = context["recon_core"].check_cancel
    return load_definitions(source, [name for name in names if name not in common_names], context)


def load_stl_writer(source_path, namespace=None):
    source = stl_source(source_path)
    if source == Path(source_path):
        return load_embedded_definitions(source, "_RECON_CORE_B64",
                                         ["CancelledError", "check_cancel", "BinarySTLWriter"], namespace)
    core = load_definitions(source, ["CancelledError", "check_writer_cancel", "BinarySTLWriter"], namespace)
    core["check_cancel"] = core["check_writer_cancel"]
    return core


def load_definitions(source_path, names, namespace=None):
    """Execute selected top-level definitions/assignments in a supplied namespace.

    Dependencies must be supplied by the caller; definitions execute in source order.
    Numba decorators are removed so kernels can run without Numba.
    """
    source_path = Path(source_path)
    return _load_source(source_path.read_text(encoding="utf-8"), str(source_path), names, namespace)


def load_embedded_definitions(source_path, encoded_name, names, namespace=None):
    """Decode a literal base64/zlib embedded source and load selected definitions."""
    source_path = Path(source_path)
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == encoded_name for t in node.targets):
            encoded = ast.literal_eval(node.value)
            source = zlib.decompress(base64.b64decode(encoded)).decode("utf-8")
            return _load_source(source, f"{source_path}:{encoded_name}", names, namespace)
    raise ValueError(f"Embedded source not found: {encoded_name}")


def _load_source(source, filename, names, namespace):
    tree = ast.parse(source, filename=filename)
    requested = set(names)
    found = set()
    selected = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            declared = {node.name}
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            declared = {target.id for target in targets if isinstance(target, ast.Name)}
        else:
            continue
        if declared & requested:
            selected.append(node)
            found.update(declared & requested)
    if requested - found:
        raise ValueError(f"Definitions not found: {sorted(requested - found)}")

    class StripNumbaDecorators(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            def is_numba(decorator):
                target = decorator.func if isinstance(decorator, ast.Call) else decorator
                return (isinstance(target, ast.Name) and target.id in {"jit", "njit"}) or (
                    isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                    and target.value.id == "numba" and target.attr in {"jit", "njit"})
            node.decorator_list = [d for d in node.decorator_list if not is_numba(d)]
            return self.generic_visit(node)

        visit_AsyncFunctionDef = visit_FunctionDef

    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *selected], type_ignores=[])
    module = ast.fix_missing_locations(StripNumbaDecorators().visit(module))
    result = dict(namespace or {})
    exec(compile(module, filename, "exec"), result)
    return result
