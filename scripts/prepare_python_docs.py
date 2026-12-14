#!/usr/bin/env python3
"""Prepare the static Python package stubs and Zensical reference pages for mkdocstrings.

    scripts/prepare_python_docs.py BUILD_PYTHON_DIR STUB_OUTPUT_DIR [DOCS_REF_DIR]

Reads the nanobind-generated `.pyi` stubs from `BUILD_PYTHON_DIR/articulus`
(`_core/__init__.pyi`, `_core/batch.pyi`, `_core/manifold.pyi`, plus optional `_viz.pyi` and
`_cuda.pyi`) together with `python/articulus/torch/`:

1. Writes a clean, binary-free `STUB_OUTPUT_DIR/articulus/` package whose modules match the public
   import paths (`articulus`, `articulus.batch`, `articulus.manifold`, `articulus.torch`, and
   `articulus.viz` / `articulus.cuda` only when built).
2. Writes `DOCS_REF_DIR/` (default: `docs/reference/python`) containing `index.md`, `SUMMARY.md`
   (for Zensical's built-in `literate-nav`), and one page per available module. Optional modules
   that were not built are omitted completely rather than shown as empty pages.
"""

from __future__ import annotations

import ast
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _clean_text(text: str) -> str:
    text = text.replace("from articulus._core import batch as batch, manifold as manifold\n", "")
    text = text.replace("import articulus._core\n", "import articulus\n")
    text = text.replace("articulus._core.", "articulus.")
    return text


class _SimplifyAnnotations(ast.NodeTransformer):
    """Unwrap nanobind's `Annotated[NDArray[numpy.float64], dict(...)]` to `NDArray[float64]`."""

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        self.generic_visit(node)
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == "Annotated"
            and isinstance(node.slice, ast.Tuple)
            and node.slice.elts
        ):
            return node.slice.elts[0]
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id == "numpy":
            return ast.copy_location(ast.Name(id=node.attr, ctx=node.ctx), node)
        return node


def _param_key(fn: ast.FunctionDef) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    return (
        tuple(a.arg for a in fn.args.posonlyargs),
        tuple(a.arg for a in fn.args.args),
        tuple(a.arg for a in fn.args.kwonlyargs),
    )


def _is_overload(node: ast.stmt) -> bool:
    if not isinstance(node, ast.FunctionDef):
        return False
    return any(
        (isinstance(d, ast.Name) and d.id == "overload")
        or (isinstance(d, ast.Attribute) and d.attr == "overload")
        for d in node.decorator_list
    )


def _strip_overload_decorator(fn: ast.FunctionDef) -> ast.FunctionDef:
    fn.decorator_list = [
        d for d in fn.decorator_list
        if not (
            (isinstance(d, ast.Name) and d.id == "overload")
            or (isinstance(d, ast.Attribute) and d.attr == "overload")
        )
    ]
    return fn


def _set_docstring(fn: ast.FunctionDef, doc: str | None) -> None:
    if doc:
        fn.body = [ast.Expr(value=ast.Constant(value=doc))]
    else:
        fn.body = [ast.Expr(value=ast.Constant(value=Ellipsis))]


def _normalize_body(stmts: list[ast.stmt]) -> list[ast.stmt]:
    """Collapse float64/float32 `@overload` twins and ensure every overloaded symbol has a
    concrete `def` that Griffe exposes in `members`."""
    processed: list[ast.stmt] = []
    for stmt in stmts:
        if isinstance(stmt, ast.ClassDef):
            stmt.body = _normalize_body(stmt.body)
        processed.append(stmt)

    overloads_by_name: dict[str, list[ast.FunctionDef]] = {}
    has_concrete: set[str] = set()
    for stmt in processed:
        if isinstance(stmt, ast.FunctionDef):
            if _is_overload(stmt):
                overloads_by_name.setdefault(stmt.name, []).append(stmt)
            else:
                has_concrete.add(stmt.name)

    emitted_overload_names: set[str] = set()
    out: list[ast.stmt] = []
    for stmt in processed:
        if isinstance(stmt, ast.FunctionDef) and _is_overload(stmt):
            name = stmt.name
            if name in emitted_overload_names:
                continue
            emitted_overload_names.add(name)

            group = overloads_by_name[name]
            dedup: list[tuple[tuple, ast.FunctionDef, str | None]] = []
            index_by_key: dict[tuple, int] = {}
            for fn in group:
                key = _param_key(fn)
                doc = ast.get_docstring(fn, clean=False)
                if key in index_by_key:
                    idx = index_by_key[key]
                    old_key, old_fn, old_doc = dedup[idx]
                    if doc and not old_doc:
                        dedup[idx] = (old_key, old_fn, doc)
                else:
                    index_by_key[key] = len(dedup)
                    dedup.append((key, fn, doc))

            if len(dedup) == 1:
                _, fn, doc = dedup[0]
                _strip_overload_decorator(fn)
                _set_docstring(fn, doc)
                out.append(fn)
            else:
                docs: list[str] = []
                for _, fn, doc in dedup:
                    _set_docstring(fn, doc)
                    out.append(fn)
                    if doc and doc not in docs:
                        docs.append(doc)
                if name not in has_concrete:
                    first_fn = dedup[0][1]
                    concrete = ast.FunctionDef(
                        name=name,
                        args=first_fn.args,
                        body=[ast.Expr(value=ast.Constant(value="\n\n".join(docs) if docs else Ellipsis))],
                        decorator_list=[],
                        returns=first_fn.returns,
                    )
                    ast.copy_location(concrete, first_fn)
                    out.append(concrete)
        else:
            out.append(stmt)
    return out


def _transform_stub(src: pathlib.Path, dst: pathlib.Path, *, module_doc: str | None = None) -> None:
    text = _clean_text(src.read_text())
    tree = ast.parse(text)
    tree = _SimplifyAnnotations().visit(tree)
    tree.body = _normalize_body(tree.body)

    # Declare __all__ with only this module's own public definitions (never imported typing helpers).
    exports: list[str] = []
    seen_exports: set[str] = set()
    for stmt in tree.body:
        names: list[str] = []
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef)):
            names = [stmt.name]
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names = [stmt.target.id]
        elif isinstance(stmt, ast.Assign):
            names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
        for name in names:
            if not name.startswith("_") and name not in seen_exports:
                seen_exports.add(name)
                exports.append(name)
    if exports:
        all_assign = ast.Assign(
            targets=[ast.Name(id="__all__", ctx=ast.Store())],
            value=ast.List(elts=[ast.Constant(value=n) for n in exports], ctx=ast.Load()),
        )
        tree.body.append(all_assign)

    if module_doc is not None:
        doc_expr = ast.Expr(value=ast.Constant(value=module_doc))
        if (
            tree.body
            and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Constant)
            and isinstance(tree.body[0].value.value, str)
        ):
            tree.body[0] = doc_expr
        else:
            tree.body.insert(0, doc_expr)
    ast.fix_missing_locations(tree)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(ast.unparse(tree) + "\n")


_MODULE_META: list[tuple[str, str, str, str]] = [
    (
        "articulus",
        "articulus.md",
        "`Model`, `Model32`, `Workspace`, `Joint`, `Inertia`, `ContactSet`, URDF/MJCF loading, and every "
        "single-robot kinematics, dynamics, contact, constrained-dynamics, and derivative function",
        "[One robot on the CPU](../../guides/cpu.md), [Models, URDF, and MJCF](../../guides/models.md)",
    ),
    (
        "articulus.batch",
        "batch.md",
        "`BatchWorkspace`, `BatchWorkspace32`, and every packed-SIMD batched algorithm and simulation step",
        "[SIMD batches](../../guides/simd.md)",
    ),
    (
        "articulus.manifold",
        "manifold.md",
        "Model-free batched `SE(3)`, `SO(3)`, and `SE(2)` maps with analytical JVPs and VJPs on NumPy arrays",
        "[Configurations](../../concepts/configurations.md)",
    ),
    (
        "articulus.cuda",
        "cuda.md",
        "`DeviceModel`, `Batch` (and `32`-bit variants), device-resident `*_cuda` tensor operations, "
        "and CUDA pose algebra",
        "[CUDA batches](../../guides/cuda.md)",
    ),
    (
        "articulus.torch",
        "torch.md",
        "Differentiable PyTorch ops (`aba`, `rnea`, `step`, `constrained_aba`, frames, Jacobians, "
        "centroidal), `Configuration`, `SE3`/`SO3`/`SE2`, and `cuda_graph`",
        "[PyTorch](../../guides/pytorch.md)",
    ),
    (
        "articulus.jax",
        "jax.md",
        "Differentiable JAX XLA FFI ops (`aba`, `rnea`, `step`, `constrained_aba`, frames, Jacobians, "
        "centroidal, functional parameter overrides) and Lie-group PyTrees (`Configuration`, `SE3`/`SO3`/`SE2`)",
        "[JAX](../../guides/jax.md)",
    ),
    (
        "articulus.viz",
        "viz.md",
        "`Viewer`, `ModelInstance`, `SceneObject`, and batched scene `Update` for the embedded browser viewer",
        "[Viewer](../../guides/viewer.md)",
    ),
]


def _write_reference_pages(ref_dir: pathlib.Path, available: set[str]) -> None:
    if ref_dir.exists():
        shutil.rmtree(ref_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)

    summary_lines = ["- [Python API Reference](index.md)"]
    table_rows: list[str] = []

    for mod_name, filename, covers, guide in _MODULE_META:
        if mod_name not in available:
            continue
        summary_lines.append(f"- [{mod_name}]({filename})")
        table_rows.append(f"| [`{mod_name}`]({filename}) | {covers} | {guide} |")

        if mod_name == "articulus":
            page = (
                f"# {mod_name}\n\n"
                f"::: {mod_name}\n"
                "    options:\n"
                "      show_submodules: false\n"
            )
        else:
            page = f"# {mod_name}\n\n::: {mod_name}\n"
        (ref_dir / filename).write_text(page)

    (ref_dir / "SUMMARY.md").write_text("\n".join(summary_lines) + "\n")

    index_md = (
        "# Python API Reference\n\n"
        "This reference is generated directly from the `articulus` Python bindings' stubs and "
        "docstrings (via [mkdocstrings](https://mkdocstrings.github.io/)), so it always reflects "
        "the modules as built. It documents the Python surface only; see the "
        "[C++ API Reference](../index.md) for the corresponding C++ API, and "
        "[Python bindings](../../guides/python.md) for conventions, array layouts, and zero-copy "
        "usage.\n\n"
        "| Module | Covers | Guide |\n"
        "| --- | --- | --- |\n"
        + "\n".join(table_rows)
        + "\n\n"
        "!!! note\n"
        "    Every numerical function accepts either a `float64` `Model` or a `float32` `Model32` "
        "(and the matching workspace/batch type) and runs in its model's precision. Overloads that "
        "differ only in `float64` vs `float32` are shown once for readability.\n"
    )
    (ref_dir / "index.md").write_text(index_md)


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 4):
        print(
            f"Usage: {argv[0]} BUILD_PYTHON_DIR STUB_OUTPUT_DIR [DOCS_REF_DIR]",
            file=sys.stderr,
        )
        return 2

    build_python = pathlib.Path(argv[1]).resolve()
    out_root = pathlib.Path(argv[2]).resolve()
    ref_dir = pathlib.Path(argv[3]).resolve() if len(argv) == 4 else ROOT / "docs" / "reference" / "python"
    src_pkg = build_python / "articulus"
    out_pkg = out_root / "articulus"

    core_init = src_pkg / "_core" / "__init__.pyi"
    core_batch = src_pkg / "_core" / "batch.pyi"
    core_manifold = src_pkg / "_core" / "manifold.pyi"
    if not core_init.is_file():
        print(
            f"error: expected recursive stub {core_init}; build the `_core_stub` target first.",
            file=sys.stderr,
        )
        return 1

    if out_pkg.exists():
        shutil.rmtree(out_pkg)
    out_pkg.mkdir(parents=True, exist_ok=True)

    init_tree = ast.parse((ROOT / "python" / "articulus" / "__init__.py").read_text())
    pkg_doc = ast.get_docstring(init_tree, clean=True)

    available = {"articulus", "articulus.batch", "articulus.manifold", "articulus.torch", "articulus.jax"}
    _transform_stub(core_init, out_pkg / "__init__.py", module_doc=pkg_doc)
    _transform_stub(core_batch, out_pkg / "batch.py")
    _transform_stub(core_manifold, out_pkg / "manifold.py")
    shutil.copytree(ROOT / "python" / "articulus" / "torch", out_pkg / "torch")
    shutil.copytree(ROOT / "python" / "articulus" / "jax", out_pkg / "jax")

    viz_stub = src_pkg / "_viz.pyi"
    if viz_stub.is_file():
        _transform_stub(viz_stub, out_pkg / "viz.py")
        available.add("articulus.viz")

    cuda_stub = src_pkg / "_cuda.pyi"
    if cuda_stub.is_file():
        _transform_stub(cuda_stub, out_pkg / "cuda.py")
        available.add("articulus.cuda")

    _write_reference_pages(ref_dir, available)

    built = [name for name, _, _, _ in _MODULE_META if name in available]
    print(f"Prepared Python API reference ({', '.join(built)}) in {out_pkg} and {ref_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
