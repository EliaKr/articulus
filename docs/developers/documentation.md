# Documentation

Public declarations use Doxygen comments in the headers. Comments should state
the contract that a caller needs:

* what the operation computes;
* coordinate/frame/storage conventions;
* input and output sizes and layouts;
* cache preconditions or side effects;
* ownership and synchronization; and
* exceptional or singular cases.

Avoid repeating implementation line-by-line in a public comment. Put derivation,
complexity, and rationale in [articulus_math.pdf](../articulus_math.pdf),
[articulus_implementation.pdf](../articulus_implementation.pdf), or the [Concepts](../concepts/workspaces.md) pages, then link to it from
the API comment. Private implementation comments should explain why a fast path
is valid, what invariant it relies on, or what numerical cancellation it avoids.

The documentation has four parts, all built from sources in the repository:

| Part | Sources | Tool |
|---|---|---|
| the site: tutorials, guides, concepts, differentiation, mathematics, examples, benchmarks, FAQ | `docs/**/*.md`, `zensical.toml` | [Zensical](https://zensical.org) |
| the Python API reference | nanobind `.pyi` stubs (`_core_stub`, `_viz_stub`, `_cuda_stub`), `python/articulus/{torch,jax}/`, `scripts/prepare_python_docs.py` | [mkdocstrings](https://mkdocstrings.github.io/) (Griffe) |
| the C++ API reference | the public headers' comments, `docs/Doxyfile`, `scripts/doxygen/` | Doxygen XML + `cpp_reference.py` |
| the mathematics and implementation guides | `docs/math/`, `docs/implementation/` | LaTeX |

Install the site tools from `docs/requirements.txt` (`python3 -m venv docvenv && docvenv/bin/pip install -r docs/requirements.txt`).
Configure with `-DARTICULUS_BUILD_DOCS=ON -DARTICULUS_BUILD_PYTHON=ON` (plus `-DARTICULUS_BUILD_VIEWER=ON` and
`-DARTICULUS_BUILD_CUDA=ON` to include `articulus.viz` and `articulus.cuda`) and build `articulus_site`:
it builds the Python stubs, generates `docs/api/python/` and `docs/reference/python/` (omitting optional
modules that were not built), runs Doxygen into `docs/api/xml/`, generates native Zensical Markdown pages
under `docs/reference/cpp/`, and builds the site into `site/`. None of `site/`, `docs/api/`,
`docs/reference/cpp/`, `docs/reference/python/`, or `docvenv/` is tracked. While writing,
`docvenv/bin/zensical serve` previews the site on `localhost:8000` and rebuilds it on every save. By hand:

```sh
cmake --build build --target _core_stub _viz_stub   # add _cuda_stub when built with CUDA
python3 scripts/prepare_python_docs.py build/python docs/api/python
doxygen docs/Doxyfile
python3 scripts/doxygen/cpp_reference.py docs/api/xml docs/reference/cpp
docvenv/bin/zensical build --clean --strict
```

Rules for the site:

* **Code that runs.** The tutorials include their code from the programs in `docs/tutorials/code/`
  (`--8<-- "docs/tutorials/code/04_dynamics.py:simulate"` includes the lines between the
  `--8<-- [start:simulate]` and `--8<-- [end:simulate]` markers). Change the program, run it, and the page
  follows. Every C++ program has a Python twin; keep them doing the same thing, with the same prints and
  checks. The C++ programs use the helpers of `docs/tutorials/code/tutorial.hpp` (`tutorial::check`,
  `tutorial::allclose`, ...) where Python uses NumPy.
* **Both languages.** Where an API exists in C++ and Python, show both as content tabs (`=== "Python"`,
  `=== "C++"`); the reader's choice carries across pages.
* **Links are relative paths to `.md` files** (`../guides/cuda.md#python`), so `zensical build` reports a broken
  one. Files outside `docs/` are linked on GitHub.
* **The benchmark tables are generated**: `make_tables.py --doc docs/benchmarks/*.md`
  rewrites the blocks between `bench:begin`/`bench:end` markers, wherever they are, and `make_figures.py --out
  docs/benchmarks/figures` draws the figures.
* **The example media are generated**: `scripts/generate_example_media.py --plots` redraws the light and dark
  SVG plots of the [examples](../examples/index.md) in `docs/assets/examples/`, and `--videos` records their
  viewer videos with Playwright (Chromium) and `ffmpeg` (`--all` does both; it needs an importable build with
  the viewer, e.g. `PYTHONPATH=build/python`).
* **Current numbers only.** The pages state what is true now; history belongs in the changelog.

The C++ reference covers the public headers only; private `detail` headers and non-public class sections
are excluded (`scripts/doxygen/doxygen_filter.py` hides `protected:` and `private:` class sections before
Doxygen parses them into XML). Doxygen is the lowest-friction parser for this C++17, template-heavy header
API, while `scripts/doxygen/cpp_reference.py` renders that XML as native Zensical Markdown pages under
`docs/reference/cpp/` with Zensical's `.doc` styling, theme, MathJax rendering, and full-text search. Its
`@guide` citations resolve automatically to the PDFs at the site's root.

The two PDF documents (`articulus_math.pdf`, `articulus_implementation.pdf`) live next to their
sources in `docs/`. Configure with `-DARTICULUS_BUILD_DOCS=ON` and build the `articulus_pdfs` target (it
needs `latexmk` and `biber`, and builds the math document first because the implementation guide reads
its `.aux` file for references), and `articulus_docs_check` to run `scripts/check_docs.py`. That script
fails if the math document names code, if the implementation guide names code or a file that no longer
exists, or if an `@guide` citation names a heading that does not exist. Run it after renaming anything.

## Writing the Robot dynamics from scratch course

Robot dynamics from scratch is an independently authored implementation course in `docs/mathematics/`.
It introduces the prerequisites as they are needed, uses a two-link arm as a running example, and
builds small NumPy implementations. The advanced PDF remains in `docs/math/`; its LaTeX is not
converted into web pages.

Each lesson should state what the reader will build, explain new symbols and array shapes, follow the [notation reference](../mathematics/notation.md), derive
the operations in small steps, include the actual executable code, give expected numbers, and end
with an exercise and an expandable answer. Link to the PDF for generalizations after the simple
case works. Use editable SVG figures to show geometry and the information exchanged in algorithm passes.
The two LaTeX guides share their notation summary in `docs/common/notation.tex`; keep it and the course reference aligned.
Use `\boldsymbol{...}` for vectors and matrices: lowercase for ordinary vectors,
uppercase for matrices, and `\boldsymbol{\mathcal{...}}` for spatial quantities.
Use $\boldsymbol{p}$ for linear momentum and $\boldsymbol{\ell}$ for angular momentum.
Keep scalars, components, counts, frame labels, and literal code identifiers distinct from vectors.
Keep the Guides and Differentiation pages short and focused on using the library.

The lesson code in `docs/mathematics/code/robot.py` is independent of Articulus and requires only
NumPy. This Python-only teaching implementation is separate from the paired C++/Python API tutorials.
Include marked snippets from it rather than copying code into the pages. After changing a lesson:

```sh
python3 docs/mathematics/code/check_lessons.py
python3 scripts/check_docs.py
zensical build --clean --strict
```

The lesson checker verifies hand-worked values, independent dynamics constructions, directional
finite differences, tangent/adjoint pairings, and complete rollout and controller gradients. CI runs
it before building the site. The website's prose, examples, and diagrams are maintained directly;
there is no PDF-to-web generation step.

## Documenting the API

The Doxyfile defines aliases so every algorithm entry point carries the same
sections. Use them in this order after the `@brief`/`@param` block:

| Alias | Content |
| --- | --- |
| <tt>\@math</tt> | The equations the routine evaluates (Doxygen `\f$...\f$` / `\f[...\f]`). |
| <tt>\@frames</tt> | Frame, sign, and coordinate conventions of inputs and outputs. |
| <tt>\@impl</tt> | Short implementation notes: pass structure, scratch, why a fast path is valid. |
| <tt>\@complexity</tt> | Cost in bodies, `nv`, and depth. |
| <tt>\@hint</tt> | Practical advice: preconditions, when to prefer another routine. |
| <tt>\@layout</tt> | Array shapes and strides (e.g. robot-major, column-major per robot). |
| <tt>\@failure</tt> | What happens on singular input; note what is gated by `ARTICULUS_ENABLE_RUNTIME_VALIDATION`. |
| <tt>\@guide{math,Section "..."}</tt> | Link to a section of `articulus_math.pdf` (`implementation` for `articulus_implementation.pdf`). `scripts/check_docs.py` checks the title. |

Backend overloads (SIMD/CUDA) should carry the layout and failure notes and
point to the scalar routine with `@see` for the derivation instead of
repeating it.

Math has two delimiter conventions:

* **Site Markdown (`docs/**/*.md`)** uses `pymdownx.arithmatex` (MathJax 3): `$...$` for inline
  expressions and `$$...$$` for display blocks, with standard LaTeX `\\` for matrix and aligned row
  breaks (do not quadruple-escape `\\\\`, which renders extra blank rows in MathJax).
* **Doxygen comments** in C++ headers use Doxygen's LaTeX form: `\f$...\f$` (or `@f$...@f$`) inline and
  `\f[...\f]` (or `@f[...@f]`) for display equations; `cpp_reference.py` converts them to `$...$` and
  `$$...$$` for MathJax.
