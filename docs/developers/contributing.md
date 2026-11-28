# Contributing

Contributions are welcome: bug reports, fixes, documentation, tests, and new algorithms, joints or
backends. This page is the short version of how a change gets in. The [developer guide](index.md) has the
architecture and conventions behind it.

## Reporting a problem

Open an issue on [GitHub](https://github.com/upatras-lar/articulus/issues) with:

- what you ran: the smallest program or script that shows the problem, and the robot model (a URDF from
  `assets/`, or your own);
- what you expected and what happened, with the exact error or the numbers that differ;
- the backend (scalar, SIMD, CUDA, Python, PyTorch), the precision, and your platform: OS, compiler, CUDA
  version and GPU, Python and PyTorch versions.

For a numerical discrepancy, say what you compared against (another library, finite differences, a
closed form).

## Before a larger change

For a new algorithm, joint type or backend, or a change to a public API, open an issue first to agree on the
scope and the interface. The developer guide's sections on [adding a joint](extending.md#adding-a-new-joint), [a
scalar algorithm](extending.md#adding-a-new-scalar-algorithm), [SIMD](extending.md#adding-simd-support) and
[CUDA](extending.md#adding-cuda-support) support say what such a change involves on each backend.

## Making the change

1. **Build and test.** [Building from source](building.md) covers the CMake options and dependencies:

    ```sh
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ctest --test-dir build --output-on-failure
    ```

    For the Python bindings, see [Installation](../getting-started/installation.md#building-from-source):

    ```sh
    cmake -S . -B build-python -DCMAKE_BUILD_TYPE=Release -DARTICULUS_BUILD_PYTHON=ON -DARTICULUS_BUILD_TESTS=OFF
    cmake --build build-python --target _core -j
    PYTHONPATH=build-python/python python -m pytest python/tests
    ```

2. **Test what you change.** A fix comes with a test that fails without it. New behavior is tested on every
   backend it reaches (scalar, SIMD, CUDA, Python, PyTorch), against finite differences, an identity or a
   closed form, and against Pinocchio where it computes the same quantity. [Testing](testing.md) describes the
   suites and how a test family is added.

3. **Follow the conventions.** Write code that reads like the code around it. The developer guide states the
   invariants, layouts and frame conventions an algorithm must keep, and hot paths do not allocate.

4. **Format.** `scripts/format.sh` formats the C, C++ and CUDA sources with the repository's `.clangformat`;
   `scripts/format.sh --check` verifies formatting without modifying files.

5. **Update the documentation in the same change.** Update the API comments, the site pages (guides,
   concepts, tutorials and their programs) and, when the mathematics or the implementation changes, the PDF
   guides (`docs/math/`, `docs/implementation/`). `scripts/check_docs.py` checks that the guides and the code
   agree on names. See the [documentation workflow](documentation.md).

## Pull requests

Keep a pull request to one change and describe what it changes and why. For an implementation change, answer
the [review checklist](#review-checklist-for-implementation-changes) in the description. CI builds
and tests the change with GCC and Clang, against Pinocchio, with CUDA and for Python, and checks the
documentation; it has to pass before a merge.

## AI tools

You may use AI tools, such as LLM coding assistants, to write code, tests or documentation. You are
responsible for what you submit, as for anything else: understand every line, check the mathematics,
and test it as above. Say in the pull request when a substantial part of it was generated.

## License

Articulus is released under the [BSD 3-Clause License](https://github.com/upatras-lar/articulus/blob/master/LICENSE). By
contributing, you agree that your contribution is released under the same license.

## Review checklist for implementation changes

Before merging a change, answer these questions in the review description:

1. Which invariant or public contract changed?
2. Is the mathematical frame/trivialization convention explicit?
3. Does the change preserve `nq` versus `nv` correctness?
4. Does it preserve model/workspace ownership and cache invalidation?
5. Does the shared core still serve scalar, SIMD, and CUDA, or is the backend
   difference intentional and documented?
6. Does the hot path allocate, branch on metadata, or rediscover topology?
7. Are row/column and batch strides documented and tested?
8. Are validation-on and validation-off builds both meaningful?
9. Are singular, empty, zero-DoF, and null-for-empty cases covered?
10. Were API comments, the site pages (guides, concepts, tutorials and their programs), and the developer pages updated where the
    behavior is visible to developers?

The best Articulus changes leave the next contributor with fewer assumptions
to reconstruct: the equation is in the shared core, the storage choice is
documented, the optimization has a reason, and the test demonstrates the
contract.
