# Mathematics and implementation guides

Two documents ship with the code and are kept in sync with it:

The [Mathematics section](../mathematics/index.md) is the browsable web edition of the mathematical
document. Both editions share their LaTeX chapters; [derivation coverage](../mathematics/coverage.md)
maps the algorithms to their chapters and checks.

<div class="grid cards" markdown>

-   :material-sigma: **[Mathematics and algorithms](../articulus_math.pdf)**

    ---

    Derives every algorithm and every derivative from the spatial-algebra conventions up: kinematics,
    RNEA, ABA, CRBA, the inverse mass matrix, centroidal quantities, contacts, constrained dynamics,
    mimic joints, and their dense derivatives, JVPs and VJPs.

-   :material-code-braces: **[Implementation guide](../articulus_implementation.pdf)**

    ---

    Maps the mathematics onto the shared core and the three backends: the layers, how equations become
    code, the scalar, SIMD and CUDA execution, verification and the performance work.

</div>

Their LaTeX sources are in `docs/math/` and `docs/implementation/`; they are built by the
`articulus_docs` CMake target ([Developer guide](documentation.md)), and
`scripts/check_docs.py` checks that every name the implementation guide cites still exists in the code.
