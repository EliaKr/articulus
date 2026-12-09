# Mathematics and implementation guides

Two documents ship with the code and are kept in sync with it:

The [Robot dynamics from scratch course](../mathematics/course.md) teaches readers to implement the basic algorithms
in Python/NumPy. It is written independently of the advanced PDF; the
[coverage map](../mathematics/coverage.md) connects the lessons to the full reference.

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
`articulus_pdfs` CMake target (which `articulus_docs` depends on when `latexmk` is available; see
[Documentation](documentation.md)), and `scripts/check_docs.py` checks that every name the
implementation guide cites still exists in the code.
