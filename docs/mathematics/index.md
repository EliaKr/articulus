# Mathematics

Articulus's mathematical documentation is organized into three layers, depending on whether you want a
quick map of what the library implements, the complete formal derivations, or a hands-on course from
first principles.

<div class="grid cards grid-2" markdown>

-   :material-table-search: **Algorithms and references**

    ---

    A complete map of every primal, dense-derivative, JVP, and VJP algorithm in Articulus, noting what
    implements published algorithms directly, what adapts prior work, and what is specific to Articulus,
    with full literature references.

    [:octicons-arrow-right-24: Algorithms and references](algorithms.md)

-   :material-school: **Robot dynamics from scratch**

    ---

    A 12-lesson, NumPy-only course that builds forward kinematics, Jacobians, spatial algebra, RNEA,
    CRBA, ABA, analytical JVPs and VJPs, and differentiable rollouts from the ground up — no prior
    robotics background required.

    [:octicons-arrow-right-24: Start the course](course.md)

-   :material-file-pdf-box: **Mathematics guide (PDF)**

    ---

    The formal reference for the full library: Lie groups and configuration manifolds, spatial algebra,
    dynamics, contacts, constrained dynamics, mimic-joint clusters, and closed-form proofs of every
    dense, JVP, and VJP recursion.

    [:octicons-arrow-right-24: articulus\_math.pdf](../articulus_math.pdf)

-   :material-code-braces: **Implementation guide (PDF)**

    ---

    The companion guide explaining how those equations are realized in Articulus's shared C++17
    header-only core across scalar CPU, packed SIMD lanes, and CUDA kernels, along with storage layouts
    and benchmark analysis.

    [:octicons-arrow-right-24: articulus\_implementation.pdf](../articulus_implementation.pdf)

</div>

## Where to go next

- Looking for **which functions are differentiated** on each backend and in PyTorch? See
  [Differentiation coverage](../differentiation/coverage.md).
- Looking to **use the library API** directly in Python, C++, or PyTorch? Start with the
  [Tutorials](../tutorials/index.md) or [Examples](../examples/index.md).
