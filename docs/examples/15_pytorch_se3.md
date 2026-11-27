# 15. PyTorch: SE(3) poses

[:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/15_pytorch_se3.py){ .md-button }

Python only: there is no C++ port, since PyTorch is a Python library (and an optional dependency
-- the rest of Articulus does not need it installed; the example prints a message and exits 0 if
it is missing, the same way 09_cuda_batch does for a missing CUDA device).

## The big picture

Example 14 backpropagated a scalar loss through the dynamics by hand, calling `aba_vjp`/`rnea_vjp`
directly. This example shows the same idea one layer up: `articulus.torch`'s `SE3` type lets
ordinary PyTorch code -- `a @ b`, `log6(...)`, `loss.backward()` -- differentiate through
pose-valued quantities, with `SE3.exp`/`.compose`/`.inverse`/`.act`/`log6` each calling into
`articulus.manifold`'s analytic, matrix-free JVPs/VJPs (`include/articulus/manifold/se3.hpp`)
under the hood. The quaternion-translation storage inside an `SE3` never gets a PyTorch gradient;
what `.backward()` actually propagates is the pose's intrinsic six-dimensional body tangent,
carried through the graph by a same-shaped "carrier" tensor (see `python/articulus/torch.py`'s
module docstring, and [Differentiable SE(3) poses](../guides/pytorch.md#differentiable-se3-poses-pytorch)).

## Walkthrough

**The problem.** Two unknown poses `a`, `b` are parameterized by exponential coordinates `xi_a`,
`xi_b` (ordinary `(batch, 6)` leaf tensors). Only their composition `a @ b` is observed, as a
fixed target pose built the same way and then detached (`SE3.from_value`, so it carries no
gradient of its own -- a stand-in for "a pose that came from somewhere else, e.g. a sensor"):

```python
target = at.SE3.from_value(
    at.SE3.exp(leaf((args.batch, 6))).compose(at.SE3.exp(leaf((args.batch, 6)))).value.detach())
```

**The gradient is correct.** Before optimizing anything, `torch.autograd.gradcheck` -- a finite
difference of the loss itself, the same methodology example 14 uses for `aba_vjp`/`rnea_vjp` --
confirms `loss.backward()`'s gradient on `xi_a`/`xi_b` is right:

```python
def loss(xi_a, xi_b):
    pose = at.SE3.exp(xi_a).compose(at.SE3.exp(xi_b))
    return at.log6(pose, target).square().sum()

gradcheck_ok = torch.autograd.gradcheck(loss, (leaf((args.batch, 6)), leaf((args.batch, 6))),
                                        eps=1e-6, atol=1e-4, raise_exception=False)
```

> **`SE3.exp(xi)`** -- the exponential-coordinate decoder, `(batch, 6) -> SE3`.
>
> **`a.compose(b)` / `a @ b`** -- pose composition.
>
> **`log6(p, q)`** -- the six-dimensional residual `log(q^-1 p)`, zero exactly when `p == q`.

**Fitting by gradient descent.** `xi_a`, `xi_b` start at zero (the identity pose, far from the
truth that produced `target`) and are optimized with Adam on the same `log6` residual:

```python
xi_a = torch.zeros(args.batch, 6, dtype=torch.float64, requires_grad=True)
xi_b = torch.zeros(args.batch, 6, dtype=torch.float64, requires_grad=True)
optimizer = torch.optim.Adam([xi_a, xi_b], lr=args.lr)
for _ in range(args.steps):
    optimizer.zero_grad()
    pose = at.SE3.exp(xi_a).compose(at.SE3.exp(xi_b))
    loss = at.log6(pose, target).square().sum()
    loss.backward()
    optimizer.step()
```

With the defaults the loss drops about sixteen orders of magnitude in 400 steps. `a @ b` is not
expected to recover the specific `a`, `b` that generated `target` (many pairs compose to the same
pose), only the composition itself -- checked directly via `log6`, and independently by applying
the fitted and target poses to the same random points with `.act()` and comparing where they land.

## Options

`--seed`, `--batch` (independent pose pairs fitted at once, exercising `SE3`'s batching), `--steps`,
`--lr` (Adam's learning rate).

## Try it

```sh
python 15_pytorch_se3.py --steps 1000 --lr 0.1
```

Replace `log6(pose, target).square().sum()` with a robust loss (e.g. a Huber norm of the
residual) to see the same `SE3`/`log6` machinery drive a different objective -- `log6`'s VJP does
not know or care what loss consumes its output, only the cotangent it is handed, exactly like
`aba_vjp`/`rnea_vjp` in example 14.

## Part 2: differentiable dynamics through `Configuration`

Part 1 only exercised the pose algebra (`exp`/`compose`/`log6`); the actual point of
`articulus.torch` is differentiating `aba`/`rnea` themselves. Part 2 builds a small model with
one joint of each manifold kind -- a floating `SE3` base, an `SO3` ball joint, an `SE2` planar
joint -- plus an ordinary revolute hinge, and wraps its configuration in `at.Configuration`:

```python
model = arti.Model()
base = model.add_free_floating_base("base", ...)
model.add_body("ball", base, arti.Joint.so3(), np.eye(4), link_inertia)
model.add_body("planar", base, arti.Joint.se2(), np.eye(4), link_inertia)
model.add_body("hinge", base, arti.Joint.revolute(np.array([0.0, 0.0, 1.0])), np.eye(4), link_inertia)

config = at.Configuration(model)
config[1] = at.SE3.exp(xi_base)
config[2] = at.SO3.exp(xi_ball)
config[3] = at.SE2.exp(xi_planar)
config[4] = angle
```

> **`Configuration(model)`** -- reads `model.joint_kinds` once and, per body, treats an
> `se3`/`so3`/`se2` joint's block as the matching `SE3`/`SO3`/`SE2` (so its carrier threads
> straight back into whatever `.exp`/`.compose` produced it) and every other kind -- here, the
> revolute hinge -- as a plain tensor. Bodies are set by index (or name); `aba`/`rnea` read a
> `Configuration` directly in place of a plain `q`.

`torch.autograd.gradcheck` on `at.aba(model, config, v, tau)` and `at.rnea(model, config, v, a)`
confirms gradients reach all four leaves (`xi_base`, `xi_ball`, `xi_planar`, `angle`) correctly --
the same finite-difference methodology as Part 1 and example 14, now exercised end to end through
the dynamics rather than through pose algebra alone.
