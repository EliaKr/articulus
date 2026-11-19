# 16. PyTorch: policy training

[:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/16_pytorch_policy_training.py){ .md-button }

Python only: there is no C++ port, since PyTorch is a Python library (and an optional dependency
-- the rest of Articulus does not need it installed; the example prints a message and exits 0 if
it is missing, the same way 09_cuda_batch does for a missing CUDA device).

## The big picture

Example 15 introduced `articulus.torch`'s carrier mechanism and exercised `aba`/`rnea` through an
`at.Configuration` directly. In practice, `aba`/`rnea` are rarely the whole computation graph --
they are one differentiable layer inside something larger: a simulator, a trajectory optimizer, or
here, a training loop for a learned controller. This example trains a small MLP policy that outputs
a torque correction on top of RNEA gravity compensation and fixed joint damping, applied through
`aba` and a semi-implicit Euler step, repeated for a short rollout; a position-tracking loss at the
end of the rollout is backpropagated with ordinary `loss.backward()` -- through every `aba`/`rnea`
call in the unrolled graph -- into the policy's weights, optimized with `torch.optim.Adam`.

## Walkthrough

**The setup.** A fixed-base Panda arm (`nq == nv`, so `q` is a plain `(batch, nv)` tensor, no
`Configuration` needed -- see [PyTorch: differentiable dynamics](../guides/pytorch.md#differentiable-dynamics-pytorch)). `tau` combines
three terms, the same `g(q) - K_d v` structure as example 06's gravity compensation (so the rollout
is stable before the policy learns anything) plus the learned correction:

```python
gravity = at.rnea(model, q, zero_v, zero_tau)       # g(q) = RNEA(q, 0, 0)
correction = policy_forward(weights, q, v)           # a small MLP, bounded by max_torque
a = at.aba(model, q, v, gravity - damping * v + correction)
v = v + dt * a                                        # semi-implicit Euler
q = q + dt * v
```

**The policy is a plain function of its weights**, not an `nn.Module`, so training and the
gradient check below share exactly one graph-building function -- an `nn.Module`'s own parameters
would otherwise be a *copy* that a gradcheck's perturbed inputs never actually flow through:

```python
def policy_forward(weights, q, v):
    w1, b1, w2, b2 = weights
    h = torch.tanh(F.linear(torch.cat([q - q_target, v], dim=-1), w1, b1))
    return max_torque * torch.tanh(F.linear(h, w2, b2))
```

**The gradient is correct.** Before training, `torch.autograd.gradcheck` -- the same methodology
as example 15 and example 14's `aba_vjp`/`rnea_vjp` -- confirms `loss.backward()`'s gradient on the
policy's weights is right, through a short (3-step) rollout:

```python
def short_rollout_loss(*weights):
    loss, _, _, _ = rollout(list(weights), q0, v0, steps=3, track_gradient=True)
    return loss

gradcheck_ok = torch.autograd.gradcheck(short_rollout_loss, weights, eps=1e-6, atol=1e-4)
```

**Training.** Each epoch draws a fresh batch of random starting states (the target is fixed, drawn
once) and rolls out `--rollout-steps` dynamics steps, accumulating a mean squared position-tracking
loss plus a small control-effort penalty; `loss.backward()` reaches every `aba`/`rnea` call in the
unrolled graph, `clip_grad_norm_` keeps the update well-behaved, and `Adam` updates the policy's
weights -- a fresh random start every epoch, so the policy has to learn a feedback law rather than
memorize one trajectory.

> **`at.rnea(model, q, v, a)`** -- inverse dynamics; with `v = a = 0`, exactly the gravity term
> `g(q)`.
>
> **`at.aba(model, q, v, tau)`** -- forward dynamics; `q`/`v`/`tau` are plain `(batch, nv)` tensors
> here, since the model has no `se3`/`so3`/`se2` joint.

Finally, a batch of starting states never used during training reaches a similar tracking loss,
checking that the policy learned a feedback law rather than overfitting the specific random draws
seen while training.

## Options

`--seed`, `--batch` (rollouts trained on at once), `--rollout-steps`, `--dt`, `--epochs`, `--lr`
(Adam's learning rate), `--max-torque` (the correction's torque limit per joint), `--damping` (the
fixed joint damping alongside the learned correction).

## Try it

```sh
python 16_pytorch_policy_training.py --epochs 400 --rollout-steps 30
```

Replace the tracking loss with a different objective (e.g. penalize velocity at the end of the
rollout too, for a "come to rest at the target" policy) to see the same `aba`/`rnea` machinery
drive a different training signal -- the dynamics do not know or care what loss consumes their
output, only the cotangent `loss.backward()` hands them, exactly like `aba_vjp`/`rnea_vjp` in
example 14.
