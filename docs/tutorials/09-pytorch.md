# 9. PyTorch

`articulus.torch` turns the batched algorithms into ordinary differentiable PyTorch operations, on CPU
and CUDA tensors. Their gradients come from the analytical VJPs of [lesson 6](06-jvp-vjp.md), not from
tracing the algorithm in PyTorch, so a backward pass costs about as much as the forward one.

PyTorch is not a dependency of Articulus: install it separately (`pip install torch`).

## Dynamics as a tensor operation

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/09_pytorch.py:aba"
    ```

The tensors are `(batch, dims)`, like every batch in Articulus. This lesson uses the Panda arm because
its configuration is a plain vector; for a floating base, the quaternion needs a wrapper,
`at.Configuration`, that gives its gradient the right shape ([PyTorch guide](../guides/pytorch.md)).

## Training through a rollout

Because `at.aba` is differentiable, a whole simulated rollout is too. Here Adam learns, for 64 arms at
once, the constant torques that bring each arm to its own target in half a second:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/09_pytorch.py:rollout"
    ```

```text
loss after training: 2.61e-03
```

The same pattern trains a neural-network policy: replace the constant `tau` by the output of an
`nn.Module` evaluated at each step ([example 16](../examples/16_pytorch_policy_training.md)).

## On the GPU

The same functions take CUDA tensors and stay on the device, on PyTorch's current stream:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/09_pytorch.py:cuda"
    ```

## Next

- [Lesson 10](10-viewer.md): the viewer.
- [PyTorch](../guides/pytorch.md): floating bases, frames, contacts, per-robot parameters, `torch.compile`
  and CUDA graphs.
- [Differentiation in ML pipelines](../differentiation/ml.md).
