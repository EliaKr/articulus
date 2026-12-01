"""The libraries cross_library.py times: one module per library, each with an ``Adapter``.

``Adapter(args)`` imports and configures the library; ``supports(variant)`` says whether it can
load a model variant; ``load(variant, urdf, floating, model, max_robots)`` builds the library's
model (``model`` is Articulus's, for the joint order and dimensions) and returns an object whose
``operations(states)`` maps every row the library can produce to an ``Operation``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass
class Operation:
    compute: Callable[[], object]           # inputs and outputs where the library computes
    sync: Callable[[], None]                # waits for the last call
    end_to_end: Optional[Callable[[], object]] = None   # host arrays in, host arrays out (GPU)
    result: Optional[Callable[[], np.ndarray]] = None   # the checked output, Articulus layout


# Articulus's floating base: q = [qw qx qy qz, px py pz, joints], v = [angular; linear, joints].


def swap_base(x: np.ndarray) -> np.ndarray:
    """[angular; linear, ...] <-> [linear; angular, ...] along the last axis."""
    return np.concatenate([x[..., 3:6], x[..., 0:3], x[..., 6:]], axis=-1)


def swap_base_matrix(m: np.ndarray) -> np.ndarray:
    """The same reordering of the rows and columns of (..., nv, nv) matrices."""
    order = np.r_[3:6, 0:3, 6:m.shape[-1]]
    return m[..., order, :][..., :, order]


def capture_cuda_graph(torch, function, inputs, label: str = ""):
    """Capture `function(*static)` into a `torch.cuda.CUDAGraph` on a side stream.

    Warms up twice before entering capture (so eager failures bail out cleanly without entering
    stream capture) and uses `thread_local` error mode. Returns `(graph, static, outputs)` or
    `None` if capture is unsupported (including OOM, freeing partial buffers so eager can try).
    """
    static = None
    graph = None
    outputs = None
    try:
        static = [t.detach().clone() for t in inputs]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                function(*static)
        torch.cuda.current_stream().wait_stream(stream)
    except Exception:
        del static
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        return None
    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            outputs = function(*static)
        torch.cuda.current_stream().wait_stream(stream)
        return graph, static, outputs
    except Exception as error:
        del graph, static, outputs
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        if label:
            print(f"NOTE {label}: CUDA graph capture failed, eager ({type(error).__name__})",
                  flush=True)
        return None
