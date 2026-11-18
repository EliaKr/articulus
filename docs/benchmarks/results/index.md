# Results by family

Every family has the same layout: one table per robot (click a robot to open it), rows =
the family's algorithms, columns = the backends, compute-only nanoseconds per robot, the
batched backends at 4096 robots, the fastest cell in bold and `-` where a backend has no
such row. Below each, the end-to-end table gives end-to-end time over compute time per
backend (median over the robots, with the range).

**Power-of-two batches.** The batch arrays store each entry as a row of `batch_size` robots,
so at a power-of-two batch size the rows of one robot are a power-of-two stride apart, map to
the same cache sets and evict each other. The algorithms with large outputs therefore write a
tile of robots into a per-worker staging block and copy each entry out in one run (see
"Allocation, memory, and batch size" in the [usage guide](../../guides/models.md)). Per-robot time
grows with the batch even so: Talos CRBA on one SIMD thread takes 2.6 µs per robot at 1024
robots, 3.2 µs at 2048 and 3.6 µs at 4096. The Delassus matrix and the constrained direct
solve read whole-batch intermediates robot by robot and are up to 1.8 times slower per robot
at 4096 robots than at 1024 (G1). CUDA is not affected.
