# Faster decoding: visit only the experts present in a row block

We change one loop in `_scatter2scatter` (`scattermoe/kernels/ops.py`), the grouped GEMM
that runs every expert projection. Upstream ScatterMoE loops over every expert id from
the smallest to the largest id in a block of rows. Our version loops only over the ids
that are present in the block. At decoding time this removes a cost that grows linearly
with the number of experts `M`.

## The change

```diff
-    E_first_idx = tl.min(E_idxs)
-    E_last_idx = tl.minimum(tl.max(E_idxs), E - 1)
-    for E_idx in range(E_first_idx, E_last_idx + 1):
+    E_idx = tl.min(E_idxs)
+    while E_idx < E:
         E_mask = E_idxs == E_idx
         ...                      # unchanged: one masked matmul for expert E_idx
+        E_idx = tl.min(tl.where(E_idxs > E_idx, E_idxs, E))
```

## Why upstream is slow at decoding

The kernel works on blocks of `BLOCK_M = 128` rows of the (token, expert) pairs, sorted
by expert id. A block that is not full is padded with the id `E`, one past the last
expert. In such a block `tl.max(E_idxs)` is therefore `E`, which the upstream code clamps
to `E - 1`, so the loop runs from the smallest selected id to the last expert of the
pool. Every iteration issues a masked matmul, also for experts that own no row of the
block.

At prefill the blocks are full and the sorted ids in a block are close together, so the
id range is short. At decoding a step has only `B * k` pairs (batch size `B`, `k` active
experts per token), which fit in one block, and their ids are spread over the whole pool.
The loop then does about `M - min(id)` iterations to do at most `B * k` useful ones. For
one token with `k = 4` and uniform routing, that is about `0.8 * M` iterations.

The new loop starts at the smallest id in the block and then jumps to the next larger id
that is present. The number of iterations is the number of distinct experts in the
block, which is at most `B * k` at decoding. The iterations that are skipped had an
all-false row mask and wrote nothing, so the result does not change. The kernel grid
still depends only on tensor shapes, so `torch.compile` and CUDA-graph capture still
work. At prefill the distinct ids and the id range are almost the same, so the change
costs nothing there.
