"""Optional fused Triton implementation of `next_bag_loss` (see snippets.py).

Drop-in replacement with the same contract, reduction and `ignore_index=-100`
handling as the reference function in `snippets.py`:

    import triton_bag_ce
    loss = triton_bag_ce.next_bag_loss(logits, next_token_labels)

The reference computes `bag_size` full cross-entropies over the same logits,
which keeps one float32 [B*M, V] log-softmax buffer alive per offset for
backward (~5x the vocabulary-head activations at bag_size 6). This module
computes the same loss and gradient in one pass over the logits:

* forward: one online (max, sum-exp) softmax per row in float32 registers,
  reading the logits once and writing `logZ` [B*M] float32;
* backward: `coef * softmax(x) - sum_i w_i * onehot(target_i)` in float32
  registers with a single store into the logits' own dtype.

Loss and gradient match the reference to float32 rounding (|loss diff| ~5e-7,
gradient relative diff ~1e-6 for bf16 logits), so the training trajectory is
unchanged. Requires CUDA and `triton>=3.0` for the fused path; on CPU, without
triton, or for bag_size 1 it falls back to the reference function.

Measured on one B200 at the 3B recipe shape (batch 16, 2048 bags, s=6,
V=128256, fwd+bwd, compiled reference): reference 50.4 ms / 117.5 GiB,
this module 5.3 ms / 23.5 GiB, plain next-token CE 9.3 ms / 23.5 GiB.
`bench_triton_bag_ce.py` reproduces the parity check and the timings.
"""

import torch
from torch import Tensor
from torch.nn import functional as F

from snippets import next_bag_loss as _reference_next_bag_loss

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    HAVE_TRITON = False


if HAVE_TRITON:

    @triton.jit
    def _bag_ce_fwd_kernel(X, LOGZ, V, BLOCK_V: tl.constexpr):
        # One program per row: online max / sum-exp in fp32 registers, one read
        # of the row, writes logZ[row] in fp32.
        row = tl.program_id(0)
        base = row.to(tl.int64) * V
        m = float("-inf")
        s = 0.0
        for start in range(0, V, BLOCK_V):
            cols = start + tl.arange(0, BLOCK_V)
            mask = cols < V
            x = tl.load(
                X + base + cols.to(tl.int64), mask=mask, other=float("-inf")
            ).to(tl.float32)
            row_max = tl.max(x, axis=0)
            m_new = tl.maximum(row_max, m)
            s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
            m = m_new
        tl.store(LOGZ + row, m + tl.log(s))

    @triton.jit
    def _bag_ce_bwd_kernel(
        X, LOGZ, COEF, LAB, WV, G, V, S: tl.constexpr, BLOCK_V: tl.constexpr
    ):
        # d loss / d x[row, :] = coef[row] * softmax(x[row]) - sum_i w_i * onehot(y_i).
        # Accumulated in fp32 registers and stored once in the logits' dtype; the
        # one-hot terms are subtracted before that store so bf16 rounding is
        # applied once, as in the reference gradient cast.
        row = tl.program_id(0)
        base = row.to(tl.int64) * V
        logz = tl.load(LOGZ + row)
        coef = tl.load(COEF + row)
        for start in range(0, V, BLOCK_V):
            cols = start + tl.arange(0, BLOCK_V)
            mask = cols < V
            x = tl.load(X + base + cols.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
            g = tl.exp(x - logz) * coef
            for i in tl.static_range(S):
                target = tl.load(LAB + row * S + i).to(tl.int32)
                weight = tl.load(WV + row * S + i)
                g = tl.where(cols == target, g - weight, g)
            tl.store(G + base + cols.to(tl.int64), g.to(G.dtype.element_ty), mask=mask)

    class _BagCE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits, targets, valid, counts, bag_size, block_v):
            batch, num_bags, vocab = logits.shape
            x = logits.reshape(batch * num_bags, vocab).contiguous()
            rows = x.shape[0]
            logz = torch.empty(rows, dtype=torch.float32, device=x.device)
            _bag_ce_fwd_kernel[(rows,)](x, logz, vocab, BLOCK_V=block_v)
            # target logits: one gather of the s labels per row
            target_logits = x.gather(1, targets).float()
            # per-offset mean over valid (batch, bag) entries, then mean over offsets
            per_offset = ((logz[:, None] - target_logits) * valid).sum(0) / counts
            ctx.save_for_backward(x, targets, valid, counts, logz)
            ctx.bag_size = bag_size
            ctx.block_v = block_v
            ctx.logits_shape = logits.shape
            return per_offset.sum() / bag_size

        @staticmethod
        def backward(ctx, grad_output):
            x, targets, valid, counts, logz = ctx.saved_tensors
            bag_size, block_v = ctx.bag_size, ctx.block_v
            rows, vocab = x.shape
            grad_scalar = grad_output.float() / bag_size
            # each offset o contributes grad_scalar/count_o to every valid row
            coef = ((valid / counts).sum(1) * grad_scalar).contiguous()
            # weight of the one-hot subtraction for (row, offset)
            weights = ((grad_scalar / counts) * valid).to(torch.float32).contiguous()
            grad = torch.empty_like(x)
            _bag_ce_bwd_kernel[(rows,)](
                x, logz, coef, targets, weights, grad, vocab,
                S=bag_size, BLOCK_V=block_v,
            )
            return grad.view(ctx.logits_shape), None, None, None, None, None


def _block_v(vocab: int, cap: int = 4096) -> int:
    block = 256
    while block < vocab and block < cap:
        block *= 2
    return block


def next_bag_loss(logits: Tensor, next_token_labels: Tensor) -> Tensor:
    """Fused drop-in for `snippets.next_bag_loss` (same contract, same values)."""
    if logits.ndim != 3:
        raise ValueError("expected logits shaped [batch, num_bags, vocab]")
    batch, num_bags, vocab = logits.shape
    label_batch, raw_length = next_token_labels.shape
    if label_batch != batch or not num_bags or not raw_length or raw_length % num_bags:
        raise ValueError("expected one row of equally sized label bags per logits row")
    bag_size = raw_length // num_bags
    if bag_size == 1 or not (logits.is_cuda and HAVE_TRITON):
        return _reference_next_bag_loss(logits, next_token_labels)

    shift = bag_size - 1
    aligned = F.pad(next_token_labels, (0, shift), value=-100)[:, shift:]
    targets = aligned.reshape(batch * num_bags, bag_size)
    valid = (targets >= 0).to(torch.float32)
    counts = valid.sum(0).clamp_min(1.0)
    return _BagCE.apply(
        logits, targets.clamp_min(0), valid, counts, bag_size, _block_v(vocab)
    )
