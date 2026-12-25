"""Parity and speed check for `triton_bag_ce.next_bag_loss` vs `snippets.py`.

    python bench_triton_bag_ce.py                # parity + 3B recipe shape
    python bench_triton_bag_ce.py --bs 4 --iters 2   # smaller GPU

Part 1 checks loss and logit gradients against the reference on several
shapes, including repeated targets, a partial final target bag (labels padded
with -100), bag_size 2/3/6 and bfloat16 logits. Part 2 reports median fwd+bwd
time and peak allocated memory for the reference (eager and compiled), the
fused kernel, and plain next-token CE as the baseline. The default shape
(batch 16, 2048 bags, V=128256, s=6) is the 3B recipe's per-rank shape
(global batch 1024 over 64 ranks); scale --bs to your GPU.

Exits non-zero if any parity check fails.
"""

import argparse

import torch
import torch.nn.functional as F

import triton_bag_ce
import snippets


def parity_check(tag, bs, bags, vocab, bag_size, dtype=torch.float32):
    torch.manual_seed(0)
    logits = torch.randn(bs, bags, vocab, device="cuda", dtype=dtype)
    labels = torch.randint(0, vocab, (bs, bags * bag_size), device="cuda")
    # final target bag is partial: the last label slot of every row is masked
    labels[:, -1] = -100
    if bag_size > 2:
        # repeated targets inside a row: two offsets share one token id
        labels[:, -2] = labels[:, -3]

    ref_logits = logits.detach().clone().requires_grad_(True)
    ref = snippets.next_bag_loss(ref_logits, labels)
    ref.backward()

    tri_logits = logits.detach().clone().requires_grad_(True)
    tri = triton_bag_ce.next_bag_loss(tri_logits, labels)
    tri.backward()

    loss_diff = abs(ref.item() - tri.item())
    grad_diff = (
        (ref_logits.grad.float() - tri_logits.grad.float()).abs().max()
        / ref_logits.grad.float().abs().max()
    ).item()
    ok = loss_diff < 1e-4 and grad_diff < 1e-3
    print(
        f"[parity {tag}] ref {ref.item():.8f} triton {tri.item():.8f} "
        f"|dloss|={loss_diff:.2e} grad_rel={grad_diff:.2e} "
        f"{'PASS' if ok else 'FAIL'}",
        flush=True,
    )
    return ok


def bench(name, fn, logits0, labels, iters):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x = logits0.detach().clone().requires_grad_(True)
    try:
        for _ in range(max(2, iters)):
            x.grad = None
            fn(x, labels).backward()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            x.grad = None
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn(x, labels).backward()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        times.sort()
        print(
            f"{name:28s} median {times[len(times) // 2]:7.2f} ms  "
            f"min {times[0]:7.2f}  peak {torch.cuda.max_memory_allocated() / 2**30:5.1f} GiB",
            flush=True,
        )
    except torch.cuda.OutOfMemoryError:
        print(f"{name:28s} OOM (skipped on this GPU)", flush=True)
    finally:
        del x
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--slots", type=int, default=2048,
                        help="model positions (bags) per sequence")
    parser.add_argument("--vocab", type=int, default=128256)
    parser.add_argument("--bag-size", type=int, default=6)
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the parity and timing check")
    print(f"triton={triton_bag_ce.HAVE_TRITON} torch={torch.__version__}", flush=True)

    fails = 0
    fails += not parity_check("s=2 fp32", 2, 8, 97, 2)
    fails += not parity_check("s=3 fp32", 2, 5, 131, 3)
    fails += not parity_check("s=6 fp32", 2, 4, 97, 6)
    fails += not parity_check("s=6 bf16", 2, 4, 97, 6, dtype=torch.bfloat16)
    fails += not parity_check("s=1 fallback", 2, 4, 97, 1)
    print(f"PARITY {'PASS' if fails == 0 else 'FAIL'}", flush=True)
    if fails:
        raise SystemExit(1)
    if args.skip_bench:
        return

    bs, slots, vocab, bag_size = args.bs, args.slots, args.vocab, args.bag_size
    print(
        f"\nshape: bs={bs} bags={slots} V={vocab} s={bag_size} "
        f"rows={bs * slots} iters={args.iters}",
        flush=True,
    )
    logits0 = torch.randn(bs, slots, vocab, device="cuda", dtype=torch.bfloat16)
    labels = torch.randint(0, vocab, (bs, slots * bag_size), device="cuda")
    labels[:, -1] = -100
    labels_ntp = torch.randint(0, vocab, (bs, slots), device="cuda")

    def ntp_ce(x, y):
        return F.cross_entropy(x.flatten(0, 1).float(), y.flatten(0, 1))

    bench("ntp_ce compiled (baseline)", torch.compile(ntp_ce), logits0, labels_ntp, args.iters)
    bench("reference eager", snippets.next_bag_loss, logits0, labels, args.iters)
    bench("reference compiled", torch.compile(snippets.next_bag_loss), logits0, labels, args.iters)
    bench("triton_bag_ce (fused)", triton_bag_ce.next_bag_loss, logits0, labels, args.iters)


if __name__ == "__main__":
    main()
