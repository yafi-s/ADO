"""The same optimiser as Salmon's muon.MuonAdamW (muon.py is unchanged, byte for byte), stepped with fewer kernel launches.

FastMuonAdamW subclasses MuonAdamW: the same parameter groups, hyper-parameters and state layout (momentum_buffer;
step, exp_avg, exp_avg_sq), so a state_dict from either class loads into the other. Only step() differs:
  * Muon: momentum and Nesterov lerps as foreach ops; the Newton-Schulz iteration batched over all matrices of the same
    orientation-normalised shape (S has three: 384x384, 384x1152 and its transpose, which Newton-Schulz transposes to
    384x1152 anyway), with the same coefficients, bf16 and normalisation as muon._zeropower_ns5_impl; weight decay
    and the update as foreach ops with the same per-shape RMS scale.
  * AdamW: the per-parameter loop as foreach ops, the same formulas in the same order.
The elementwise parts are bit-identical to the loop. A batched bf16 matmul can differ from the single-matrix one in the
last bit (different GEMM kernels / split-K); test_equiv.py reports how far the updates differ.
"""
import math
from collections import defaultdict

import torch

from .muon import MuonAdamW


@torch.no_grad()
def ns5_batched(X, steps=5, norm=None):
    """Newton-Schulz on a stack of matrices X (n, r, c) with r <= c, bf16 in, bf16 out; muon._zeropower_ns5_impl's
    maths per matrix. norm (n,) bf16: each matrix's Frobenius norm as the original takes it (a full reduction of the
    bf16 matrix in its own memory order, so the normalisation is bit-identical); None: one batched norm (may differ
    in the last bf16 bit)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    if norm is None:
        norm = torch.linalg.vector_norm(X, dim=(1, 2), keepdim=True)
    else:
        norm = norm.view(-1, 1, 1)
    X = X / (norm + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


class FastMuonAdamW(MuonAdamW):
    exact_norm = True
    batched_ns = True       # False: muon.py's own per-matrix Newton-Schulz (bit-identical updates, more launches)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["kind"] == "muon":
                self._muon(group)
            else:
                self._adamw(group)
        return loss

    def _muon(self, group):
        lr, wd = group["lr"], group["weight_decay"]
        beta, nesterov, ns_steps = group["momentum"], group["nesterov"], group["ns_steps"]
        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            return
        grads = [p.grad for p in params]
        bufs = []
        for p, g in zip(params, grads):
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(g)
            bufs.append(state["momentum_buffer"])
        torch._foreach_lerp_(bufs, grads, 1.0 - beta)
        updates = torch._foreach_lerp(grads, bufs, beta) if nesterov else bufs
        # batch by the shape Newton-Schulz works on (wide orientation) and by dtype / device
        by = defaultdict(list)
        for i, p in enumerate(params):
            r, c = p.shape
            key = ((min(r, c), max(r, c)), updates[i].dtype, updates[i].device)
            by[key].append(i)
        if not self.batched_ns:
            import muon as _m
            for i, p in enumerate(params):
                orth = _m._zeropower_ns5_impl(updates[i], steps=ns_steps)
                rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * rms_scale)
            return
        for (_, _, _), idx in by.items():
            Gb = [updates[i].bfloat16() for i in idx]
            norm = torch.stack([g.norm() for g in Gb]) if self.exact_norm else None
            X = torch.stack([g.T if params[i].shape[0] > params[i].shape[1] else g for g, i in zip(Gb, idx)])
            O = ns5_batched(X, ns_steps, norm)
            orth = [(O[j].T if params[i].shape[0] > params[i].shape[1] else O[j]).to(updates[i].dtype)
                    for j, i in enumerate(idx)]
            ps = [params[i] for i in idx]
            # rms scale depends on max(rows, cols) only: the same within a batch
            rms_scale = 0.2 * math.sqrt(max(ps[0].shape[0], ps[0].shape[1]))
            if wd != 0.0:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            torch._foreach_add_(ps, orth, alpha=-lr * rms_scale)

    def _adamw(self, group):
        lr, wd = group["lr"], group["weight_decay"]
        beta1, beta2 = group["betas"]
        eps = group["eps"]
        by_step = defaultdict(lambda: ([], [], [], []))
        for p in group["params"]:
            g = p.grad
            if g is None:
                continue
            state = self.state[p]
            if len(state) == 0:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            ps, gs, m1, m2 = by_step[(state["step"], p.device, p.dtype)]
            ps.append(p); gs.append(g); m1.append(state["exp_avg"]); m2.append(state["exp_avg_sq"])
        for (t, _, _), (ps, gs, m1, m2) in by_step.items():
            torch._foreach_lerp_(m1, gs, 1.0 - beta1)
            torch._foreach_mul_(m2, beta2)
            torch._foreach_addcmul_(m2, gs, gs, value=1.0 - beta2)
            bc1 = 1.0 - beta1 ** t
            bc2 = 1.0 - beta2 ** t
            step_size = lr / bc1
            denom = torch._foreach_sqrt(m2)
            torch._foreach_div_(denom, math.sqrt(bc2))
            torch._foreach_add_(denom, eps)
            if wd != 0.0:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            torch._foreach_addcdiv_(ps, m1, denom, value=-step_size)
