#!/usr/bin/env python3
"""BOPS-H (GP with Mallows kernel, EI by local search) for the keyboard
layout application: QAPLIB bur26a, minimisation of the cost.

Algorithm, as in ../qap_synthetic/qap_mallows.py (Deshwal et al., AAAI 2022):
1. Initial design: --n_init uniform random keyboards, or the R designs of
   --init_file.
2. Each iteration: GP on the Kendall features of the evaluated keyboards,
   response -cost standardised, Mallows kernel
   k(x, x') = exp(-lambda ||phi(x) - phi(x')||^2), constant mean, noise fixed
   at --noise; lambda and the mean fitted by maximum marginal likelihood.
3. Next keyboard: maximiser of Expected Improvement, by best-improvement
   local search over the 325 swaps of two positions, from --restarts uniform
   random keyboards, at most --max_steps steps each. If it was already
   evaluated, a random unseen keyboard is evaluated instead.

With the normalised Kendall features, ||phi(x) - phi(x')||^2 = 4 d_K / N
(N = 325), so k = exp(-psi d_K) with psi = 4 lambda / N: the exponential
covariance in Kendall distance of the R experiment (psi = 1 / range). The
trace records lambda and psi of every iteration.

Changes with respect to qap_mallows.py; the method is the same:
1. The kernel uses gpytorch's covar_dist, so batch and diagonal calls have
   the right shapes.
2. The marginal likelihood uses the model's own likelihood (the original
   builds a second one, so the noise it fits is not the one that predicts).
3. EI is computed in log space (log EI, Ament et al., NeurIPS 2023): same
   maximiser, no underflow to 0 far from the incumbent. The posterior is
   computed directly from the fitted GP, so all restarts and all swaps of a
   local-search step are scored in one call (the original scores one
   keyboard per call).
4. fit_gpytorch_mll replaces fit_gpytorch_model, removed from BoTorch.

Outputs: see keyboard_common.py. Usage and Apple GPU notes: README.md.
"""

import os

# Operations without an MPS kernel run on the CPU instead of raising an
# error. Set before torch is imported; no effect on CPU runs.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import math
import time
import warnings

import botorch
import gpytorch
import numpy as np
import torch
from botorch.exceptions.errors import ModelFittingError
from botorch.exceptions.warnings import InputDataWarning
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import Kernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
from linear_operator.utils.cholesky import psd_safe_cholesky

import keyboard_common as kc

METHOD = "BOPS-H"
LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)
SQRT2 = math.sqrt(2)


class MallowsKernel(Kernel):
    """k(x, x') = exp(-lambda ||x - x'||^2) on Kendall features (BOPS-H).
    `lengthscale` holds lambda and multiplies, as in the original code."""

    has_lengthscale = True

    def forward(self, x1, x2, diag=False, **params):
        root = self.lengthscale.sqrt()
        return torch.exp(-self.covar_dist(x1 * root, x2 * root, diag=diag,
                                          square_dist=True))


class KendallFeatures:
    """Torch version of kc.kendall_features_np for integer tensors (..., n)."""

    def __init__(self, n, dtype, device):
        I, J = kc.kendall_pairs(n)
        self.I = torch.as_tensor(I, device=device)
        self.J = torch.as_tensor(J, device=device)
        self.N = len(I)
        self.c = 1.0 / math.sqrt(self.N)
        self.dtype = dtype

    def __call__(self, x):
        upper = x[..., self.I] > x[..., self.J]
        return upper.to(self.dtype) * (2 * self.c) - self.c


def fit_gp(F, y, noise):
    """SingleTaskGP fitted by maximum marginal likelihood. Returns the model,
    whether the fit succeeded and the number of warnings it raised."""
    likelihood = GaussianLikelihood(noise_constraint=GreaterThan(1e-6))
    model = SingleTaskGP(F, y.unsqueeze(-1), likelihood=likelihood,
                         covar_module=MallowsKernel(), outcome_transform=None)
    model.to(F)
    likelihood.noise = noise
    likelihood.noise_covar.raw_noise.requires_grad_(False)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("ignore", InputDataWarning)
        try:
            fit_gpytorch_mll(mll)
            ok = True
        except ModelFittingError:
            ok = False  # keep the initial hyperparameters for this iteration
    model.eval()
    return model, ok, len(caught)


class Posterior:
    """Posterior of the latent function at the fitted hyperparameters (no
    observation noise, as BoTorch's EI): mean and standard deviation at a
    batch of feature vectors, without forming their joint covariance."""

    def __init__(self, model, F):
        with torch.no_grad():
            self.kernel = model.covar_module
            self.F = F
            self.mean = model.mean_module.constant.detach()
            eye = torch.eye(len(F), dtype=F.dtype, device=F.device)
            K = self.kernel(F, F).to_dense() + model.likelihood.noise.detach() * eye
            self.L = psd_safe_cholesky(K)
            resid = (model.train_targets - self.mean).unsqueeze(-1)
            self.alpha = torch.cholesky_solve(resid, self.L)

    def __call__(self, G):
        with torch.no_grad():
            Ks = self.kernel(G, self.F).to_dense()  # (B, n)
            mu = self.mean + (Ks @ self.alpha).squeeze(-1)
            v = torch.linalg.solve_triangular(self.L, Ks.mT, upper=False)
            var = (1.0 - (v * v).sum(0)).clamp_min(1e-12)  # k(x, x) = 1
        return mu, var.sqrt()


def log_h(u):
    """log(phi(u) + u Phi(u)), so that log EI = log_h(u) + log(sigma) with
    u = (mu - best_f) / sigma. For u < -1, h(u) = phi(u) (1 - |u| R(|u|)),
    R the Mills ratio sqrt(pi/2) erfcx(|u| / sqrt(2)); beyond `big`, where
    1 - |u| R loses precision, the asymptote h ~ phi(u) / u^2 is used."""
    eps = torch.finfo(u.dtype).eps
    big = (3.0 / eps) ** 0.25
    up = u.clamp_min(-1.0)
    h_up = torch.exp(-0.5 * up * up - LOG_SQRT_2PI) + up * 0.5 * torch.erfc(-up / SQRT2)
    a = (-u).clamp_min(1.0)
    w = a * math.sqrt(math.pi / 2) * torch.special.erfcx(a / SQRT2)
    tail = torch.where(a < big, torch.log1p(-w.clamp_max(1 - eps)), -2.0 * torch.log(a))
    lower = -0.5 * a * a - LOG_SQRT_2PI + tail
    return torch.where(u > -1.0, torch.log(h_up), lower)


def local_search(score, feats, starts, max_steps):
    """Best-improvement local search over swaps of two positions, from every
    row of `starts` at once (EI_local_search of qap_mallows.py, batched over
    restarts and swaps). Returns the best keyboard and its score."""
    I, J = feats.I, feats.J
    M = I.numel()
    cols = torch.arange(M, device=starts.device)
    cur = starts.clone()
    val = score(feats(cur))
    active = torch.ones(len(cur), dtype=torch.bool, device=cur.device)
    for _ in range(max_steps):
        idx = active.nonzero().squeeze(-1)
        if idx.numel() == 0:
            break
        x = cur[idx]                                 # (r, n)
        nb = x.unsqueeze(1).repeat(1, M, 1)          # (r, M, n): all swaps
        nb[:, cols, I] = x[:, J]
        nb[:, cols, J] = x[:, I]
        v = score(feats(nb).reshape(-1, feats.N)).reshape(len(idx), M)
        best_v, best_k = v.max(dim=1)
        better = best_v > val[idx]
        up = idx[better]
        cur[up] = nb[better, best_k[better]]
        val[up] = best_v[better]
        active[idx[~better]] = False                 # local maximum reached
    k = int(val.argmax())
    return cur[k], float(val[k])


def resolve_device(name, dtype):
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS is not available (needs arm64 Python and a PyTorch build with MPS)")
    dtype = dtype or ("float32" if name == "mps" else "float64")
    if name == "mps" and dtype == "float64":
        raise SystemExit("MPS has no float64: use --dtype float32 or --device cpu")
    return name, dtype


def run_one(run, cfg):
    tag = f"[{cfg.label} run {run:02d}]"
    if kc.RunRecorder.is_complete(cfg.out_path, run) and not cfg.overwrite:
        print(f"{tag} already completed, skipped (--overwrite to redo)", flush=True)
        return
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    warnings.filterwarnings("ignore", category=InputDataWarning)
    device, dtype = torch.device(cfg.device), getattr(torch, cfg.dtype)
    kb = kc.Keyboard()
    seed = kc.run_seed(cfg, run)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    feats = KendallFeatures(kb.n, dtype, device)

    X0 = kc.initial_design(cfg, run, kb, rng)
    rec = kc.RunRecorder(cfg.out_path, run, kb.n,
                         extra_cols=("fit_ok", "fit_warnings", "lambda", "psi", "mean", "log_ei"))
    costs = [kb.cost(x) for x in X0]
    for x, c in zip(X0, costs):
        rec.add_eval(0, "init", x, c)
    i_best = int(np.argmin(costs))
    best_x, best_c = X0[i_best], costs[i_best]
    rec.add_trace(0, best_c, kb.gap(best_c), best_x)
    rec.flush()
    seen = {kc.key(x) for x in X0}
    train_x = torch.as_tensor(np.asarray(X0), device=device)

    meta = kc.base_meta(cfg, run, seed, METHOD, len(X0))
    meta.update({"device": cfg.device, "dtype": cfg.dtype, "restarts": cfg.restarts,
                 "max_steps": cfg.max_steps, "noise": cfg.noise,
                 "torch": torch.__version__, "gpytorch": gpytorch.__version__,
                 "botorch": botorch.__version__})
    rec.write_meta(meta)
    start = time.time()
    for it in range(1, cfg.iterations + 1):
        t0 = time.perf_counter()
        y = -torch.as_tensor(costs, dtype=dtype, device=device)
        sd = y.std()
        y = (y - y.mean()) / (sd if sd > 0 else 1.0)
        F = feats(train_x)
        model, fit_ok, n_warn = fit_gp(F, y, cfg.noise)
        post = Posterior(model, F)
        best_f = y.max()

        def score(G):
            mu, sigma = post(G)
            return log_h((mu - best_f) / sigma) + sigma.log()

        starts = torch.as_tensor(kc.random_permutations(rng, kb.n, cfg.restarts), device=device)
        x_t, acq = local_search(score, feats, starts, cfg.max_steps)
        x_new, source = x_t.cpu().numpy(), "acq"
        if kc.key(x_new) in seen:
            x_new, source = kc.random_permutations(rng, kb.n, 1, exclude=seen)[0], "random"
        c = kb.cost(x_new)
        costs.append(c)
        seen.add(kc.key(x_new))
        train_x = torch.cat([train_x, torch.as_tensor(x_new, device=device).unsqueeze(0)])
        if c < best_c:
            best_x, best_c = x_new, c

        lam = model.covar_module.lengthscale.item()
        seconds = time.perf_counter() - t0
        rec.add_eval(it, source, x_new, c)
        rec.add_trace(it, best_c, kb.gap(best_c), best_x, y=c, source=source, seconds=seconds,
                      fit_ok=fit_ok, fit_warnings=n_warn, **{"lambda": lam},
                      psi=4 * lam / feats.N, mean=model.mean_module.constant.item(),
                      log_ei=acq)
        rec.flush()
        print(f"{tag} it {it:3d}/{cfg.iterations}  y {c:,.0f}  best {best_c:,.0f} "
              f"({kb.gap(best_c):.3f}%)  {source}  {seconds:.2f} s", flush=True)

    meta.update({"time": time.time() - start, "end": time.time(), "completed": True})
    rec.write_meta(meta)
    print(f"{tag} done: best {best_c:,.0f} ({kb.gap(best_c):.3f}%), {meta['time']:.1f} s",
          flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="BOPS-H on the keyboard layout problem (QAPLIB bur26a)")
    kc.add_common_args(parser, default_label=METHOD)
    parser.add_argument("--device", choices=["cpu", "mps", "auto"], default="cpu",
                        help="cpu (default), mps (Apple GPU) or auto (mps if available)")
    parser.add_argument("--dtype", choices=["float32", "float64"], default=None,
                        help="default float64 on cpu, float32 on mps (MPS has no float64)")
    parser.add_argument("--restarts", type=int, default=11,
                        help="local-search starting points per iteration (default 11, as BOPS)")
    parser.add_argument("--max_steps", type=int, default=100,
                        help="maximum local-search steps per start (default 100, as BOPS)")
    parser.add_argument("--noise", type=float, default=1e-4,
                        help="fixed noise variance of the standardised response (default 1e-4, as BOPS)")
    cfg = kc.finish_args(parser.parse_args())
    cfg.device, cfg.dtype = resolve_device(cfg.device, cfg.dtype)
    print(f"{METHOD}: runs {cfg.runs}, {cfg.iterations} iterations, device {cfg.device} "
          f"({cfg.dtype}), {cfg.workers} worker(s), output {cfg.out_path}", flush=True)
    kc.execute(run_one, cfg)


if __name__ == "__main__":
    main()
