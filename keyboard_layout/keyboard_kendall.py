#!/usr/bin/env python3
"""BOPS-T (Bayesian linear model on Kendall features, Thompson sampling, SDP
acquisition in MATLAB) for the keyboard layout application: QAPLIB bur26a,
minimisation of the cost.

Algorithm, as in ../qap_synthetic/qap_kendall.py (Deshwal et al., AAAI 2022):
1. Initial design: as in keyboard_mallows.py.
2. Each iteration: Kendall features standardised by column, cost
   standardised; theta drawn from the posterior of the Bayesian linear model
   y = X theta + e, theta ~ N(0, I), e ~ N(0, I) (fastmvg, from BOCS).
3. Next keyboard: minimiser of the sampled surrogate
   f(x) = sum_{i<j} b_ij phi_ij(x) over permutations, by the C-SDP relaxation
   of the QAP (run_sdp_keyboard.m, ../csdp-master, ADMM). If it was already
   evaluated, a random unseen keyboard is evaluated instead.

Changes with respect to qap_kendall.py:
1. b_ij = theta_ij / s_ij, s_ij the standard deviation of feature column ij:
   theta is sampled on standardised features, and b is its coefficient on
   the raw features that the SDP sees. The original passes theta unscaled.
2. One MATLAB engine per process, started once (the original starts one per
   iteration), and the matrices go to MATLAB as arguments, not through a
   shared bo_qap.mat, so parallel runs cannot overwrite each other's input.
3. MATLAB's random generator (used to connect the clique graph and in the
   stochastic projection to a permutation) is seeded per run.

Needs MATLAB with the MATLAB Engine API for Python (pip package matlabengine
of the same release). Runs on the CPU only. Outputs: see keyboard_common.py.
"""

import argparse
import io
import time

import numpy as np

import keyboard_common as kc

METHOD = "BOPS-T"
_ENGINE = None


def matlab_engine(threads):
    """MATLAB engine of this process, started on first use."""
    global _ENGINE
    if _ENGINE is None:
        import matlab.engine
        _ENGINE = matlab.engine.start_matlab()
        _ENGINE.addpath(str(kc.HERE), nargout=0)
        _ENGINE.addpath(str(kc.CSDP_DIR), nargout=0)
        if threads:
            _ENGINE.maxNumCompThreads(float(threads), nargout=0)
    return _ENGINE


def fastmvg(Phi, alpha, d, rng):
    """Draw from N(S Phi' alpha, S), S = inv(Phi' Phi + inv(D)), D = diag(d)
    (fastmvg of qap_kendall.py, from BOCS; Bhattacharya et al., 2016)."""
    n, p = Phi.shape
    u = rng.standard_normal(p) * np.sqrt(d)
    delta = rng.standard_normal(n)
    v = Phi @ u + delta
    Dpt = Phi.T * d[:, None]
    w = np.linalg.solve(Phi @ Dpt + np.eye(n), alpha - v)
    return u + Dpt @ w


def sdp_minimiser(eng, coef, sign, maxits):
    """Permutation (0-based) returned by run_sdp_keyboard.m."""
    import matlab
    log = io.StringIO()  # the solver prints its progress; not shown
    x = eng.run_sdp_keyboard(matlab.double(coef.tolist()), matlab.double(sign.tolist()),
                             float(maxits), nargout=1, stdout=log, stderr=log)
    return np.asarray(x, dtype=float).ravel().astype(int) - 1


def run_one(run, cfg):
    tag = f"[{cfg.label} run {run:02d}]"
    if kc.RunRecorder.is_complete(cfg.out_path, run) and not cfg.overwrite:
        print(f"{tag} already completed, skipped (--overwrite to redo)", flush=True)
        return
    kb = kc.Keyboard()
    n = kb.n
    seed = kc.run_seed(cfg, run)
    rng = np.random.default_rng(seed)
    eng = matlab_engine(cfg.threads)
    eng.rng(float(seed), nargout=0)

    I, J = kc.kendall_pairs(n)
    N = len(I)
    c = 1.0 / np.sqrt(N)
    # sign[k, l] = +c if k < l, -c if k > l. With A = coefficients (upper
    # triangle) and B = sign, trace(A P B P') = sum_{i<j} b_ij sign[x_j, x_i]
    # = sum_{i<j} b_ij phi_ij(x) for P(i, x_i) = 1: the SDP minimises f.
    sign = np.triu(np.full((n, n), c), 1) - np.tril(np.full((n, n), c), -1)

    X0 = kc.initial_design(cfg, run, kb, rng)
    rec = kc.RunRecorder(cfg.out_path, run, n, extra_cols=("ts_value", "sdp_seconds"))
    costs = [kb.cost(x) for x in X0]
    for x, cst in zip(X0, costs):
        rec.add_eval(0, "init", x, cst)
    i_best = int(np.argmin(costs))
    best_x, best_c = X0[i_best], costs[i_best]
    rec.add_trace(0, best_c, kb.gap(best_c), best_x)
    rec.flush()
    seen = {kc.key(x) for x in X0}
    train_x = [np.asarray(x) for x in X0]

    meta = kc.base_meta(cfg, run, seed, METHOD, len(X0))
    meta.update({"device": "cpu", "dtype": "float64", "maxits": cfg.maxits,
                 "numpy": np.__version__, "matlab": eng.version(nargout=1)})
    rec.write_meta(meta)
    start = time.time()
    for it in range(1, cfg.iterations + 1):
        t0 = time.perf_counter()
        X = kc.kendall_features_np(np.stack(train_x))
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1.0  # a pair in the same order in every keyboard
        y = np.asarray(costs)
        y_sd = y.std()
        ys = (y - y.mean()) / (y_sd if y_sd > 0 else 1.0)
        theta = fastmvg((X - mu) / sd, ys, np.ones(N), rng)
        coef = np.zeros((n, n))
        coef[I, J] = theta / sd

        t_sdp = time.perf_counter()
        x_new = sdp_minimiser(eng, coef, sign, cfg.maxits)
        sdp_seconds = time.perf_counter() - t_sdp
        source = "acq"
        if not np.array_equal(np.sort(x_new), np.arange(n)) or kc.key(x_new) in seen:
            x_new, source = kc.random_permutations(rng, n, 1, exclude=seen)[0], "random"
        # Sampled surrogate at the new keyboard, on the standardised cost scale.
        ts_value = float(((kc.kendall_features_np(x_new)[0] - mu) / sd) @ theta)
        cst = kb.cost(x_new)
        costs.append(cst)
        seen.add(kc.key(x_new))
        train_x.append(x_new)
        if cst < best_c:
            best_x, best_c = x_new, cst

        seconds = time.perf_counter() - t0
        rec.add_eval(it, source, x_new, cst)
        rec.add_trace(it, best_c, kb.gap(best_c), best_x, y=cst, source=source,
                      seconds=seconds, ts_value=ts_value, sdp_seconds=sdp_seconds)
        rec.flush()
        print(f"{tag} it {it:3d}/{cfg.iterations}  y {cst:,.0f}  best {best_c:,.0f} "
              f"({kb.gap(best_c):.3f}%)  {source}  {seconds:.2f} s", flush=True)

    meta.update({"time": time.time() - start, "end": time.time(), "completed": True})
    rec.write_meta(meta)
    print(f"{tag} done: best {best_c:,.0f} ({kb.gap(best_c):.3f}%), {meta['time']:.1f} s",
          flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="BOPS-T on the keyboard layout problem (QAPLIB bur26a); needs MATLAB")
    kc.add_common_args(parser, default_label=METHOD)
    parser.add_argument("--maxits", type=int, default=1000,
                        help="maximum ADMM iterations of the SDP (default 1000, as BOPS)")
    cfg = kc.finish_args(parser.parse_args())
    print(f"{METHOD}: runs {cfg.runs}, {cfg.iterations} iterations, {cfg.workers} worker(s), "
          f"output {cfg.out_path}", flush=True)
    kc.execute(run_one, cfg)


if __name__ == "__main__":
    main()
