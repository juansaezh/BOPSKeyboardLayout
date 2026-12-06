"""Shared code of the BOPS keyboard layout application (QAPLIB bur26a).

Conventions are those of SymmetricGroupExperiments/keyboard-experiment.R, so
the outputs can be read and plotted next to the R results:

1. A keyboard is a permutation s of the n = 26 positions. Its cost is
   sum_ij A[i, j] * B[s[i], s[j]], with A and B the first and second matrices
   of bur26a.dat (R: sum(A * B[s, s])). Internally s is 0-based; every output
   file stores it 1-based, as in R.
2. A run starts from an initial design (iteration 0) and adds one evaluated
   keyboard per iteration. `cost` at iteration t is the best cost among the
   initial design and the first t added keyboards (R: data$cost).
3. Each run writes three files to <out_dir>/<label>/:
     run_XX_trace.csv  one row per iteration 0..T: best cost so far, best
                       keyboard so far (b1..bn), cost of the keyboard added
                       (y), its origin (source), seconds, method columns;
     run_XX_evals.csv  one row per evaluated keyboard (x1..xn) and its cost;
     run_XX_meta.csv   one row: seed, settings, versions, `time` (seconds of
                       the BO iterations, as R's data$time), start and end
                       (epoch seconds) and `completed`.
   bops_to_rds.R turns them into the R results structure.
"""

import csv
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CSDP_DIR = HERE.parent / "csdp-master"
INSTANCE = HERE / "bur26a.dat"
SOLUTION = HERE / "bur26a.sln"


# Instance ---------------------------------------------------------------------

def read_qaplib(path):
    """A and B of a QAPLIB .dat file (both read row by row, as R's readQAPLIB)."""
    d = np.array(Path(path).read_text().split(), dtype=float)
    n = int(d[0])
    A = d[1:1 + n * n].reshape(n, n)
    B = d[1 + n * n:1 + 2 * n * n].reshape(n, n)
    return A, B


def read_solution(path):
    """Optimal cost and optimal permutation (0-based) of a QAPLIB .sln file."""
    d = Path(path).read_text().split()
    n, optimum = int(d[0]), float(d[1])
    return optimum, np.array(d[2:2 + n], dtype=int) - 1


class Keyboard:
    """bur26a: cost of a keyboard and gap to the known optimum."""

    def __init__(self):
        self.A, self.B = read_qaplib(INSTANCE)
        self.n = self.A.shape[0]
        self.optimum, self.opt_perm = read_solution(SOLUTION)
        # The cost of the published optimum must be the published value;
        # otherwise the cost convention differs from QAPLIB and from R.
        check = self.cost(self.opt_perm)
        if not math.isclose(check, self.optimum, rel_tol=1e-12):
            raise RuntimeError(f"cost of bur26a.sln is {check}, not {self.optimum}: "
                               "cost convention does not match QAPLIB/R")

    def cost(self, perm):
        p = np.asarray(perm, dtype=int)
        return float((self.A * self.B[np.ix_(p, p)]).sum())

    def gap(self, cost):
        """Cost above the optimum, in % (the y axis of R's plot_gap)."""
        return 100.0 * (cost - self.optimum) / self.optimum


# Kendall features ---------------------------------------------------------------

def kendall_pairs(n):
    """Position pairs (i, j), i < j, in the order of BOPS's featurize."""
    return np.triu_indices(n, k=1)


def kendall_features_np(X):
    """phi(x)_ij = +c if x[i] > x[j] else -c (i < j), c = 1 / sqrt(n(n-1)/2):
    featurize of the BOPS code, for an (m, n) integer array. For two
    keyboards, ||phi(x) - phi(y)||^2 = 4 d_K(x, y) / N, with d_K the Kendall
    distance of symmetricGroupGP::kendall_distance and N = n(n-1)/2."""
    X = np.atleast_2d(np.asarray(X))
    I, J = kendall_pairs(X.shape[1])
    c = 1.0 / math.sqrt(len(I))
    return np.where(X[:, I] > X[:, J], c, -c)


# Designs --------------------------------------------------------------------------

def key(x):
    return tuple(int(v) for v in x)


def random_permutations(rng, n, k, exclude=None):
    """k distinct uniform random permutations of 0..n-1, none in `exclude`."""
    out, seen = [], set(exclude) if exclude else set()
    while len(out) < k:
        x = rng.permutation(n)
        if key(x) not in seen:
            seen.add(key(x))
            out.append(x)
    return np.stack(out)


def load_init_file(path, kb):
    """Initial designs exported from R: CSV with columns run, p1..pn (1-based
    keyboards, one row per site) and optionally cost. Returns {run: (m, n)
    0-based array}. If cost is present it must match Keyboard.cost."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    pcols = [f"p{k}" for k in range(1, kb.n + 1)]
    missing = [c for c in ["run", *pcols] if rows and c not in rows[0]]
    if not rows or missing:
        raise ValueError(f"{path}: empty or missing columns {missing}")
    designs = {}
    for line, row in enumerate(rows, start=2):
        x = np.array([int(float(row[c])) for c in pcols]) - 1
        if not np.array_equal(np.sort(x), np.arange(kb.n)):
            raise ValueError(f"{path}, line {line}: not a permutation of 1..{kb.n}")
        cost = row.get("cost", "")
        if cost not in ("", "NA") and not math.isclose(kb.cost(x), float(cost), rel_tol=1e-9):
            raise ValueError(f"{path}, line {line}: cost {cost} in the file, "
                             f"{kb.cost(x)} here: keyboard convention differs")
        designs.setdefault(int(float(row["run"])), []).append(x)
    return {r: np.stack(v) for r, v in designs.items()}


def initial_design(cfg, run, kb, rng):
    if cfg.init_file:
        return load_init_file(cfg.init_file, kb)[run]
    return random_permutations(rng, kb.n, cfg.n_init)


# Output ---------------------------------------------------------------------------

def _fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "NA"
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return str(v)


def _write_csv(path, cols, rows):
    """Writes to a temporary file and renames it, so an interrupted run never
    leaves a truncated CSV."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for row in rows:
            w.writerow([_fmt(row.get(c)) for c in cols])
    os.replace(tmp, path)


class RunRecorder:
    """Trace, evaluations and metadata of one run (see module docstring)."""

    def __init__(self, out_path, run, n, extra_cols=()):
        self.dir = Path(out_path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.run, self.n = run, n
        self.prefix = f"run_{run:02d}"
        self.trace_cols = ["run", "iteration", "cost", "gap", "y", "source", "seconds",
                           *extra_cols, *[f"b{k}" for k in range(1, n + 1)]]
        self.eval_cols = ["run", "eval", "iteration", "source", "cost",
                          *[f"x{k}" for k in range(1, n + 1)]]
        self.trace, self.evals = [], []

    @staticmethod
    def is_complete(out_path, run):
        meta = Path(out_path) / f"run_{run:02d}_meta.csv"
        if not meta.exists():
            return False
        with open(meta, newline="") as f:
            rows = list(csv.DictReader(f))
        return bool(rows) and rows[0].get("completed") == "TRUE"

    def add_eval(self, iteration, source, x, cost):
        row = {"run": self.run, "eval": len(self.evals) + 1, "iteration": iteration,
               "source": source, "cost": cost}
        row.update({f"x{k + 1}": int(v) + 1 for k, v in enumerate(x)})
        self.evals.append(row)

    def add_trace(self, iteration, best_cost, gap, best_x, y=None, source=None,
                  seconds=None, **extra):
        row = {"run": self.run, "iteration": iteration, "cost": best_cost, "gap": gap,
               "y": y, "source": source, "seconds": seconds, **extra}
        row.update({f"b{k + 1}": int(v) + 1 for k, v in enumerate(best_x)})
        self.trace.append(row)

    def flush(self):
        _write_csv(self.dir / f"{self.prefix}_trace.csv", self.trace_cols, self.trace)
        _write_csv(self.dir / f"{self.prefix}_evals.csv", self.eval_cols, self.evals)

    def write_meta(self, meta):
        _write_csv(self.dir / f"{self.prefix}_meta.csv", list(meta), [meta])


def base_meta(cfg, run, seed, method, n_init):
    return {"run": run, "label": cfg.label, "method": method, "seed": seed,
            "n_init": n_init, "iterations": cfg.iterations,
            "init": cfg.init_file or "random", "threads": cfg.threads,
            "time": None, "start": time.time(), "end": None, "completed": False}


# Command line and parallel runs -----------------------------------------------------

def parse_runs(spec):
    """'1-20' or '1,3,5-7' -> sorted list of 1-based run numbers."""
    runs = set()
    for part in str(spec).split(","):
        a, _, b = part.strip().partition("-")
        runs.update(range(int(a), int(b or a) + 1))
    return sorted(runs)


def add_common_args(parser, default_label):
    parser.add_argument("--runs", default="1-20",
                        help="runs to do, 1-based as in R: '1-20', '1,3,5-7' (default 1-20)")
    parser.add_argument("--iterations", type=int, default=100,
                        help="BO iterations after the initial design (default 100; R uses 180)")
    parser.add_argument("--n_init", type=int, default=100,
                        help="size of the random initial design (default 100; R uses 20; "
                             "ignored with --init_file)")
    parser.add_argument("--init_file", default=None,
                        help="CSV of initial designs exported from R (columns run, cost, p1..p26)")
    parser.add_argument("--seed", type=int, default=2026,
                        help="run r uses seed + r (default 2026)")
    parser.add_argument("--out_dir", default=str(HERE / "results"),
                        help="results folder (default keyboard_layout/results)")
    parser.add_argument("--label", default=default_label,
                        help=f"subfolder of out_dir and setting name in R (default {default_label})")
    parser.add_argument("--workers", type=int, default=1,
                        help="runs done in parallel, one process each (default 1)")
    parser.add_argument("--threads", type=int, default=None,
                        help="CPU threads per process (default: 1 if workers > 1, else library default)")
    parser.add_argument("--overwrite", action="store_true",
                        help="redo runs already completed (default: skip them)")


def finish_args(cfg):
    cfg.runs = parse_runs(cfg.runs)
    cfg.out_path = str(Path(cfg.out_dir).resolve() / cfg.label)
    if cfg.threads is None and cfg.workers > 1:
        cfg.threads = 1
    kb = Keyboard()  # fails here, before any run, if the instance files are wrong
    if cfg.init_file:
        cfg.init_file = str(Path(cfg.init_file).resolve())
        designs = load_init_file(cfg.init_file, kb)
        missing = [r for r in cfg.runs if r not in designs]
        if missing:
            raise SystemExit(f"{cfg.init_file} has no design for runs {missing}")
    return cfg


def run_seed(cfg, run):
    return cfg.seed + run


def execute(run_one, cfg):
    """Calls run_one(run, cfg) for every run, in cfg.workers processes."""
    if cfg.workers <= 1 or len(cfg.runs) == 1:
        for run in cfg.runs:
            run_one(run, cfg)
        return
    # BLAS libraries read these when a process starts: one thread per worker,
    # so the workers do not compete for the cores.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS"):
        os.environ[var] = str(cfg.threads)
    failed = []
    with ProcessPoolExecutor(max_workers=cfg.workers,
                             mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(run_one, run, cfg): run for run in cfg.runs}
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as err:  # report and continue with the other runs
                failed.append(futures[fut])
                print(f"[{cfg.label} run {futures[fut]:02d}] failed: {err!r}", flush=True)
    if failed:
        raise SystemExit(f"failed runs: {sorted(failed)}")
