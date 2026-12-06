# Keyboard layout (QAPLIB bur26a)

BOPS application to the keyboard layout problem of
`SymmetricGroupExperiments/keyboard-experiment.R`: minimise the bur26a cost
`sum(A * B[s, s])` over permutations `s` of 26 positions. Optimum 5,426,670
(`bur26a.sln`).

## Files

1. `keyboard_mallows.py`: BOPS-H (GP with Mallows kernel, EI by local search; PyTorch, GPyTorch, BoTorch).
2. `keyboard_kendall.py` and `run_sdp_keyboard.m`: BOPS-T (Bayesian linear model, Thompson sampling, SDP in MATLAB with `../csdp-master`).
3. `keyboard_common.py`: instance, cost, Kendall features, initial designs, output files, parallel runs.
4. `bops_to_rds.R`: converts the outputs into the R results structure (`.rds`).
5. `bur26a.dat`, `bur26a.sln`: copies of the files used by the R experiment.
6. `environment.yml`: conda environment.

Both scripts check at start-up that the cost of `bur26a.sln` is 5,426,670,
so the cost convention is the one of QAPLIB and of the R code.

## Setup

```bash
conda env create -f environment.yml
conda activate bops
python -c "import platform, torch; print(platform.machine(), torch.__version__, torch.backends.mps.is_available())"
```

The last line must print `arm64` and, for the Apple GPU, `True`.

## Runs

Defaults: 20 runs, initial design of 100 keyboards, 100 iterations (200
evaluations), so `cost` has 101 values per run. The R experiment uses 20
initial keyboards and 180 iterations (181 values): `--n_init 20
--iterations 180` reproduces its design.

```bash
cd keyboard_layout
python keyboard_mallows.py --workers 6                        # BOPS-H, runs 1-20, CPU
python keyboard_mallows.py --runs 1 --iterations 5 --device mps  # short MPS check
python keyboard_kendall.py --workers 4                        # BOPS-T, needs MATLAB
```

Common options: `--runs` (1-based, `1-20`, `1,3,5-7`), `--iterations`,
`--n_init`, `--init_file`, `--seed` (run r uses seed + r), `--out_dir`,
`--label`, `--workers`, `--threads`, `--overwrite` (completed runs are
otherwise skipped, so an interrupted batch can be restarted with the same
command). BOPS-H: `--device cpu|mps|auto`, `--dtype`, `--restarts` (11),
`--max_steps` (100), `--noise` (1e-4). BOPS-T: `--maxits` (1000).

## Same initial designs as R

By default each run starts from 100 uniform random keyboards (as BOPS). To
start from the R designs (`inits`: 5 random centres + 3 Mallows neighbours
each), export them in `keyboard-experiment.R`, after `inits` is created:

```r
inits_df <- do.call(rbind, lapply(seq_along(inits), function(k)
  data.frame(run = k, cost = inits[[k]]$costs,
             setNames(as.data.frame(inits[[k]]$sites), paste0("p", 1:26)))))
write.csv(inits_df, "inits.csv", row.names = FALSE)
```

and run with `--init_file /path/to/inits.csv --iterations 180 --label BOPS-H-Rinit`
(the design size then comes from the file, 20 per run, and `--n_init` is
ignored). The
`cost` column is checked against the Python cost of each keyboard; run k of
BOPS then starts from the same design as run k in R (iteration 0 equal).

## Outputs

Per run, in `results/<label>/`:

1. `run_XX_trace.csv`: iterations 0..T; `cost` (best so far), `gap` (% above the optimum), `y` (cost of the keyboard added), `source` (`acq` or `random`), `seconds`, `b1..b26` (best keyboard so far, 1-based); BOPS-H adds `fit_ok`, `fit_warnings`, `lambda`, `psi`, `mean`, `log_ei`; BOPS-T adds `ts_value`, `sdp_seconds`.
2. `run_XX_evals.csv`: every evaluated keyboard (`x1..x26`, 1-based) with its cost and iteration (0 = initial design).
3. `run_XX_meta.csv`: seed, settings, package versions, `time` (seconds of the BO iterations, as R's `data$time`), `start`, `end`, `completed`.

Conversion to the R structure (named list of methods, each a list of runs
`list(keyboard, cost, time)` with attribute `elapsed`):

```bash
Rscript bops_to_rds.R results
```

writes `results/bops_experiment.rds` and `results/bops_experiment_time.csv`.
In `keyboard-experiment.R`, after the R results are loaded:

```r
bops <- readRDS("/Users/jsaez/GitHub Projects/BOPSKeyboardLayout/keyboard_layout/results/bops_experiment.rds")
plot_gap(c(results_ei, bops), "bops_vs_ei.png", legend_title = "Method")
```

`plot_gap` needs the same number of iterations in every entry: the defaults
give 101 values per run and the R results 181, so combining them with R
needs BOPS runs with `--iterations 180` (or R results with 100 iterations).

## Relation to the R model

With the normalised Kendall features, `||phi(x) - phi(y)||^2 = 4 d_K(x, y) / 325`,
so the Mallows kernel `exp(-lambda ||phi(x) - phi(y)||^2)` is the exponential
covariance `exp(-psi d_K)` with `psi = 4 lambda / 325`, the model of the R
experiment with `psi = 1 / range`. The trace reports `lambda` and `psi` of
each iteration. Differences with the R procedure: BOPS refits the
hyperparameters at every iteration, searches all of S_26 from random
starting keyboards (not candidates near the 10 best sites) and uses EI
(BOPS-H) or Thompson sampling of a linear model (BOPS-T).

## Apple silicon (M2 Pro)

1. Python must be native arm64 (not under Rosetta); MPS needs macOS 12.3 or later and a PyTorch build with MPS.
2. MPS has no float64. `--device mps` runs in float32 (GPyTorch and BoTorch recommend float64: more Cholesky jitter, possible fit failures, counted in `fit_ok` and `fit_warnings`). Runs on different devices are not numerically identical: compare methods run on the same device.
3. `PYTORCH_ENABLE_MPS_FALLBACK=1` is set by the script: operations without an MPS kernel (for example `erfcx`) run on the CPU, with a transfer each time.
4. The problem is small (at most 200 training points, 325 features, 3,575 keyboards scored per local-search step), and the hyperparameter fit runs in SciPy on the CPU, so GPU launch and synchronisation overhead can exceed the gain. CPU float64 is the default; measure both with `--runs 1 --iterations 10` and compare the `seconds` column.
5. Runs are independent: on the CPU, use `--workers 6` (one per performance core of the M2 Pro; `sysctl hw.perflevel0.physicalcpu`) with one thread each. With `--device mps`, all workers share one GPU: use 1 or 2 workers.
6. Do not run the R experiment at the same time: it uses `parallel::detectCores()` workers, and both `time` values would include the contention.
7. BOPS-T uses MATLAB, whose GPU support (Parallel Computing Toolbox) is for NVIDIA CUDA only: it runs on the CPU. Use a native Apple silicon MATLAB (R2023b or later) and the `matlabengine` release matching it. Each worker starts its own MATLAB engine (about 1-2 GB of memory) with `maxNumCompThreads` equal to `--threads`.
8. Long batches: `caffeinate -i python keyboard_mallows.py --workers 6` keeps the Mac awake.

## Changes with respect to the original BOPS scripts

1. BOPS-H kernel computed with `covar_dist` (correct shapes for batch and diagonal calls); marginal likelihood with the model's own likelihood; EI computed in log space (same maximiser); all restarts and swaps of a local-search step scored in one call; `fit_gpytorch_mll` (current BoTorch).
2. BOPS-T coefficients divided by the feature standard deviations before the SDP; one MATLAB engine per process; matrices passed as arguments instead of `bo_qap.mat`; MATLAB random generator seeded per run.
3. Both: data files located next to the scripts, not in the working directory; a duplicate proposal is replaced by a random keyboard not yet evaluated.
