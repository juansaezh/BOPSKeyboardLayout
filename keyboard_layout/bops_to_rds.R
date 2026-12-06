# Converts the CSV output of keyboard_mallows.py / keyboard_kendall.py into
# the results structure of SymmetricGroupExperiments/keyboard-experiment.R:
# a named list with one entry per method (subfolder of the results folder,
# i.e. the --label of the run), each a list of runs
#   list(keyboard = (iterations + 1) x 26 matrix of the best keyboard so far,
#        cost     = best cost so far, iteration 0 = initial design,
#        time     = seconds of the BO iterations of the run)
# with attribute `elapsed` (seconds from the first start to the last end of
# the method's runs; meaningful when all its runs come from one invocation).
# The list can be combined with the R results and passed to plot_gap().
#
# Command line (base R only):
#   Rscript bops_to_rds.R [results_dir] [out_name]
# writes <out_name>.rds and <out_name>_time.csv (same columns as
# time_table() of keyboard-experiment.R). Defaults: results_dir = "results",
# out_name = <results_dir>/bops_experiment.
# From R: source("bops_to_rds.R"); bops <- read_bops_results("results")

# Runs of one method folder; only completed runs are kept.
read_bops_method <- function(dir) {
  meta_files <- sort(list.files(dir, pattern = "^run_[0-9]+_meta\\.csv$",
                                full.names = TRUE))
  if (length(meta_files) == 0) return(NULL)
  meta <- do.call(rbind, lapply(meta_files, function(f)
    read.csv(f, stringsAsFactors = FALSE)[, c("run", "time", "start", "end",
                                              "completed")]))
  done <- as.logical(meta$completed)
  if (any(!done)) {
    warning(basename(dir), ": incomplete runs skipped: ",
            paste(meta$run[!done], collapse = ", "))
  }
  meta <- meta[done, , drop = FALSE]
  if (nrow(meta) == 0) return(NULL)
  meta <- meta[order(meta$run), , drop = FALSE]
  runs <- lapply(seq_len(nrow(meta)), function(k) {
    tr <- read.csv(file.path(dir, sprintf("run_%02d_trace.csv", meta$run[k])))
    tr <- tr[order(tr$iteration), ]
    b_cols <- grep("^b[0-9]+$", names(tr), value = TRUE)
    b_cols <- b_cols[order(as.integer(sub("^b", "", b_cols)))]
    keyboard <- unname(as.matrix(tr[, b_cols]))
    storage.mode(keyboard) <- "double"
    list(keyboard = keyboard, cost = tr$cost, time = meta$time[k])
  })
  lengths <- vapply(runs, function(r) length(r$cost), integer(1))
  if (length(unique(lengths)) > 1) {
    stop(basename(dir), ": runs have different numbers of iterations")
  }
  attr(runs, "elapsed") <- max(meta$end) - min(meta$start)
  attr(runs, "run") <- meta$run
  runs
}

# All method folders of `results_dir` (or only `methods`), named by folder.
read_bops_results <- function(results_dir = "results", methods = NULL) {
  dirs <- list.dirs(results_dir, recursive = FALSE)
  if (!is.null(methods)) dirs <- dirs[basename(dirs) %in% methods]
  results <- lapply(setNames(dirs, basename(dirs)), read_bops_method)
  results <- results[!vapply(results, is.null, logical(1))]
  if (length(results) == 0) stop("no completed runs under ", results_dir)
  lengths <- vapply(results, function(r) length(r[[1]]$cost), integer(1))
  if (length(unique(lengths)) > 1) {
    warning("methods have different numbers of iterations: ",
            paste(names(lengths), lengths, sep = " = ", collapse = ", "),
            "; plot_gap() needs equal lengths")
  }
  results
}

# Timing table with the columns of time_table() in keyboard-experiment.R.
bops_time_table <- function(results, label = "method") {
  do.call(rbind, lapply(names(results), function(v) {
    run_time <- vapply(results[[v]], function(r) r$time, numeric(1))
    data.frame(setting = label, value = v,
               elapsed_total = attr(results[[v]], "elapsed"),
               run_mean = mean(run_time), run_sd = sd(run_time),
               runs = length(run_time))
  }))
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  results_dir <- if (length(args) >= 1) args[1] else "results"
  out_name <- if (length(args) >= 2) args[2] else file.path(results_dir, "bops_experiment")
  results <- read_bops_results(results_dir)
  saveRDS(results, paste0(out_name, ".rds"))
  times <- bops_time_table(results)
  write.csv(times, paste0(out_name, "_time.csv"), row.names = FALSE)
  print(times)
  message("Saved ", out_name, ".rds and ", out_name, "_time.csv")
}
