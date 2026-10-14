# Stage 2 of the competitor simulation: SPIAT grid-entropy summaries per image
# and spicyR end-to-end two-group tests per simulated dataset.
#
# Parallelism is by independent shards (no sockets): launch several Rscript
# processes, each with its own shard id, and merge the shard files afterwards.
# Each shard needs about 1.4 GB of RAM. Resumable: datasets already present in
# any spicyR shard file in <out_dir> are skipped.
#
# Usage: Rscript analysis/run_competitor_r.R <cells_dir> <out_dir> <n_replicates> <shard_id> <n_shards> [spiat_max_rep] [tag]
#   spiat_max_rep: SPIAT (the slow step, ~8 s per image) is computed only for
#                  replicates < spiat_max_rep; spicyR is computed for all. Default 100.
#   tag:           optional label added to the output file names (default "").
# Reads <cells_dir>/<scenario>_<replicate>.csv written by run_competitor_simulation.py
# (columns pathology, patient, img, X, Y, type) and writes
#   <out_dir>/spiat_per_image_shard<tag><k>.csv      (scenario, replicate, img, spiat_prevalence, spiat_moran, spiat_mean_entropy)
#   <out_dir>/spicyr_per_replicate_shard<tag><k>.csv (scenario, replicate, spicy_coef, spicy_p)

.libPaths(c("C:/Users/bhadury/AppData/Local/R/win-library/4.6", .libPaths()))
suppressPackageStartupMessages({
  library(SPIAT)
  library(spicyR)
})

args <- commandArgs(trailingOnly = TRUE)
cells_dir <- args[1]
out_dir <- args[2]
n_rep <- as.integer(args[3])
shard_id <- as.integer(args[4])
n_shards <- as.integer(args[5])
spiat_max_rep <- if (length(args) >= 6) as.integer(args[6]) else 100L
tag <- if (length(args) >= 7) args[7] else ""
scenarios <- c("null", "abundance", "organization", "mixed", "shared_organization")
N_SPLIT <- 10L             # 10 x 10 grid on a 1000-um field = 100-um grid cells, matching our quadrats
ENTROPY_THRESHOLD <- 0.75  # SPIAT vignette default for two-type entropy prevalence

raster_values <- function(grid) {
  if (inherits(grid, "SpatRaster")) return(as.numeric(terra::values(grid)))
  if (inherits(grid, "RasterLayer")) return(as.numeric(raster::values(grid)))
  as.numeric(grid)
}

spiat_image <- function(di, sc, r, im) {
  spe <- format_image_to_spe(format = "general", phenotypes = di$type, coord_x = di$X, coord_y = di$Y)
  spe <- define_celltypes(spe, categories = c("A", "B"), category_colname = "Phenotype",
                          names = c("A", "B"), new_colname = "Cell.Type")
  grid <- suppressWarnings(suppressMessages(grid_metrics(spe, FUN = calculate_entropy, n_split = N_SPLIT,
                                                         cell_types_of_interest = c("A", "B"),
                                                         feature_colname = "Cell.Type")))
  prev <- tryCatch(suppressMessages(calculate_percentage_of_grids(grid, threshold = ENTROPY_THRESHOLD, above = TRUE)),
                   error = function(e) NA_real_)
  moran <- tryCatch(suppressMessages(calculate_spatial_autocorrelation(grid, metric = "globalmoran")),
                    error = function(e) NA_real_)
  data.frame(scenario = sc, replicate = r, img = im,
             spiat_prevalence = as.numeric(prev), spiat_moran = as.numeric(moran),
             spiat_mean_entropy = mean(raster_values(grid), na.rm = TRUE), stringsAsFactors = FALSE)
}

spicy_dataset <- function(d, sc, r) {
  cells <- data.frame(imageID = d$img, cellType = d$type, x = d$X, y = d$Y,
                      condition = factor(d$pathology, levels = c(0, 1)), subject = d$patient,
                      stringsAsFactors = FALSE)
  sp <- tryCatch({
    fit <- suppressWarnings(suppressMessages(spicy(cells, condition = "condition", subject = "subject",
                                                   from = "A", to = "B", imageID = "imageID",
                                                   cellType = "cellType", spatialCoords = c("x", "y"),
                                                   verbose = FALSE)))
    tp <- topPairs(fit, n = Inf)
    row <- tp[grepl("A__B|B__A", rownames(tp)), , drop = FALSE]
    if (nrow(row) == 0) row <- tp[1, , drop = FALSE]
    c(as.numeric(row$coefficient[1]), as.numeric(row$p.value[1]))
  }, error = function(e) c(NA_real_, NA_real_))
  data.frame(scenario = sc, replicate = r, spicy_coef = sp[1], spicy_p = sp[2], stringsAsFactors = FALSE)
}

jobs <- list()
for (sc in scenarios) for (r in seq_len(n_rep) - 1L) {
  f <- file.path(cells_dir, sprintf("%s_%03d.csv", sc, r))
  if (file.exists(f)) jobs[[length(jobs) + 1]] <- list(f = f, sc = sc, r = r)
}
mine <- which((seq_along(jobs) - 1L) %% n_shards == shard_id)
spiat_file <- file.path(out_dir, sprintf("spiat_per_image_shard%s%02d.csv", tag, shard_id))
spicy_file <- file.path(out_dir, sprintf("spicyr_per_replicate_shard%s%02d.csv", tag, shard_id))
# Resume: a dataset present in any spicyR shard file in out_dir is already done.
done_keys <- character(0)
for (f in list.files(out_dir, pattern = "^spicyr_per_replicate_shard.*\\.csv$", full.names = TRUE)) {
  old <- tryCatch(read.csv(f, stringsAsFactors = FALSE), error = function(e) NULL)
  if (!is.null(old) && nrow(old)) done_keys <- c(done_keys, paste(old$scenario, old$replicate))
}
spiat_rows <- list(); spicy_rows <- list()
if (file.exists(spiat_file)) spiat_rows[[1]] <- read.csv(spiat_file, stringsAsFactors = FALSE)
if (file.exists(spicy_file)) spicy_rows[[1]] <- read.csv(spicy_file, stringsAsFactors = FALSE)
mine <- mine[!(sapply(jobs[mine], function(j) paste(j$sc, j$r)) %in% done_keys)]
cat(sprintf("shard %d/%d (tag '%s'): %d datasets to do; %d already done overall; SPIAT for replicates < %d\n",
            shard_id, n_shards, tag, length(mine), length(unique(done_keys)), spiat_max_rep)); flush.console()
t0 <- Sys.time()
for (k in seq_along(mine)) {
  j <- jobs[[mine[k]]]
  d <- read.csv(j$f, stringsAsFactors = FALSE)
  if (j$r < spiat_max_rep) {
    for (im in unique(d$img)) {
      spiat_rows[[length(spiat_rows) + 1]] <- spiat_image(d[d$img == im, ], j$sc, j$r, im)
    }
  }
  spicy_rows[[length(spicy_rows) + 1]] <- spicy_dataset(d, j$sc, j$r)
  if (k %% 3 == 0 || k == length(mine)) {
    if (length(spiat_rows)) write.csv(do.call(rbind, spiat_rows), spiat_file, row.names = FALSE)
    write.csv(do.call(rbind, spicy_rows), spicy_file, row.names = FALSE)
    cat(sprintf("shard %d: %d/%d datasets, %.1f min\n", shard_id, k, length(mine),
                as.numeric(difftime(Sys.time(), t0, units = "mins")))); flush.console()
  }
}
cat(sprintf("shard %d done\n", shard_id))
