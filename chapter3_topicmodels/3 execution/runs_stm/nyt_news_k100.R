
library(stm)
library(jsonlite)
source(file.path("..", "common", "_common_stm.R"))

set.seed(20260708)
SEED <- 20260708

prep_dir <- file.path("..", "..", "2 preprocessing", "data", "prep")
out_dir  <- file.path("..", "data", "runs")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

dataset <- "nyt_news"
K <- 100
variant <- "k100"

stm_out <- readRDS(file.path(prep_dir, paste0("stm_out_", dataset, ".rds")))
documents <- stm_out$documents
vocab     <- stm_out$vocab
meta      <- prep_stm_meta(stm_out$meta)
doc_ids   <- meta$doc_id

# Primary, covariate-free (this is a Correlated Topic Model, not LDA --
# logistic-normal prior vs. Dirichlet; keeping both is a meaningful contrast).
t0 <- Sys.time()
fit <- stm(documents, vocab, K = K, data = meta, prevalence = NULL,
           init.type = "Spectral", seed = SEED)
wall <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

prefix <- sprintf("stm_%s_%s", dataset, variant)
write_xlsx_safe(topic_word_table(fit, 10), file.path(out_dir, paste0("topics_", prefix, ".xlsx")))
write_xlsx_safe(doc_assign_table(fit, doc_ids), file.path(out_dir, paste0("docassign_", prefix, ".xlsx")))

runinfo <- list(model = "stm", dataset = dataset, variant = variant, k = K, seed = SEED,
                 prevalence = "NULL", n_docs = length(documents), vocab_size = length(vocab),
                 wall_clock_seconds = wall)
write(jsonlite::toJSON(runinfo, auto_unbox = TRUE, pretty = TRUE),
      file.path(out_dir, paste0("runinfo_", prefix, ".json")))
saveRDS(fit, file.path(out_dir, paste0("model_", prefix, ".rds")))

message("Done: stm ", dataset, " ", variant, " -- wall clock ", round(wall, 1), "s")

