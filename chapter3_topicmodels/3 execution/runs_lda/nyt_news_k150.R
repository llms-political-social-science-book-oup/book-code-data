
library(topicmodels)
library(quanteda)
library(jsonlite)
source(file.path("..", "common", "_common_lda.R"))

set.seed(20260708)
SEED <- 20260708

prep_dir <- file.path("..", "..", "2 preprocessing", "data", "prep")
out_dir  <- file.path("..", "data", "runs")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

dataset <- "nyt_news"
K <- 150
variant <- "k150"

dfm_final <- readRDS(file.path(prep_dir, paste0("bow_dfm_", dataset, ".rds")))
doc_ids <- docvars(dfm_final)$doc_id
dtm <- quanteda::convert(dfm_final, to = "topicmodels")

t0 <- Sys.time()
lda_fit <- topicmodels::LDA(dtm, k = K, control = list(seed = SEED))
wall <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

prefix <- sprintf("lda_%s_%s", dataset, variant)
write_xlsx_safe(topic_word_table(lda_fit, 10), file.path(out_dir, paste0("topics_", prefix, ".xlsx")))
write_xlsx_safe(doc_assign_table(lda_fit, doc_ids), file.path(out_dir, paste0("docassign_", prefix, ".xlsx")))

runinfo <- list(model = "lda", dataset = dataset, variant = variant, k = K, seed = SEED,
                 n_docs = nrow(dtm), vocab_size = ncol(dtm), wall_clock_seconds = wall)
write(jsonlite::toJSON(runinfo, auto_unbox = TRUE, pretty = TRUE),
      file.path(out_dir, paste0("runinfo_", prefix, ".json")))
saveRDS(lda_fit, file.path(out_dir, paste0("model_", prefix, ".rds")))

message("Done: lda ", dataset, " ", variant, " -- wall clock ", round(wall, 1), "s")

