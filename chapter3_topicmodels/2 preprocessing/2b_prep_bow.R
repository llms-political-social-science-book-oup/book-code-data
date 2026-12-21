library(tidyverse)
library(tidylog)
library(quanteda)
library(stopwords)
library(SnowballC)
library(stm)
library(readxl)
library(writexl)
library(jsonlite)

set.seed(20260708)

input_dir <- file.path("..", "1 download data", "data", "clean")
data_dir  <- "data"
prep_dir  <- file.path(data_dir, "prep")
dir.create(prep_dir, recursive = TRUE, showWarnings = FALSE)

datasets <- c("bills", "nyt_news")

metadata_cols <- list(
  bills    = c("congress", "chamber", "sponsor_party", "year"),
  nyt_news = c("year", "story_length")
)

read_dataset <- function(name) {
  path <- file.path(input_dir, paste0(name, ".xlsx"))
  if (file.exists(path)) return(read_excel(path))
  parts <- sort(list.files(input_dir, pattern = paste0("^", name, "_part[0-9]+\\.xlsx$"), full.names = TRUE))
  if (length(parts) == 0) stop("No input found for ", name, " in ", input_dir)
  map_dfr(parts, read_excel)
}

n_docfreq_min     <- 2
max_docfreq_prop  <- 0.9

# Both corpora are English -- no per-language branching (the earlier
# multilingual asymmetry finding no longer applies with this corpus pair).
bow_config <- list(
  tokenize          = "quanteda::tokens (remove_punct=TRUE, remove_numbers=TRUE, remove_symbols=TRUE)",
  lowercase         = TRUE,
  ngrams            = 1,
  stopwords_source  = "snowball (English)",
  stemming          = "SnowballC::wordStem (English)",
  min_docfreq       = n_docfreq_min,
  min_docfreq_type  = "count",
  max_docfreq_prop  = max_docfreq_prop,
  max_docfreq_type  = "prop"
)
write(toJSON(bow_config, auto_unbox = TRUE, pretty = TRUE), file.path(prep_dir, "bow_config.json"))

summary_lines <- c("# Preprocessing summary -- bag-of-words pipeline (2b_prep_bow.R)", "")

for (name in datasets) {
  df <- read_dataset(name) %>% filter(!is.na(text))
  df$text <- as.character(df$text)
  n_in <- nrow(df)

  toks <- tokens(df$text, remove_punct = TRUE, remove_numbers = TRUE, remove_symbols = TRUE)
  docnames(toks) <- df$doc_id
  toks <- toks %>%
    tokens_tolower() %>%
    tokens_remove(stopwords::stopwords("en", source = "snowball")) %>%
    tokens_wordstem(language = "english")

  dfm_raw <- dfm(toks)
  dfm_trimmed <- dfm_raw %>%
    dfm_trim(min_docfreq = n_docfreq_min, docfreq_type = "count") %>%
    dfm_trim(max_docfreq = max_docfreq_prop, docfreq_type = "prop")

  keep <- ntoken(dfm_trimmed) > 0
  n_zero_token <- sum(!keep)
  dfm_final  <- dfm_trimmed[keep, ]
  meta_final <- df[keep, ]

  docvars(dfm_final) <- meta_final %>%
    select(doc_id, gold_label, gold_label_code, gold_subtopic, gold_subtopic_code,
           language, any_of(metadata_cols[[name]]))

  saveRDS(dfm_final, file.path(prep_dir, paste0("bow_dfm_", name, ".rds")))

  stm_out <- quanteda::convert(dfm_final, to = "stm")
  saveRDS(stm_out, file.path(prep_dir, paste0("stm_out_", name, ".rds")))

  docmap <- docvars(dfm_final) %>%
    mutate(dfm_index = row_number())
  write_xlsx(docmap, file.path(prep_dir, paste0("bow_docmap_", name, ".xlsx")))

  tokens_final <- toks[keep]
  saveRDS(tokens_final, file.path(prep_dir, paste0("bow_tokens_", name, ".rds")))

  lda_input <- quanteda::convert(dfm_final, to = "topicmodels")
  same_doc_set <- (nrow(stm_out$meta) == length(lda_input$dimnames$Docs)) &&
    all(docvars(dfm_final)$doc_id == meta_final$doc_id)
  roundtrip_ok <- all(docmap$doc_id %in% meta_final$doc_id)

  vocab_size <- nfeat(dfm_final)
  token_lengths <- ntoken(dfm_raw)

  summary_lines <- c(summary_lines,
    sprintf("## %s", name),
    sprintf("- rows in: %d", n_in),
    sprintf("- empty-after-cleaning docs dropped: %d", n_zero_token),
    sprintf("- rows out (shared LDA/STM document set): %d", sum(keep)),
    sprintf("- vocabulary size after trim: %d (min_docfreq=%d [count], max_docfreq=%.2f [prop])",
            vocab_size, n_docfreq_min, max_docfreq_prop),
    "- token-length (pre-trim) distribution:",
    capture.output(print(summary(token_lengths))),
    sprintf("- LDA/STM share identical document set: %s", same_doc_set),
    sprintf("- doc_id round-trip check: %s", roundtrip_ok),
    ""
  )
}

write_lines(summary_lines, file.path(data_dir, "prep_summary_bow.md"))
cat(summary_lines, sep = "\n")
