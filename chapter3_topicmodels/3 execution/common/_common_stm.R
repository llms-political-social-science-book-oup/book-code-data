library(tidyverse)
library(tidylog)
library(writexl)

write_xlsx_safe <- function(df, path, max_rows = 1048576L) {
  if (nrow(df) <= max_rows) {
    write_xlsx(df, path)
    return(invisible(1L))
  }
  base <- tools::file_path_sans_ext(path)
  ext  <- tools::file_ext(path)
  n_parts <- ceiling(nrow(df) / max_rows)
  for (i in seq_len(n_parts)) {
    rows <- ((i - 1) * max_rows + 1):min(i * max_rows, nrow(df))
    write_xlsx(df[rows, ], sprintf("%s_part%02d.%s", base, i, ext))
  }
  invisible(n_parts)
}

#' Top-N terms + weights (from beta) per topic, plus the corresponding FREX
#' word at each rank, from a fitted STM model.
#' @param stmfit a stm::stm fit (no content covariates -> single beta matrix)
#' @param n_top number of top terms per topic to keep
#' @return tibble(topic_id, rank, term, weight, frex_term); topic_id 0-indexed
topic_word_table <- function(stmfit, n_top = 10) {
  logbeta <- stmfit$beta$logbeta[[1]]
  vocab   <- stmfit$vocab
  frex    <- stm::labelTopics(stmfit, n = n_top)$frex
  purrr::map_dfr(seq_len(nrow(logbeta)), function(topic_row) {
    probs <- exp(logbeta[topic_row, ])
    top_idx <- order(probs, decreasing = TRUE)[seq_len(n_top)]
    tibble(topic_id = topic_row - 1, rank = seq_len(n_top),
           term = vocab[top_idx], weight = probs[top_idx],
           frex_term = frex[topic_row, seq_len(n_top)])
  })
}

#' Per-document hard assignment (argmax) + top-3 mixture weights from an
#' STM fit's theta (doc-topic proportions) matrix.
#' @param stmfit a stm::stm fit
#' @param doc_ids character vector, same row order as stmfit$theta
#' @return tibble(doc_id, assigned_topic, top3_topics)
doc_assign_table <- function(stmfit, doc_ids) {
  theta <- stmfit$theta
  assigned <- apply(theta, 1, which.max) - 1
  top3 <- apply(theta, 1, function(row) {
    ord <- order(row, decreasing = TRUE)[1:3]
    paste(sprintf("%d:%.3f", ord - 1, row[ord]), collapse = "|")
  })
  tibble(doc_id = doc_ids, assigned_topic = assigned, top3_topics = top3)
}

#' M4's one pre-written prevalence-covariate candidate per dataset: bills
#' uses sponsor_party + year; nyt_news has no party field, so year only.
#' Each entry's `required` columns are checked against `meta` before the run
#' is attempted; missing columns are skipped, flagged, not silently dropped.
#' @param name dataset name
#' @return named list of list(formula=, required=)
covariate_specs <- function(name) {
  if (name == "bills") {
    list(covariates = list(formula = ~ sponsor_party + s(year),
                            required = c("sponsor_party", "year")))
  } else {
    list(covariates = list(formula = ~ s(year), required = c("year")))
  }
}

#' Derive a numeric `year` covariate and factor-ize categorical prevalence
#' covariates on a stm `meta` data frame, in place.
#' @param meta the stm_out$meta data frame
#' @return meta, with `year` added if missing and derivable, and
#'   party/country/sponsor_party coerced to factor (NA recoded to an explicit
#'   "Unknown" level) where present
prep_stm_meta <- function(meta) {
  if (!"year" %in% names(meta) && "election_date" %in% names(meta)) {
    meta$year <- suppressWarnings(as.integer(substr(as.character(meta$election_date), 1, 4)))
  }
  # stm's prevalence design matrix silently drops rows with NA in any
  # covariate column (R's default na.action), which desyncs the covariate
  # run's document count from the full document set LDA/STM-covariate-free
  # both use. Recode NA to its own factor level instead of dropping.
  for (col in intersect(c("party", "country", "sponsor_party"), names(meta))) {
    meta[[col]] <- forcats::fct_na_value_to_level(factor(meta[[col]]), "Unknown")
  }
  meta
}
