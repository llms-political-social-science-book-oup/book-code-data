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

#' Top-N terms + weights per topic from an LDA fit's term-posterior matrix.
#' @param lda_fit a topicmodels::LDA fit
#' @param n_top number of top terms per topic to keep
#' @return tibble(topic_id, rank, term, weight); topic_id is 0-indexed to
#'   match the Python models' convention.
topic_word_table <- function(lda_fit, n_top = 10) {
  terms_mat <- topicmodels::posterior(lda_fit)$terms
  purrr::map_dfr(seq_len(nrow(terms_mat)), function(topic_row) {
    probs <- terms_mat[topic_row, ]
    top_idx <- order(probs, decreasing = TRUE)[seq_len(n_top)]
    tibble(topic_id = topic_row - 1, rank = seq_len(n_top),
           term = names(probs)[top_idx], weight = unname(probs[top_idx]))
  })
}

#' Per-document hard assignment (argmax) + top-3 mixture weights from an LDA
#' fit's document-topic posterior.
#' @param lda_fit a topicmodels::LDA fit
#' @param doc_ids character vector, same row order as the fitted dtm
#' @return tibble(doc_id, assigned_topic, top3_topics)
doc_assign_table <- function(lda_fit, doc_ids) {
  theta <- topicmodels::posterior(lda_fit)$topics
  assigned <- apply(theta, 1, which.max) - 1
  top3 <- apply(theta, 1, function(row) {
    ord <- order(row, decreasing = TRUE)[1:3]
    paste(sprintf("%d:%.3f", ord - 1, row[ord]), collapse = "|")
  })
  tibble(doc_id = doc_ids, assigned_topic = assigned, top3_topics = top3)
}
