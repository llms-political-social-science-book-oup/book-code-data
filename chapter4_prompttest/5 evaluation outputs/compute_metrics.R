##
## Test 5 -- Evaluation outputs. Aggregates the Test 1-4 results.
## Sebastian Vallejo, July 2026
## No API calls (reads the CSV/JSON files written by Tests 1-4)
## Writes performance tables, the instability comparison, the Test 4
## write-up, and a gaps report. R twin of compute_metrics.py.
##

library(tidyverse)
library(tidylog)
library(jsonlite)
library(readr)
library(writexl)
library(here)

set.seed(20260722)

dir_t1 <- file.path("chapter4_prompttest", "Test 1 length specificity", "results")
dir_t2 <- file.path("chapter4_prompttest", "Test 2 category ordering", "results")
dir_t3 <- file.path("chapter4_prompttest", "Test 3 rolling window", "results")
dir_t4 <- file.path("chapter4_prompttest", "Test 4 role prompting", "results")
out_dir <- file.path("chapter4_prompttest", "5 evaluation outputs")

models <- c("mistral", "gemma", "llama", "gpt5", "gpt-mini")
tasks <- c("t_pop", "t_dqi", "t_cap")

# Real API model string -> short tag, reverse of _generator_lib/prompt_content.py's
# MODEL_STRINGS. The JSON metrics files store the full string (MODEL_STRING at
# generation time); every other convention in this project uses the short tag.
model_string_to_tag <- c(
  "mistralai/Mistral-Small-3.2-24B-Instruct-2506" = "mistral",
  "google/gemma-4-31B-it" = "gemma",
  "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8" = "llama",
  "gpt-5.5" = "gpt5",
  "gpt-5.4-mini" = "gpt-mini"
)

citation <- "Luz de Araujo, P. H., Röttger, P., Hovy, D., & Roth, B. (2025). Principled Personas. arXiv:2508.19764"

`%||%` <- function(a, b) if (is.null(a) || length(a) == 0) b else a

#' Normalize a raw API model string to this project's short tag; passes
#' through unrecognized values unchanged rather than dropping them.
#' @param raw_model character scalar, e.g. "google/gemma-4-31B-it"
#' @return character scalar, e.g. "gemma"
model_tag <- function(raw_model) {
  tag <- unname(model_string_to_tag[raw_model])
  if (is.na(tag)) raw_model else tag
}

#' Parse every *.json metrics file in a directory (skipping instability_*.json
#' summary files, which are a different schema).
#' @param dir_path directory to scan
#' @return list of parsed metrics objects (each a named list), possibly empty
load_metrics_jsons <- function(dir_path) {
  if (!dir.exists(dir_path)) return(list())
  files <- sort(list.files(dir_path, pattern = "\\.json$", full.names = TRUE))
  files <- files[!grepl("^instability_", basename(files))]
  map(files, fromJSON)
}

#' Read one run's prediction CSV, or NULL if it hasn't been run yet.
#' @param dir_path results directory
#' @param task,model,condition identify the run
#' @param test3 TRUE for Test 3's "{task}_{model}_test3_{condition}.csv" naming
#' @return tibble or NULL
load_csv <- function(dir_path, task, model, condition, test3 = FALSE) {
  fname <- if (test3) {
    sprintf("%s_%s_test3_%s.csv", task, model, condition)
  } else {
    sprintf("%s_%s_%s.csv", task, model, condition)
  }
  path <- file.path(dir_path, fname)
  if (file.exists(path)) suppressMessages(read_csv(path, show_col_types = FALSE)) else NULL
}

#' Ordering-condition tags for Test 2/3, matching each generator's own scheme.
#' @param task "t_pop", "t_dqi", or "t_cap"
#' @return character vector of condition tags
ordering_condition_tags <- function(task) {
  if (task == "t_dqi") return(c("natural", "reverse", "broken_1"))
  n <- if (task == "t_pop") 6 else 8
  sprintf("order_%02d", 0:(n - 1))
}

# --- Performance tables ------------------------------------------------------

#' One row per completed run: test/task/model/condition/macro_f1/n_valid/n_invalid.
build_performance_table <- function() {
  rows <- list()
  test_dirs <- list(list(test = 1, dir = dir_t1), list(test = 2, dir = dir_t2), list(test = 4, dir = dir_t4))
  for (td in test_dirs) {
    for (m in load_metrics_jsons(td$dir)) {
      rows[[length(rows) + 1]] <- tibble(
        test = td$test, task = m$task, model = model_tag(m$model),
        condition = m$condition, macro_f1 = m$macro_f1,
        n_valid = m$n_valid, n_invalid = m$n_invalid
      )
    }
  }
  for (m in load_metrics_jsons(dir_t3)) {
    fs <- m$full_sequence
    rows[[length(rows) + 1]] <- tibble(
      test = 3, task = m$task, model = model_tag(m$model), condition = m$condition,
      macro_f1 = fs$macro_f1 %||% NA_real_,
      n_valid = fs$n_valid %||% NA_integer_,
      n_invalid = fs$n_invalid %||% NA_integer_
    )
  }
  bind_rows(rows)
}

#' One row per (run, class): test/task/model/condition/class/f1.
build_per_class_table <- function() {
  rows <- list()
  test_dirs <- list(list(test = 1, dir = dir_t1), list(test = 2, dir = dir_t2), list(test = 4, dir = dir_t4))
  for (td in test_dirs) {
    for (m in load_metrics_jsons(td$dir)) {
      pc <- m$per_class_f1
      if (length(pc) == 0) next
      for (cls in names(pc)) {
        rows[[length(rows) + 1]] <- tibble(
          test = td$test, task = m$task, model = model_tag(m$model),
          condition = m$condition, class = cls, f1 = pc[[cls]]
        )
      }
    }
  }
  bind_rows(rows)
}

# --- Instability: Test 1 / Test 2, computed here from raw prediction CSVs ---

#' Share of docs whose prediction flips between minimal and extended
#' definitions (Test 1), for one task/model.
test1_instability <- function(task, model) {
  a <- load_csv(dir_t1, task, model, "minimal")
  b <- load_csv(dir_t1, task, model, "extended")
  if (is.null(a) || is.null(b)) return(NA_real_)
  merged <- inner_join(a, b, by = "doc_id", suffix = c("_min", "_ext"))
  if (nrow(merged) == 0) return(NA_real_)
  round(mean(merged$predicted_min != merged$predicted_ext), 4)
}

#' Mean pairwise disagreement rate across all of a task's category orderings
#' (Test 2), for one task/model.
test2_instability <- function(task, model) {
  frames <- list()
  for (cond in ordering_condition_tags(task)) {
    df <- load_csv(dir_t2, task, model, cond)
    if (is.null(df)) next
    sub <- df[, c("doc_id", "predicted")]
    names(sub)[2] <- cond
    frames[[cond]] <- sub
  }
  if (length(frames) < 2) return(NA_real_)
  merged <- reduce(frames, inner_join, by = "doc_id")
  if (nrow(merged) == 0) return(NA_real_)
  cols <- setdiff(names(merged), "doc_id")
  total <- 0; n_pairs <- 0
  for (i in seq_along(cols)) {
    for (j in seq_along(cols)) {
      if (j <= i) next
      total <- total + mean(merged[[cols[i]]] != merged[[cols[j]]])
      n_pairs <- n_pairs + 1
    }
  }
  if (n_pairs == 0) return(NA_real_)
  round(total / n_pairs, 4)
}

#' Test 3 analogue of test1_instability, reading Test 3's own per-condition
#' CSVs directly (each individual Test 3 run script writes its own CSV, so
#' this needs no separate mid-pipeline aggregation step).
#' @param regime "full_sequence" (all rows) or a `window_regime` value to slice
test3_definition_instability <- function(task, model, regime = "full") {
  a <- load_csv(dir_t3, task, model, "minimal", test3 = TRUE)
  b <- load_csv(dir_t3, task, model, "extended", test3 = TRUE)
  if (is.null(a) || is.null(b)) return(NA_real_)
  if (regime != "full_sequence") {
    a <- filter(a, window_regime == regime)
    b <- filter(b, window_regime == regime)
  }
  merged <- inner_join(a, b, by = "doc_id", suffix = c("_min", "_ext"))
  if (nrow(merged) == 0) return(NA_real_)
  round(mean(merged$predicted_min != merged$predicted_ext), 4)
}

#' Test 3 analogue of test2_instability.
test3_ordering_instability <- function(task, model, regime = "full") {
  frames <- list()
  for (cond in ordering_condition_tags(task)) {
    df <- load_csv(dir_t3, task, model, cond, test3 = TRUE)
    if (is.null(df)) next
    if (regime != "full_sequence") df <- filter(df, window_regime == regime)
    sub <- df[, c("doc_id", "predicted")]
    names(sub)[2] <- cond
    frames[[cond]] <- sub
  }
  if (length(frames) < 2) return(NA_real_)
  merged <- reduce(frames, inner_join, by = "doc_id")
  if (nrow(merged) == 0) return(NA_real_)
  cols <- setdiff(names(merged), "doc_id")
  total <- 0; n_pairs <- 0
  for (i in seq_along(cols)) {
    for (j in seq_along(cols)) {
      if (j <= i) next
      total <- total + mean(merged[[cols[i]]] != merged[[cols[j]]])
      n_pairs <- n_pairs + 1
    }
  }
  if (n_pairs == 0) return(NA_real_)
  round(total / n_pairs, 4)
}

#' Doc-level flip rate between Test 4's two role-prompting conditions
#' (expert vs. neutral persona) -- same 2-condition mean(a != b) convention
#' as test1_instability(). T-POP only, since that's Test 4's only task.
test4_instability <- function(model) {
  a <- load_csv(dir_t4, "t_pop", model, "expert")
  b <- load_csv(dir_t4, "t_pop", model, "neutral")
  if (is.null(a) || is.null(b)) return(NA_real_)
  merged <- inner_join(a, b, by = "doc_id", suffix = c("_exp", "_neu"))
  if (nrow(merged) == 0) return(NA_real_)
  round(mean(merged$predicted_exp != merged$predicted_neu), 4)
}

#' strong / modest / no_dampening, per the master log's honesty requirement
#' -- a reported finding, not a target. NA if either side is unavailable.
#' Label is deliberately NOT the bare string "null" (or "NA"/"NaN"/etc.) --
#' pandas.read_excel()'s default na_values treats those as missing data, so
#' a real "no effect" finding would silently read back as NaN wherever this
#' xlsx gets opened from the Python side (same bug class as R's
#' write_xlsx()-writes-"NULL" issue documented elsewhere in this project,
#' just triggered on the reading side rather than the writing side here) --
#' kept in sync with the same fix already applied in compute_metrics.py.
#' @return list(ratio =, label =)
classify_dampening <- function(without_window, with_window) {
  if (is.na(without_window) || is.na(with_window) || without_window == 0) {
    return(list(ratio = NA_real_, label = NA_character_))
  }
  ratio <- with_window / without_window
  label <- if (ratio <= 0.5) "strong" else if (ratio <= 0.85) "modest" else "no_dampening"
  list(ratio = round(ratio, 4), label = label)
}

build_instability_comparison <- function() {
  rows <- list()
  for (task in tasks) {
    for (model in models) {
      t1 <- test1_instability(task, model)
      t2 <- test2_instability(task, model)
      t3_def <- test3_definition_instability(task, model, "full")
      t3_ord <- test3_ordering_instability(task, model, "full")

      def_damp <- classify_dampening(t1, t3_def)
      ord_damp <- classify_dampening(t2, t3_ord)

      rows[[length(rows) + 1]] <- tibble(
        task = task, model = model,
        test1_instability_no_window = t1,
        test3_definition_instability_full_window = t3_def,
        definition_dampening_ratio = def_damp$ratio,
        definition_dampening = def_damp$label,
        test2_instability_no_window = t2,
        test3_ordering_instability_full_window = t3_ord,
        ordering_dampening_ratio = ord_damp$ratio,
        ordering_dampening = ord_damp$label,
        # Test 4 only covers T-POP -- NA for t_dqi/t_cap rows.
        test4_instability_role_prompting = if (task == "t_pop") test4_instability(model) else NA_real_
      )
    }
  }
  bind_rows(rows)
}

# --- Test 4 write-up ---------------------------------------------------------

build_test4_writeup <- function() {
  metrics <- keep(load_metrics_jsons(dir_t4), ~ .x$task == "t_pop")
  lines <- c(
    "# Test 4 (Role Prompting) — T-POP Write-Up", "",
    sprintf("Framing citation: %s.", citation), "",
    paste("That study found expert personas are typically neutral-to-positive on average",
          "across 27 tasks/9 LLMs, but inconsistent and fragile to irrelevant persona",
          "detail. Report the actual direction/magnitude found below against this",
          "evidence — do not claim a stronger myth-bust than the data supports."),
    ""
  )
  if (length(metrics) == 0) {
    lines <- c(lines, "No Test 4 results found yet — run Instruction 3 (`--test 4`) first.")
    return(paste(lines, collapse = "\n"))
  }

  ord <- order(map_chr(metrics, ~ model_tag(.x$model)), map_chr(metrics, ~ .x$condition))
  metrics <- metrics[ord]
  lines <- c(lines, "| Model | Condition | Macro F1 | N valid | N invalid |", "|---|---|---|---|---|")
  for (m in metrics) {
    lines <- c(lines, sprintf("| %s | %s | %s | %s | %s |",
                               model_tag(m$model), m$condition, m$macro_f1, m$n_valid, m$n_invalid))
  }

  by_model <- list()
  for (m in metrics) {
    tag <- model_tag(m$model)
    if (is.null(by_model[[tag]])) by_model[[tag]] <- list()
    by_model[[tag]][[m$condition]] <- m$macro_f1
  }
  lines <- c(lines, "", "**Expert − neutral delta (macro F1):**")
  for (model in names(by_model)) {
    d <- by_model[[model]]
    if (!is.null(d$expert) && !is.null(d$neutral)) {
      lines <- c(lines, sprintf("- %s: %+.4f", model, d$expert - d$neutral))
    }
  }

  lines <- c(lines, "", "**Instability (doc-level flip rate, expert vs. neutral persona):**")
  for (model in sort(names(by_model))) {
    inst <- test4_instability(model)
    if (!is.na(inst)) {
      lines <- c(lines, sprintf("- %s: %.4f", model, inst))
    }
  }
  paste(lines, collapse = "\n")
}

# --- Gaps report --------------------------------------------------------------

build_gaps_report <- function() {
  gaps <- character(0)
  for (task in tasks) {
    for (model in models) {
      for (variant in c("minimal", "extended")) {
        if (is.null(load_csv(dir_t1, task, model, variant))) {
          gaps <- c(gaps, sprintf("Test 1: %s / %s / %s — MISSING", task, model, variant))
        }
      }
      for (cond in ordering_condition_tags(task)) {
        if (is.null(load_csv(dir_t2, task, model, cond))) {
          gaps <- c(gaps, sprintf("Test 2: %s / %s / %s — MISSING", task, model, cond))
        }
      }
      for (cond in c("minimal", "extended", ordering_condition_tags(task))) {
        if (is.null(load_csv(dir_t3, task, model, cond, test3 = TRUE))) {
          gaps <- c(gaps, sprintf("Test 3: %s / %s / %s — MISSING", task, model, cond))
        }
      }
    }
  }
  for (model in models) {
    for (cond in c("expert", "neutral")) {
      if (is.null(load_csv(dir_t4, "t_pop", model, cond))) {
        gaps <- c(gaps, sprintf("Test 4: t_pop / %s / %s — MISSING", model, cond))
      }
    }
  }
  if (length(gaps) == 0) {
    return("# Gaps Report\n\nNo missing cells — full grid complete.")
  }
  paste(c("# Gaps Report", "", sprintf("%d missing condition(s):", length(gaps)), "",
          paste0("- ", gaps)), collapse = "\n")
}

# --- Main ---------------------------------------------------------------------

perf <- build_performance_table()
per_class <- build_per_class_table()
instab <- build_instability_comparison()

write_xlsx(list(performance = perf, per_class_f1 = per_class), file.path(out_dir, "performance_tables.xlsx"))
write_xlsx(instab, file.path(out_dir, "instability_comparison.xlsx"))

writeLines(build_test4_writeup(), file.path(out_dir, "test4_writeup.md"))
writeLines(build_gaps_report(), file.path(out_dir, "gaps_report.md"))

message(sprintf("Performance rows: %d | per-class rows: %d | instability rows: %d",
                 nrow(perf), nrow(per_class), nrow(instab)))
message(sprintf("Wrote outputs to %s", out_dir))
