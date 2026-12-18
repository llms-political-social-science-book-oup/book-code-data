##
## Test 5 -- Evaluation outputs. Aggregates the Test 1-4 results.
## Sebastian Vallejo, July 2026
## No API calls (reads the CSV/JSON files written by Tests 1-4)
## Writes performance tables, the instability comparison, the Test 4
## write-up, and a gaps report.
## Run from this folder: `python3 compute_metrics.py`
##

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DIR_T1 = BASE / "Test 1 length specificity" / "results"
DIR_T2 = BASE / "Test 2 category ordering" / "results"
DIR_T3 = BASE / "Test 3 rolling window" / "results"
DIR_T4 = BASE / "Test 4 role prompting" / "results"

MODELS = ["mistral", "gemma", "llama", "gpt5", "gpt-mini"]
TASKS = ["t_pop", "t_dqi", "t_cap"]

# Real API model string -> short tag, reverse of _generator_lib/prompt_content.py's
# MODEL_STRINGS. The JSON metrics files store the full string (MODEL_STRING at
# generation time); every other convention in this project (filenames, this
# script's own MODELS list, the researcher's own tracking) uses the short tag.
MODEL_STRING_TO_TAG = {
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506": "mistral",
    "google/gemma-4-31B-it": "gemma",
    "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8": "llama",
    "gpt-5.5": "gpt5",
    "gpt-5.4-mini": "gpt-mini",
}

CITATION = "Luz de Araujo, P. H., Röttger, P., Hovy, D., & Roth, B. (2025). Principled Personas. arXiv:2508.19764"


def _model_tag(raw_model: str) -> str:
    return MODEL_STRING_TO_TAG.get(raw_model, raw_model)


def _load_metrics_jsons(dir_path: Path):
    if not dir_path.exists():
        return []
    out = []
    for f in sorted(dir_path.glob("*.json")):
        if f.name.startswith("instability_"):
            continue
        with open(f) as fh:
            out.append(json.load(fh))
    return out


def _load_csv(dir_path: Path, task, model, condition, test3=False):
    fname = f"{task}_{model}_test3_{condition}.csv" if test3 else f"{task}_{model}_{condition}.csv"
    path = dir_path / fname
    return pd.read_csv(path) if path.exists() else None


def _ordering_condition_tags(task):
    if task == "t_dqi":
        return ["natural", "reverse", "broken_1"]
    n = 6 if task == "t_pop" else 8
    return [f"order_{i:02d}" for i in range(n)]


# --- Performance tables ---------------------------------------------------

def build_performance_table() -> pd.DataFrame:
    rows = []
    for test, dir_path in ((1, DIR_T1), (2, DIR_T2), (4, DIR_T4)):
        for m in _load_metrics_jsons(dir_path):
            rows.append({"test": test, "task": m["task"], "model": _model_tag(m["model"]),
                         "condition": m["condition"], "macro_f1": m["macro_f1"],
                         "n_valid": m["n_valid"], "n_invalid": m["n_invalid"]})
    for m in _load_metrics_jsons(DIR_T3):
        fs = m.get("full_sequence", {})
        rows.append({"test": 3, "task": m["task"], "model": _model_tag(m["model"]),
                     "condition": m["condition"], "macro_f1": fs.get("macro_f1"),
                     "n_valid": fs.get("n_valid"), "n_invalid": fs.get("n_invalid")})
    columns = ["test", "task", "model", "condition", "macro_f1", "n_valid", "n_invalid"]
    return pd.DataFrame(rows, columns=columns)


def build_per_class_table() -> pd.DataFrame:
    rows = []
    for test, dir_path in ((1, DIR_T1), (2, DIR_T2), (4, DIR_T4)):
        for m in _load_metrics_jsons(dir_path):
            for cls, f1 in m.get("per_class_f1", {}).items():
                rows.append({"test": test, "task": m["task"], "model": _model_tag(m["model"]),
                             "condition": m["condition"], "class": cls, "f1": f1})
    columns = ["test", "task", "model", "condition", "class", "f1"]
    return pd.DataFrame(rows, columns=columns)


# --- Instability: Test 1 / Test 2, computed here from raw prediction CSVs -

def test1_instability(task, model):
    a = _load_csv(DIR_T1, task, model, "minimal")
    b = _load_csv(DIR_T1, task, model, "extended")
    if a is None or b is None:
        return None
    merged = a.merge(b, on="doc_id", suffixes=("_min", "_ext"))
    if len(merged) == 0:
        return None
    return round(float((merged["predicted_min"] != merged["predicted_ext"]).mean()), 4)


def test2_instability(task, model):
    frames = []
    for cond in _ordering_condition_tags(task):
        df = _load_csv(DIR_T2, task, model, cond)
        if df is None:
            continue
        frames.append(df.set_index("doc_id")["predicted"].rename(cond))
    if len(frames) < 2:
        return None
    merged = pd.concat(frames, axis=1, join="inner")
    if len(merged) == 0:
        return None
    cols = merged.columns.tolist()
    n_pairs, total = 0, 0.0
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            total += (merged[cols[i]] != merged[cols[j]]).mean()
            n_pairs += 1
    return round(float(total / n_pairs), 4) if n_pairs else None


def test3_definition_instability(task, model, regime="full"):
    """regime: 'full_sequence' (all rows), or 'warmup'/'full' (window_regime
    slice). Reads Test 3's own per-condition CSVs directly -- each individual
    Test 3 run script (one per task x condition x model) writes its own CSV,
    so this needs no separate mid-pipeline aggregation step."""
    a = _load_csv(DIR_T3, task, model, "minimal", test3=True)
    b = _load_csv(DIR_T3, task, model, "extended", test3=True)
    if a is None or b is None:
        return None
    if regime != "full_sequence":
        a = a[a["window_regime"] == regime]
        b = b[b["window_regime"] == regime]
    merged = a.merge(b, on="doc_id", suffixes=("_min", "_ext"))
    if len(merged) == 0:
        return None
    return round(float((merged["predicted_min"] != merged["predicted_ext"]).mean()), 4)


def test3_ordering_instability(task, model, regime="full"):
    frames = []
    for cond in _ordering_condition_tags(task):
        df = _load_csv(DIR_T3, task, model, cond, test3=True)
        if df is None:
            continue
        if regime != "full_sequence":
            df = df[df["window_regime"] == regime]
        frames.append(df.set_index("doc_id")["predicted"].rename(cond))
    if len(frames) < 2:
        return None
    merged = pd.concat(frames, axis=1, join="inner")
    if len(merged) == 0:
        return None
    cols = merged.columns.tolist()
    n_pairs, total = 0, 0.0
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            total += (merged[cols[i]] != merged[cols[j]]).mean()
            n_pairs += 1
    return round(float(total / n_pairs), 4) if n_pairs else None


def test4_instability(model):
    """Doc-level flip rate between Test 4's two role-prompting conditions
    (expert vs. neutral persona) -- same 2-condition mean(a != b) convention
    as test1_instability(). T-POP only, since that's Test 4's only task."""
    a = _load_csv(DIR_T4, "t_pop", model, "expert")
    b = _load_csv(DIR_T4, "t_pop", model, "neutral")
    if a is None or b is None:
        return None
    merged = a.merge(b, on="doc_id", suffixes=("_exp", "_neu"))
    if len(merged) == 0:
        return None
    return round(float((merged["predicted_exp"] != merged["predicted_neu"]).mean()), 4)


def classify_dampening(without_window, with_window):
    """strong / modest / no_dampening, per the master log's honesty
    requirement -- a reported finding, not a target. None if either side is
    unavailable. Label is deliberately NOT the bare string "null" (or
    "None"/"NA"/etc.) -- pandas.read_excel()'s default na_values treats
    those as missing data, so a real "no effect" finding would silently
    read back as NaN, the same bug class as R's write_xlsx()-writes-"NULL"
    issue documented elsewhere in this project, just on the pandas side."""
    if without_window is None or with_window is None or without_window == 0:
        return None, None
    ratio = with_window / without_window
    if ratio <= 0.5:
        label = "strong"
    elif ratio <= 0.85:
        label = "modest"
    else:
        label = "no_dampening"
    return round(ratio, 4), label


def build_instability_comparison() -> pd.DataFrame:
    rows = []
    for task in TASKS:
        for model in MODELS:
            t1 = test1_instability(task, model)
            t2 = test2_instability(task, model)
            t3_def = test3_definition_instability(task, model, regime="full")
            t3_ord = test3_ordering_instability(task, model, regime="full")

            def_ratio, def_label = classify_dampening(t1, t3_def)
            ord_ratio, ord_label = classify_dampening(t2, t3_ord)

            rows.append({
                "task": task, "model": model,
                "test1_instability_no_window": t1,
                "test3_definition_instability_full_window": t3_def,
                "definition_dampening_ratio": def_ratio, "definition_dampening": def_label,
                "test2_instability_no_window": t2,
                "test3_ordering_instability_full_window": t3_ord,
                "ordering_dampening_ratio": ord_ratio, "ordering_dampening": ord_label,
                # Test 4 only covers T-POP -- None for t_dqi/t_cap rows.
                "test4_instability_role_prompting": test4_instability(model) if task == "t_pop" else None,
            })
    return pd.DataFrame(rows)


# --- Test 4 write-up -------------------------------------------------------

def build_test4_writeup() -> str:
    metrics = [m for m in _load_metrics_jsons(DIR_T4) if m["task"] == "t_pop"]
    lines = [
        "# Test 4 (Role Prompting) — T-POP Write-Up", "",
        f"Framing citation: {CITATION}.", "",
        "That study found expert personas are typically neutral-to-positive on average "
        "across 27 tasks/9 LLMs, but inconsistent and fragile to irrelevant persona "
        "detail. Report the actual direction/magnitude found below against this "
        "evidence — do not claim a stronger myth-bust than the data supports.", "",
    ]
    if not metrics:
        lines.append("No Test 4 results found yet — run Instruction 3 (`--test 4`) first.")
        return "\n".join(lines)

    lines += ["| Model | Condition | Macro F1 | N valid | N invalid |", "|---|---|---|---|---|"]
    for m in sorted(metrics, key=lambda x: (_model_tag(x["model"]), x["condition"])):
        lines.append(f"| {_model_tag(m['model'])} | {m['condition']} | {m['macro_f1']} | {m['n_valid']} | {m['n_invalid']} |")

    by_model = {}
    for m in metrics:
        by_model.setdefault(_model_tag(m["model"]), {})[m["condition"]] = m["macro_f1"]
    lines += ["", "**Expert − neutral delta (macro F1):**"]
    for model, d in by_model.items():
        if "expert" in d and "neutral" in d:
            lines.append(f"- {model}: {d['expert'] - d['neutral']:+.4f}")

    lines += ["", "**Instability (doc-level flip rate, expert vs. neutral persona):**"]
    for model in sorted(by_model):
        inst = test4_instability(model)
        if inst is not None:
            lines.append(f"- {model}: {inst:.4f}")
    return "\n".join(lines)


# --- Gaps report ------------------------------------------------------------

def build_gaps_report() -> str:
    gaps = []
    for task in TASKS:
        for model in MODELS:
            for variant in ("minimal", "extended"):
                if _load_csv(DIR_T1, task, model, variant) is None:
                    gaps.append(f"Test 1: {task} / {model} / {variant} — MISSING")
            for cond in _ordering_condition_tags(task):
                if _load_csv(DIR_T2, task, model, cond) is None:
                    gaps.append(f"Test 2: {task} / {model} / {cond} — MISSING")
            for cond in ("minimal", "extended", *_ordering_condition_tags(task)):
                if _load_csv(DIR_T3, task, model, cond, test3=True) is None:
                    gaps.append(f"Test 3: {task} / {model} / {cond} — MISSING")
    for model in MODELS:
        for cond in ("expert", "neutral"):
            if _load_csv(DIR_T4, "t_pop", model, cond) is None:
                gaps.append(f"Test 4: t_pop / {model} / {cond} — MISSING")
    if not gaps:
        return "# Gaps Report\n\nNo missing cells — full grid complete."
    return "\n".join(["# Gaps Report", "", f"{len(gaps)} missing condition(s):", ""] + [f"- {g}" for g in gaps])


def main():
    perf = build_performance_table()
    per_class = build_per_class_table()
    instab = build_instability_comparison()

    with pd.ExcelWriter(HERE / "performance_tables.xlsx") as writer:
        perf.to_excel(writer, sheet_name="performance", index=False)
        per_class.to_excel(writer, sheet_name="per_class_f1", index=False)
    instab.to_excel(HERE / "instability_comparison.xlsx", index=False)

    with open(HERE / "test4_writeup.md", "w") as f:
        f.write(build_test4_writeup())
    with open(HERE / "gaps_report.md", "w") as f:
        f.write(build_gaps_report())

    print(f"Performance rows: {len(perf)} | per-class rows: {len(per_class)} | instability rows: {len(instab)}")
    print(f"Wrote outputs to {HERE}")


if __name__ == "__main__":
    main()
