import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

INPUT_DIR = Path("../1 download data/data/clean")
DATA_DIR = Path("data")
OUTPUT_DIR = DATA_DIR / "prep"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["bills", "nyt_news"]

METADATA_COLS = {
    "bills": ["congress", "chamber", "sponsor_party", "year"],
    "nyt_news": ["year", "story_length"],
}

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(x):
    if not isinstance(x, str):
        return x
    x = unicodedata.normalize("NFC", x)
    x = CONTROL_CHARS_RE.sub("", x)
    x = WHITESPACE_RE.sub(" ", x).strip()
    return x


def read_dataset(name):
    path = INPUT_DIR / f"{name}.xlsx"
    if path.exists():
        return pd.read_excel(path)
    parts = sorted(INPUT_DIR.glob(f"{name}_part*.xlsx"))
    if not parts:
        raise FileNotFoundError(f"No input found for '{name}' in {INPUT_DIR}")
    return pd.concat([pd.read_excel(p) for p in parts], ignore_index=True)


def write_xlsx_safe(df, path, max_rows=1_048_576):
    if len(df) <= max_rows:
        df.to_excel(path, index=False)
        return 1
    base = path.with_suffix("")
    ext = path.suffix
    n_parts = -(-len(df) // max_rows)
    for i in range(n_parts):
        part = df.iloc[i * max_rows:(i + 1) * max_rows]
        part.to_excel(f"{base}_part{i + 1:02d}{ext}", index=False)
    return n_parts


config = {
    "normalize_unicode": "NFC",
    "strip_control_chars": True,
    "collapse_whitespace": True,
    "lowercase": False,
    "remove_stopwords": False,
    "remove_punctuation": False,
    "stem_or_lemmatize": False,
    "drop_duplicates": "exact text_clean match, per dataset",
    "drop_short_documents": False,
    "drop_empty_or_whitespace_only": True,
}
(OUTPUT_DIR / "clean_encoder_config.json").write_text(json.dumps(config, indent=2))

summary_lines = ["# Preprocessing summary -- encoder pipeline (2a_prep_encoders.py)", ""]

for name in DATASETS:
    df = read_dataset(name)
    n_in = len(df)

    df["text_clean"] = df["text"].map(clean_text)

    is_empty = df["text_clean"].isna() | (df["text_clean"].fillna("").str.strip() == "")
    n_empty = int(is_empty.sum())
    df = df[~is_empty]

    n_before_dedup = len(df)
    df = df.drop_duplicates(subset="text_clean", keep="first")
    n_duplicates = n_before_dedup - len(df)

    keep_cols = ["doc_id", "text_clean", "gold_label", "gold_label_code",
                 "gold_subtopic", "gold_subtopic_code", "language"] + METADATA_COLS[name]
    keep_cols = [c for c in keep_cols if c in df.columns]
    out = df[keep_cols].copy()

    out_path = OUTPUT_DIR / f"encoder_input_{name}.xlsx"
    n_parts = write_xlsx_safe(out, out_path)

    lengths = out["text_clean"].str.len()
    summary_lines += [
        f"## {name}",
        f"- rows in: {n_in}",
        f"- empty/whitespace-only dropped: {n_empty}",
        f"- exact-duplicate dropped: {n_duplicates}",
        f"- rows out: {len(out)}",
        f"- part-files written: {n_parts}",
        "- text length (characters) distribution: "
        f"min={lengths.min()}, p25={lengths.quantile(.25):.0f}, "
        f"median={lengths.median():.0f}, p75={lengths.quantile(.75):.0f}, max={lengths.max()}",
        "",
    ]

summary_text = "\n".join(summary_lines)
(DATA_DIR / "prep_summary_encoders.md").write_text(summary_text)
print(summary_text)
