import json

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

EMBEDDINGS = {
    "main_minilm": "all-MiniLM-L6-v2",
    "alt_mpnet": "all-mpnet-base-v2",
}

N_TOP_WORDS = 10

_DEVICE = None


def get_device():
    """Probe whether CUDA actually works, not just whether it's present --
    some cluster GPU nodes (e.g. older-architecture cards) have no compiled
    kernels for the installed torch build, which only raises on a real op,
    not at torch.cuda.is_available(). Falls back to CPU rather than crashing
    the run. Cached so the (cheap) probe only runs once per process."""
    global _DEVICE
    if _DEVICE is not None:
        return _DEVICE
    if not torch.cuda.is_available():
        _DEVICE = "cpu"
        return _DEVICE
    try:
        x = torch.zeros(1, device="cuda") + 1
        torch.cuda.synchronize()
        _DEVICE = "cuda"
    except Exception:
        _DEVICE = "cpu"
    return _DEVICE


def build_embedder(model_name):
    # Resolved to an explicit SentenceTransformer (GPU-safe device) rather
    # than handed to FASTopic as a bare string, which would let it silently
    # pick CUDA internally.
    return SentenceTransformer(model_name, device=get_device())


def read_dataset(prep_dir, name):
    path = prep_dir / f"encoder_input_{name}.xlsx"
    if path.exists():
        return pd.read_excel(path)
    parts = sorted(prep_dir.glob(f"encoder_input_{name}_part*.xlsx"))
    if not parts:
        raise FileNotFoundError(f"No encoder_input found for '{name}' in {prep_dir}")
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


def topics_table(model, k):
    rows = []
    for topic_id in range(k):
        for rank, (term, weight) in enumerate(model.get_topic(topic_id, num_top_words=N_TOP_WORDS), start=1):
            rows.append({"topic_id": topic_id, "rank": rank, "term": term, "weight": float(weight)})
    return pd.DataFrame(rows)


def docassign_table(doc_ids, theta):
    # FASTopic is a mixture model (soft doc-topic distribution) -- top-3 +
    # weights, unlike BERTopic's hard clustering.
    assigned = theta.argmax(axis=1)
    top3_idx = np.argsort(-theta, axis=1)[:, :3]
    rows = []
    for i, doc_id in enumerate(doc_ids):
        top3 = top3_idx[i]
        top3_str = "|".join(f"{t}:{theta[i, t]:.3f}" for t in top3)
        rows.append({"doc_id": doc_id, "assigned_topic": int(assigned[i]), "top3_topics": top3_str})
    return pd.DataFrame(rows)


def save_run(model, doc_ids, dataset, variant, k, embed_model, theta, wall_clock, seed, out_dir, device=None):
    prefix = f"fastopic_{dataset}_{variant}"
    write_xlsx_safe(topics_table(model, k), out_dir / f"topics_{prefix}.xlsx")
    write_xlsx_safe(docassign_table(doc_ids, theta), out_dir / f"docassign_{prefix}.xlsx")
    runinfo = {
        "model": "fastopic", "dataset": dataset, "variant": variant,
        "k": k, "seed": seed, "embedding_model": embed_model,
        "wall_clock_seconds": wall_clock,
        "device": device,
    }
    (out_dir / f"runinfo_{prefix}.json").write_text(json.dumps(runinfo, indent=2))
    model.save(str(out_dir / f"model_{prefix}.zip"))
    return runinfo
