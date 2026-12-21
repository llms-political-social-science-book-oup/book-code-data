import json

import numpy as np
import pandas as pd
import torch
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from umap import UMAP

SEED = 20260708
np.random.seed(SEED)

EMBEDDINGS = {
    "main_minilm": "all-MiniLM-L6-v2",
    "alt_mpnet": "all-mpnet-base-v2",
}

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

# M6: not pinned by the instruction -- explicit, adjustable default, reported per run.
MIN_CLUSTER_SIZE_FLOOR = 10
MIN_CLUSTER_SIZE_FRACTION = 0.005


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


def min_cluster_size_for(n_docs):
    return max(MIN_CLUSTER_SIZE_FLOOR, round(MIN_CLUSTER_SIZE_FRACTION * n_docs))


def build_model(min_cluster_size, embedding_model):
    # embedding_model (a string) is resolved to an explicit SentenceTransformer
    # here -- rather than handed to BERTopic as a bare string, which would let
    # it silently pick CUDA internally -- so device selection is GPU-safe
    # (falls back to CPU on nodes whose GPU the installed torch can't use).
    # fit_transform(docs) downstream still stays the one visible
    # embed->reduce->cluster->label call (per instruction's pipeline()-style
    # principle); UMAP/HDBSCAN explicit only because M6 pins hyperparameters.
    device = get_device()
    embedder = SentenceTransformer(embedding_model, device=device)
    umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0,
                       random_state=SEED, metric="cosine")
    hdbscan_model = HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean",
                             cluster_selection_method="eom", prediction_data=True)
    model = BERTopic(embedding_model=embedder, umap_model=umap_model,
                      hdbscan_model=hdbscan_model, calculate_probabilities=False,
                      verbose=True)
    model._device_used = device
    return model


def topics_table(model):
    rows = []
    for topic_id in sorted(t for t in model.get_topics().keys() if t != -1):
        for rank, (term, weight) in enumerate(model.get_topic(topic_id), start=1):
            rows.append({"topic_id": topic_id, "rank": rank, "term": term, "weight": weight})
    return pd.DataFrame(rows)


def docassign_table(doc_ids, topics):
    # BERTopic is hard-clustering (HDBSCAN), not a mixture model -- no
    # top-3/weights column here (that's for FASTopic/LDA/STM).
    return pd.DataFrame({"doc_id": doc_ids, "assigned_topic": topics})


def save_run(model, doc_ids, dataset, variant, runinfo_extra, wall_clock, topics_assigned, out_dir):
    prefix = f"bertopic_{dataset}_{variant}"
    write_xlsx_safe(topics_table(model), out_dir / f"topics_{prefix}.xlsx")
    write_xlsx_safe(docassign_table(doc_ids, topics_assigned), out_dir / f"docassign_{prefix}.xlsx")
    k_discovered = len(set(t for t in topics_assigned if t != -1))
    n_outliers = sum(1 for t in topics_assigned if t == -1)
    runinfo = {
        "model": "bertopic",
        "dataset": dataset,
        "variant": variant,
        "k_discovered": k_discovered,
        "seed": SEED,
        "outlier_share": n_outliers / len(topics_assigned) if topics_assigned else None,
        "wall_clock_seconds": wall_clock,
        "device": getattr(model, "_device_used", None),
        **runinfo_extra,
    }
    (out_dir / f"runinfo_{prefix}.json").write_text(json.dumps(runinfo, indent=2, default=str))
    model.save(str(out_dir / f"model_{prefix}"), serialization="pickle")
    return runinfo
