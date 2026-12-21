import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent / "common"))
from _common_bertopic import SEED, EMBEDDINGS, read_dataset, min_cluster_size_for, build_model, save_run

PREP_DIR = THIS_DIR.parent.parent / "2 preprocessing" / "data" / "prep"
OUT_DIR = THIS_DIR.parent / "data" / "runs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET = "nyt_news"
EMBED_TAG = "main_minilm"
VARIANT = "main_minilm_matchedK28"
BASE_VARIANT = "main_minilm_autoK"
TARGET_K = 28

df = read_dataset(PREP_DIR, DATASET)
docs = df["text_clean"].astype(str).tolist()
doc_ids = df["doc_id"].tolist()
mcs = min_cluster_size_for(len(docs))

model = build_model(mcs, EMBEDDINGS[EMBED_TAG])
t0 = time.time()
topics, _ = model.fit_transform(docs)
model.reduce_topics(docs, nr_topics=TARGET_K)
matched_topics = model.topics_
wall = time.time() - t0

save_run(model, doc_ids, DATASET, VARIANT,
         {"embedding_model": EMBEDDINGS[EMBED_TAG], "min_cluster_size": mcs,
           "base_variant": BASE_VARIANT, "target_k": TARGET_K},
         wall, matched_topics, OUT_DIR)
print(f"Done: bertopic {DATASET} {VARIANT} -- wall clock {wall:.1f}s")
