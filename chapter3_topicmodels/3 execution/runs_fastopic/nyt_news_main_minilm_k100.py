import sys
import time
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent / "common"))
from _common_fastopic import EMBEDDINGS, build_embedder, get_device, read_dataset, save_run
from fastopic import FASTopic

SEED = 20260708
np.random.seed(SEED)
torch.manual_seed(SEED)

PREP_DIR = THIS_DIR.parent.parent / "2 preprocessing" / "data" / "prep"
OUT_DIR = THIS_DIR.parent / "data" / "runs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET = "nyt_news"
EMBED_TAG = "main_minilm"
K = 100
VARIANT = "main_minilm_k100"

df = read_dataset(PREP_DIR, DATASET)
docs = df["text_clean"].astype(str).tolist()
doc_ids = df["doc_id"].tolist()

# M3: everything but num_topics/doc_embed_model left at library defaults
# (vocab size, stopwords, epochs=200, OT alphas). doc_embed_model is a
# pre-built SentenceTransformer (GPU-safe device), not a bare string, so
# FASTopic doesn't silently pick CUDA internally on an unsupported GPU node.
device = get_device()
embedder = build_embedder(EMBEDDINGS[EMBED_TAG])
model = FASTopic(K, doc_embed_model=embedder, verbose=True)
t0 = time.time()
_, theta = model.fit_transform(docs)
wall = time.time() - t0

save_run(model, doc_ids, DATASET, VARIANT, K, EMBEDDINGS[EMBED_TAG], theta, wall, SEED, OUT_DIR, device=device)
print(f"Done: fastopic {DATASET} {VARIANT} -- wall clock {wall:.1f}s")
