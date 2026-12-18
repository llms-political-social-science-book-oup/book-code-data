##
## Test 2 -- Category Ordering. Dataset: t_dqi. Ordering: broken_1. Model: gpt-mini.
## Sebastian Vallejo, July 2026
## Via OpenAI API
## Ordering: category definitions AND their matching curated example
## reordered together (D3).
##

from openai import OpenAI
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import os
import re
import time
import json
from sklearn.metrics import f1_score

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    max_retries=8,
)

DATA_PATH = "../../../../data/kostovicova_paskhalis/eval_subset_t_dqi.xlsx"
RESULTS_DIR = "../chapter4_prompttest/Test 2 category ordering/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

data = pd.read_excel(DATA_PATH)
data.label_main.value_counts()

doc_ids = data.doc_id.tolist()
texts = data.text.tolist()
labels = data.label_main.tolist()

TASK = "t_dqi"
MODEL_TAG = "gpt-mini"
MODEL_STRING = "gpt-5.4-mini"
CONDITION = "broken_1"

CATEGORY_ORDER = ['2', '0', '3', '1']

prompt = """You are an expert at political text annotation. Your task is to classify a speech act from a public consultation on transitional justice in the former Yugoslavia (the RECOM process) according to its LEVEL OF JUSTIFICATION, following the Discourse Quality Index (DQI). The speech act is in Serbian/BCS; judge the argumentative structure regardless of language. The level of justification measures how thoroughly a speaker justifies a demand or position (for example, that something should or should not be done, or that a term, article, or procedure should be changed). Use the following 4-level scale: 2 (Qualified justification): one complete justification is given -- the speaker states a reason and makes the linkage explicit, explaining why the reason supports the demand. 0 (No justification): the speaker makes a demand or states a position but gives no reason for it; mere agreement, disagreement, or assertion. 3 (Sophisticated justification): at least two complete justifications are given -- either two complete reasons for the same demand, or complete reasons for two different demands. 1 (Inferior justification): a reason is given for the demand, but the link between the reason and the demand is incomplete -- the inference is only asserted, mentioned in passing, or left implicit.

Here are some examples:

Text: "Slazem se da su i ratni zlocini krsenja ljudskih prava, ali mislim da je krsenja prava previse siroko. Ja bih stavio krsenja ljudskih prava u nadleznosti komisije, jer krsenja ljudskih prava takodje podrazumevaju i ratne zlocine i genocid i zlocine protiv covecnosti."
Reasoning: The speaker proposes putting "human rights violations" within the commission's jurisdiction and gives a complete reason: that this term already encompasses war crimes, genocide, and crimes against humanity. The demand is linked to an explicit, fully articulated reason, forming one complete justification.
Answer: 2

Text: "Delim misljenje ovo za visoku strucnu spremu od kolege Branka Vorkapica."
Reasoning: The speaker simply states that he shares a colleague's opinion about the higher-qualification requirement. He endorses a position but gives no reason of his own to support it, so no justification is present.
Answer: 0

Text: "Ja bih mozda menjao ovaj termin naroda posto ce bit konfuzan u termin gradjani. Stav 2. clan 12. Da, u gradjana. Mislim da taj termin cesto - narod, puk, nacija - politicki atributi i ostale stvari da to cesto moze biti konfuzno. Ovo kad kazemo gradjani, pravno je determinisano pa znamo na sta se odnosi."
Reasoning: The speaker proposes replacing the term "narod" (people) with "gradjani" (citizens) and supports it with two complete reasons: first, that "narod", "puk", and "nacija" carry political connotations and are often confusing, and second, that "gradjani" is legally defined so its referent is clear. Two complete justifications are given for the same demand.
Answer: 3

Text: "ili da osoba mora biti diplomirana osoba, jer time mi odbijamo ljude koji su humanisti, a nisu mozda visoko obrazovani."
Reasoning: The speaker opposes requiring candidates to hold a degree and offers a reason -- that this would exclude people who are humanists but not formally highly educated. A reason is given, but it is asserted in a single clause and the inference is not fully developed, so the justification is inferior.
Answer: 1

Now classify the level of justification of the following speech act as 2, 0, 3, or 1. First give your reasoning in 2-3 sentences, then give your final classification on a new line in exactly this format: 
 Answer: 2 
 or 
 Answer: 0 
 or 
 Answer: 3 
 or 
 Answer: 1"""

CATEGORIES = [0, 1, 2, 3]


# helper

def parse_label(response):
    if "Answer:" not in response:
        return -1
    seg = response.split("Answer:")[-1]
    m = re.findall(r"[0-3]", seg)
    if not m:
        m = re.findall(r"[0-3]", response)
    if not m:
        return -1
    return int(m[0])


def classify(text):
    # gpt-5.5/gpt-5.4-mini are reasoning models: they reject temperature/top_p/
    # frequency_penalty/presence_penalty entirely (400 "Unsupported value ... only
    # the default (1) is supported") -- confirmed via a live diagnostic call. Do NOT
    # pass those params here, unlike the DeepInfra (mistral/gemma/llama) scripts.
    response = client.chat.completions.create(
        model=MODEL_STRING,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": f'Sentence: "{text}"\n\nClassification:'},
        ],
    )
    return response.choices[0].message.content.strip()


def safe_classify(text):
    """Auth/quota/model errors raise; any other transient error returns ""
    and is counted as unparseable, matching the populism/gender/parlacap
    _fs_1.py error policy."""
    try:
        return classify(text)
    except Exception as e:
        msg = str(e).lower()
        fatal_markers = (
        "authenticat",
        "invalid_api_key",
        "insufficient_quota",
        "exceeded your current quota",
        "billing",
        "no such model",
        "does not exist",
        "model_not_found",
        "401",
        "account is not active",
        "unsupported_value",
        "does not support",
        )
        if any(m in msg for m in fatal_markers):
            raise
        return ""


# quick test

test_response = safe_classify(texts[0])
print(f"Test response: {test_response!r}")
print(f"True label: {labels[0]}")
print(f"Parsed: {parse_label(test_response)}")

# run classification on all sentences, in parallel (D6)

WORKERS = int(os.environ.get("RERUN_WORKERS", "150"))
t0 = time.time()
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    raw_responses = list(tqdm(ex.map(safe_classify, texts), total=len(texts)))
total_time = time.time() - t0
print(f"\nDone in {int(total_time // 60)}m{int(total_time % 60):02d}s")

preds = [parse_label(r) for r in raw_responses]

# compute and save metrics

results_df = pd.DataFrame({
    "doc_id": doc_ids,
    "text": texts,
    "true_label": labels,
    "predicted": preds,
    "raw_response": raw_responses,
})
results_df.to_csv(f"{RESULTS_DIR}/{TASK}_{MODEL_TAG}_{CONDITION}.csv", index=False)

valid = results_df[results_df["predicted"] != -1].copy()
n_invalid = int((results_df["predicted"] == -1).sum())

f1_macro = f1_score(valid["true_label"], valid["predicted"], labels=CATEGORIES, average="macro", zero_division=0)
per_class_f1 = f1_score(valid["true_label"], valid["predicted"], labels=CATEGORIES, average=None, zero_division=0)

print(f"\n=== gpt-mini t_dqi, Test 2 (broken_1) ===")
print(f"Valid: {len(valid)}/{len(results_df)} (unparseable: {n_invalid})")
print(f"  Macro F1: {f1_macro:.3f}")

metrics = {
    "task": TASK,
    "model": MODEL_STRING,
    "condition": CONDITION,
    "category_order": CATEGORY_ORDER,
    "n_valid": int(len(valid)),
    "n_invalid": n_invalid,
    "macro_f1": round(float(f1_macro), 4),
    "per_class_f1": {str(lab): round(float(per_class_f1[i]), 4) for i, lab in enumerate(CATEGORIES)},
    "wall_clock_sec": round(total_time, 1),
}

with open(f"{RESULTS_DIR}/{TASK}_{MODEL_TAG}_{CONDITION}.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nSaved to", RESULTS_DIR)
