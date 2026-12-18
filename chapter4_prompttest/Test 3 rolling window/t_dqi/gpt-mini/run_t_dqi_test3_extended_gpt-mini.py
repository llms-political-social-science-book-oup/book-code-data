##
## Test 3 -- Rolling Window. Dataset: t_dqi. Condition: extended (definition-variant replication). Model: gpt-mini.
## Sebastian Vallejo, July 2026
## Via OpenAI API
## Sequential (D5/D6) -- processes the fixed Test-3 sequence one call at a time,
## since each prediction conditions on the model's own prior predictions in the
## window. Window size 100, FIFO, filled with the model's OWN predictions (not
## gold, per R6), appended after the curated examples and before the closing
## instruction -- curated examples are never displaced.
##

from openai import OpenAI
from tqdm import tqdm
from collections import deque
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

DATA_PATH = "../../../../data/kostovicova_paskhalis/test3_sequence_t_dqi.xlsx"
RESULTS_DIR = "../chapter4_prompttest/Test 3 rolling window/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

data = pd.read_excel(DATA_PATH).sort_values("seq_position").reset_index(drop=True)

TASK = "t_dqi"
MODEL_TAG = "gpt-mini"
MODEL_STRING = "gpt-5.4-mini"
CONDITION = "extended"
WINDOW_SIZE = 100

CATEGORY_ORDER = ['0', '1', '2', '3']

PERSONA_AND_DEFS = """You are an expert at political text annotation. Your task is to classify a speech act from a public consultation on transitional justice in the former Yugoslavia (the RECOM process) according to its LEVEL OF JUSTIFICATION, following the Discourse Quality Index (DQI). The speech act is in Serbian/BCS; judge the argumentative structure regardless of language. The level of justification measures how thoroughly a speaker justifies a demand or position (for example, that something should or should not be done, or that a term, article, or procedure should be changed). Use the following 4-level scale: 0 (No justification): the speaker makes a demand or states a position but gives no reason for it; mere agreement, disagreement, or assertion. 1 (Inferior justification): a reason is given for the demand, but the link between the reason and the demand is incomplete -- the inference is only asserted, mentioned in passing, or left implicit. 2 (Qualified justification): one complete justification is given -- the speaker states a reason and makes the linkage explicit, explaining why the reason supports the demand. 3 (Sophisticated justification): at least two complete justifications are given -- either two complete reasons for the same demand, or complete reasons for two different demands."""

EXAMPLES_TEXT = """Text: "Delim misljenje ovo za visoku strucnu spremu od kolege Branka Vorkapica."
Reasoning: The speaker simply states that he shares a colleague's opinion about the higher-qualification requirement. He endorses a position but gives no reason of his own to support it, so no justification is present.
Answer: 0

Text: "ili da osoba mora biti diplomirana osoba, jer time mi odbijamo ljude koji su humanisti, a nisu mozda visoko obrazovani."
Reasoning: The speaker opposes requiring candidates to hold a degree and offers a reason -- that this would exclude people who are humanists but not formally highly educated. A reason is given, but it is asserted in a single clause and the inference is not fully developed, so the justification is inferior.
Answer: 1

Text: "Slazem se da su i ratni zlocini krsenja ljudskih prava, ali mislim da je krsenja prava previse siroko. Ja bih stavio krsenja ljudskih prava u nadleznosti komisije, jer krsenja ljudskih prava takodje podrazumevaju i ratne zlocine i genocid i zlocine protiv covecnosti."
Reasoning: The speaker proposes putting "human rights violations" within the commission's jurisdiction and gives a complete reason: that this term already encompasses war crimes, genocide, and crimes against humanity. The demand is linked to an explicit, fully articulated reason, forming one complete justification.
Answer: 2

Text: "Ja bih mozda menjao ovaj termin naroda posto ce bit konfuzan u termin gradjani. Stav 2. clan 12. Da, u gradjana. Mislim da taj termin cesto - narod, puk, nacija - politicki atributi i ostale stvari da to cesto moze biti konfuzno. Ovo kad kazemo gradjani, pravno je determinisano pa znamo na sta se odnosi."
Reasoning: The speaker proposes replacing the term "narod" (people) with "gradjani" (citizens) and supports it with two complete reasons: first, that "narod", "puk", and "nacija" carry political connotations and are often confusing, and second, that "gradjani" is legally defined so its referent is clear. Two complete justifications are given for the same demand.
Answer: 3"""

CLOSING = """Now classify the level of justification of the following speech act as 0, 1, 2, or 3. First give your reasoning in 2-3 sentences, then give your final classification on a new line in exactly this format: 
 Answer: 0 
 or 
 Answer: 1 
 or 
 Answer: 2 
 or 
 Answer: 3"""

CATEGORIES = [0, 1, 2, 3]


def build_prompt(window):
    parts = [PERSONA_AND_DEFS, "Here are some examples:\n\n" + EXAMPLES_TEXT]
    if window:
        window_text = "\n\n".join(f'Text: "{t}"\nAnswer: {l}' for t, l in window)
        parts.append("Here is a record of recent classifications:\n\n" + window_text)
    parts.append(CLOSING)
    return "\n\n".join(parts)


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


def classify(system_prompt, text):
    # gpt-5.5/gpt-5.4-mini are reasoning models: they reject temperature/top_p/
    # frequency_penalty/presence_penalty entirely (400 "Unsupported value ... only
    # the default (1) is supported") -- confirmed via a live diagnostic call. Do NOT
    # pass those params here, unlike the DeepInfra (mistral/gemma/llama) scripts.
    response = client.chat.completions.create(
        model=MODEL_STRING,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f'Sentence: "{text}"\n\nClassification:'},
        ],
    )
    return response.choices[0].message.content.strip()


def safe_classify(system_prompt, text):
    """Auth/quota/model errors raise (halts the sequence -- a gap in the
    window would corrupt every subsequent position); any other transient
    error returns "" and is counted as unparseable."""
    try:
        return classify(system_prompt, text)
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


# sequential run -- one call at a time, window updated after each prediction

window = deque(maxlen=WINDOW_SIZE)
rows = []
t0 = time.time()
for _, row in tqdm(data.iterrows(), total=len(data)):
    system_prompt = build_prompt(list(window))
    raw_response = safe_classify(system_prompt, row["text"])
    predicted = parse_label(raw_response)
    regime = "full" if len(window) >= WINDOW_SIZE else "warmup"
    rows.append({
        "doc_id": row["doc_id"], "seq_position": int(row["seq_position"]), "text": row["text"],
        "true_label": row["label_main"], "predicted": predicted,
        "raw_response": raw_response, "window_regime": regime,
    })
    # window filled with the model's OWN predictions, not gold (R6/D5)
    window.append((row["text"], predicted if predicted != -1 else "unparseable"))
total_time = time.time() - t0
print(f"\nDone in {int(total_time // 60)}m{int(total_time % 60):02d}s")

results_df = pd.DataFrame(rows)
results_df.to_csv(f"{RESULTS_DIR}/{TASK}_{MODEL_TAG}_test3_{CONDITION}.csv", index=False)


def _metrics_slice(df_slice):
    valid = df_slice[df_slice["predicted"] != -1]
    n_invalid = int((df_slice["predicted"] == -1).sum())
    if len(valid) == 0:
        return {"macro_f1": None, "n_valid": 0, "n_invalid": n_invalid}
    macro_f1 = f1_score(valid["true_label"], valid["predicted"], labels=CATEGORIES, average="macro", zero_division=0)
    return {"macro_f1": round(float(macro_f1), 4), "n_valid": int(len(valid)), "n_invalid": n_invalid}


metrics = {
    "task": TASK, "model": MODEL_STRING, "condition": CONDITION,
    "category_order": CATEGORY_ORDER,
    "wall_clock_sec": round(total_time, 1),
    "full_sequence": _metrics_slice(results_df),
    "warmup_only": _metrics_slice(results_df[results_df["window_regime"] == "warmup"]),
    "window_full_only": _metrics_slice(results_df[results_df["window_regime"] == "full"]),
}

print(f"\n=== gpt-mini t_dqi, Test 3 (extended) ===")
print(metrics)

with open(f"{RESULTS_DIR}/{TASK}_{MODEL_TAG}_test3_{CONDITION}.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nSaved to", RESULTS_DIR)
