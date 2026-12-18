##
## Test 4 -- Role Prompting. Dataset: T-POP (Populism). Condition: expert. Model: gpt-mini.
## Sebastian Vallejo, July 2026
## Via OpenAI API
## Only the opening persona sentence differs between expert/neutral --
## definitions/examples/closing are shared, isolating the persona/expertise
## claim as the sole manipulated variable (R7). Framing citation for the
## myth-check: Luz de Araujo, P. H., Rottger, P., Hovy, D., & Roth, B. (2025).
## Principled Personas. arXiv:2508.19764.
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

DATA_PATH = "../../../../data/vanderveen_populism/eval_subset_t_pop.xlsx"
RESULTS_DIR = "../chapter4_prompttest/Test 4 role prompting/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

data = pd.read_excel(DATA_PATH)
data.label_main.value_counts()

doc_ids = data.doc_id.tolist()
texts = data.text.tolist()
labels = data.label_main.tolist()

TASK = "t_pop"
MODEL_TAG = "gpt-mini"
MODEL_STRING = "gpt-5.4-mini"
CONDITION = "expert"

prompt = """You are an expert at political text annotation. Your task is to classify a sentence from an American political speech (by a U.S. state governor or presidential candidate) as POPULIST, PLURALIST, or NEUTRAL, based on the kind of language it uses. Populist: the sentence frames politics as a moral struggle between a virtuous, unified 'the people' and a corrupt, self-serving elite or establishment -- praising the will of ordinary people and/or attacking elites, the government, the media, or political opponents as betraying or exploiting the people. Pluralist: the sentence expresses the opposite -- it embraces diversity, compromise, and cooperation across different groups, recognizes the legitimacy of disagreement and multiple interests, and calls for working together (for example, across parties) rather than dividing the people against an enemy. Neutral: the sentence is neither populist nor pluralist -- ordinary descriptive, factual, or policy language with no us-versus-them framing and no emphasis on diversity or cooperation.

Here are some examples:

Text: "The people have spoken and a new direction has been decided"
Reasoning: The sentence invokes "the people" as a unified body whose collective voice has decided the way forward. This appeal to the will of the ordinary people is a hallmark of populist language.
Answer: Populist

Text: "I know Washingtonians, and I know what we are capable of doing when we work together"
Reasoning: The sentence emphasizes what people can accomplish when they work together. Stressing cooperation rather than division is pluralist.
Answer: Pluralist

Text: "Our reserves are up, our exports are up, our state GDP is up"
Reasoning: The sentence simply reports that reserves, exports, and state GDP are all up. It is a factual statement with no us-versus-them framing and no appeal to diversity or cooperation, so it is neutral.
Answer: Neutral

Text: "And when I'm governor, we're going to clean up Jefferson City"
Reasoning: The speaker promises to clean up the state capital, casting the political establishment there as corrupt and in need of being purged on behalf of the people. This anti-establishment framing is populist.
Answer: Populist

Text: "May we never forget however that are honest disagreements and our freedom to express them are the essential rights and the great strengths of our great democracy"
Reasoning: The sentence celebrates honest disagreement and the freedom to express it as essential rights and strengths of democracy. Valuing diversity of views and legitimate disagreement is the essence of pluralism.
Answer: Pluralist

Text: "Three years ago, I promised Delawareans that at the end of my term, our economy would be stronger"
Reasoning: The sentence recounts a past promise that the economy would be stronger by the end of the term. It is ordinary descriptive language without populist or pluralist framing, so it is neutral.
Answer: Neutral

Text: "Instead government has taken more and more of our family's hard working income away to serve some people's political and/or financial self interests"
Reasoning: The sentence accuses the government of taking hardworking families' income to serve elites' political and financial self-interest. Pitting ordinary, hardworking people against a self-serving elite is classic populist language.
Answer: Populist

Text: "Let's work together on a bipartisan basis to put in place common-sense solutions that are sustainable: by adapting best practices that work and by innovating to find new approaches that fit Iowa"
Reasoning: The speaker calls for working together on a bipartisan basis to find sustainable, common-sense solutions. This appeal to cross-party cooperation and compromise is pluralist.
Answer: Pluralist

Text: "In the last six years the accomplishments of this system are very, very impressive"
Reasoning: The sentence describes the accomplishments of a system over six years as very impressive. This is plain evaluative description with neither populist nor pluralist content, so it is neutral.
Answer: Neutral

Text: "It is nothing but a dog and pony show for the media"
Reasoning: The sentence dismisses something as a staged "dog and pony show for the media," portraying the establishment and press as putting on a cynical performance. This contemptuous anti-elite framing is populist.
Answer: Populist

Text: "the question ultimately comes down to though who can take us to where we collectively want to go Republicans, Democrats, independents alike"
Reasoning: The sentence frames the goal as where the speaker says we collectively want to go, including Republicans, Democrats, and independents alike. Embracing all political groups together is pluralist.
Answer: Pluralist

Text: "People across America are watching Arizona, seeing how we implement this law, ready to jump on even the slightest misstep"
Reasoning: The sentence observes that people across America are watching how Arizona implements a law. It is a descriptive observation with no people-versus-elite framing and no emphasis on cooperation, so it is neutral.
Answer: Neutral

Text: "But the most devastating thing they have tried to do is redefine the American Dream"
Reasoning: The sentence casts an undefined "they" as having tried to do something devastating -- redefining the American Dream -- setting an elite enemy against the people's shared values. This us-versus-them framing is populist.
Answer: Populist

Text: "Rather, there is a very clear realization that we are all in this together, and an equally clear commitment to going our own way, in our own time, and within our own means"
Reasoning: The sentence stresses that we are all in this together while respecting that each can go their own way in their own time. Combining shared purpose with respect for differences is pluralist.
Answer: Pluralist

Text: "Its members are executives and business leaders who live and work in Nebraska"
Reasoning: The sentence factually describes a group's members as executives and business leaders who live and work in Nebraska. This is purely descriptive with no populist or pluralist framing, so it is neutral.
Answer: Neutral

Now classify the following sentence as 'Populist', 'Pluralist', or 'Neutral'. First give your reasoning in 1-2 sentences, then give your final classification on a new line in exactly this format: 
 Answer: Populist 
 or 
 Answer: Pluralist 
 or 
 Answer: Neutral"""

CATEGORIES = ['populist', 'pluralist', 'neutral']  # lowercase: matches gold label_main casing


# helper

def parse_label(response):
    if "Answer:" not in response:
        return -1
    answer = response.split("Answer:")[-1].strip().lower()
    if "populist" in answer:
        return "populist"
    elif "pluralist" in answer:
        return "pluralist"
    elif "neutral" in answer:
        return "neutral"
    return -1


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
    _fs_1.py error policy. "unsupported_value"/"does not support" are treated
    as fatal (not transient) -- a rejected parameter fails on every row, not
    occasionally, so it should halt loudly rather than silently return "" for
    every row."""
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

print(f"\n=== gpt-mini T-POP, Test 4 (expert) ===")
print(f"Valid: {len(valid)}/{len(results_df)} (unparseable: {n_invalid})")
print(f"  Macro F1: {f1_macro:.3f}")

metrics = {
    "task": TASK,
    "model": MODEL_STRING,
    "condition": CONDITION,
    "n_valid": int(len(valid)),
    "n_invalid": n_invalid,
    "macro_f1": round(float(f1_macro), 4),
    "per_class_f1": {str(lab): round(float(per_class_f1[i]), 4) for i, lab in enumerate(CATEGORIES)},
    "wall_clock_sec": round(total_time, 1),
}

with open(f"{RESULTS_DIR}/{TASK}_{MODEL_TAG}_{CONDITION}.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nSaved to", RESULTS_DIR)
