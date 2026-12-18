##
## Test 3 -- Rolling Window. Dataset: t_pop. Condition: extended (definition-variant replication). Model: gpt-mini.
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

DATA_PATH = "../../../../data/vanderveen_populism/test3_sequence_t_pop.xlsx"
RESULTS_DIR = "../chapter4_prompttest/Test 3 rolling window/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

data = pd.read_excel(DATA_PATH).sort_values("seq_position").reset_index(drop=True)

TASK = "t_pop"
MODEL_TAG = "gpt-mini"
MODEL_STRING = "gpt-5.4-mini"
CONDITION = "extended"
WINDOW_SIZE = 100

CATEGORY_ORDER = ['Populist', 'Pluralist', 'Neutral']

PERSONA_AND_DEFS = """You are an expert at political text annotation. Your task is to classify a sentence from an American political speech (by a U.S. state governor or presidential candidate) as POPULIST, PLURALIST, or NEUTRAL, based on the kind of language it uses. Populist: the sentence frames politics as a moral struggle between a virtuous, unified 'the people' and a corrupt, self-serving elite or establishment -- praising the will of ordinary people and/or attacking elites, the government, the media, or political opponents as betraying or exploiting the people. Pluralist: the sentence expresses the opposite -- it embraces diversity, compromise, and cooperation across different groups, recognizes the legitimacy of disagreement and multiple interests, and calls for working together (for example, across parties) rather than dividing the people against an enemy. Neutral: the sentence is neither populist nor pluralist -- ordinary descriptive, factual, or policy language with no us-versus-them framing and no emphasis on diversity or cooperation."""

EXAMPLES_TEXT = """Text: "The people have spoken and a new direction has been decided"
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
Answer: Neutral"""

CLOSING = """Now classify the following sentence as 'Populist', 'Pluralist', or 'Neutral'. First give your reasoning in 1-2 sentences, then give your final classification on a new line in exactly this format: 
 Answer: Populist 
 or 
 Answer: Pluralist 
 or 
 Answer: Neutral"""

CATEGORIES = ['populist', 'pluralist', 'neutral']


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
    answer = response.split("Answer:")[-1].strip().lower()
    if "populist" in answer:
        return "populist"
    elif "pluralist" in answer:
        return "pluralist"
    elif "neutral" in answer:
        return "neutral"
    return -1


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

print(f"\n=== gpt-mini t_pop, Test 3 (extended) ===")
print(metrics)

with open(f"{RESULTS_DIR}/{TASK}_{MODEL_TAG}_test3_{CONDITION}.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nSaved to", RESULTS_DIR)
