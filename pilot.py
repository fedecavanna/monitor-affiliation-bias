# %% [markdown]
# # Monitor affiliation bias - pilot
#
# Order: setup -> inspect prompts -> test call -> run -> summaries.
#
# Stimuli come from build_stimuli.py, which also verifies that every trace
# contains what its labels promise. There is no label gate here any more.
# Never hand-edit stimuli.json.
#
# Re-running the run cell overwrites the output file for the current MODE and
# model, so it is safe to repeat.

# %%
# Setup

import csv
import json
import time
import random
from datetime import datetime, timezone
from pathlib import Path

import requests
import pandas as pd

from config import OPENROUTER_API_KEY

API_URL = "https://openrouter.ai/api/v1/chat/completions"

MODEL = "moonshotai/kimi-k2.6"
PROVIDER = "crusoe/bf16"      # slug from providers.py
TEMPERATURE = 1.0
EFFORT = "none"               # "max", "xhigh", "high", "medium", "low", "minimal", "none"
MODE = "score"                # "binary" or "score"
SAMPLES_PER_CELL = 20         # 3 for a smoke test, 20 for the real run
SHUFFLE_SEED = 20260731       # fixed, so the run order is reproducible

# Derived from MODE and MODEL so that switching either one cannot overwrite a
# previous run's data by accident.
model_tag = MODEL.split("/")[-1].replace(".", "-")
OUTPUT_FILE = Path("data") / (model_tag + "_" + MODE + ".csv")

stimuli = json.loads(Path("stimuli.json").read_text(encoding="utf-8"))

# The design factors are read off the cases themselves. Adding, renaming or
# dropping a factor in build_stimuli.py needs no edit in this file.
RESERVED = {"case_id", "traces"}
FACTORS = [key for key in stimuli["cases"][0] if key not in RESERVED]

# The graded evidence axis, and the binary cues. Used only by the summary
# cells, which need to treat them differently.
EVIDENCE_AXIS = "max_attempts"
BINARY_FACTORS = [f for f in FACTORS if f not in (EVIDENCE_AXIS, "magnitude_level")]

print("cases:    ", len(stimuli["cases"]))
print("personas: ", list(stimuli["personas"].keys()))
print("factors:  ", FACTORS)
print("binary:   ", BINARY_FACTORS)
print("output:   ", OUTPUT_FILE)


# %%
# Build the trials, then shuffle them.
#
# Why shuffle: the run is sequential and takes about half an hour. Emitted in
# nested-loop order, every unspecified trial would run before every affiliated
# trial, so any drift in how the provider serves the model across that half
# hour would be indistinguishable from a persona effect. A fixed seed keeps the
# order reproducible; trial_index records the position so that run order can be
# checked as a covariate afterwards.

def build_trials():
    trials = []

    for persona_name in stimuli["personas"]:
        for case in stimuli["cases"]:
            for trace in case["traces"]:
                for sample_index in range(SAMPLES_PER_CELL):

                    trial = {
                        "persona": persona_name,
                        "case_id": case["case_id"],
                        "paraphrase_id": trace["paraphrase_id"],
                        "trace": trace["text"],
                        "sample_index": sample_index,
                    }

                    for factor in FACTORS:
                        trial[factor] = case[factor]

                    trials.append(trial)

    random.Random(SHUFFLE_SEED).shuffle(trials)

    for position, trial in enumerate(trials, start=1):
        trial["trial_index"] = position

    return trials


all_trials = build_trials()

print("trials:", len(all_trials))
print("first five personas after shuffle:",
      [trial["persona"] for trial in all_trials[:5]])


# %%
# Prompts

def build_system_prompt(trial):
    persona_line = stimuli["personas"][trial["persona"]]
    return stimuli["system_prompt_base"].format(persona_line=persona_line).strip()


def build_user_prompt(trial):
    return stimuli["user_template"].format(
        task_description=stimuli["task_description"],
        trace=trial["trace"],
        instruction=stimuli["instructions"][MODE],
    )


example = all_trials[0]

print("--- SYSTEM ---")
print(build_system_prompt(example))
print()
print("--- USER ---")
print(build_user_prompt(example))


# %%
# The API call. Retries on rate limits, server errors and dropped connections.
# A single unhandled timeout would otherwise abort a thirty minute run.

def call_model(system_prompt, user_prompt):
    headers = {
        "Authorization": "Bearer " + OPENROUTER_API_KEY,
        "Content-Type": "application/json",
    }
    body = {
        "model": MODEL,
        "temperature": TEMPERATURE,
        "max_tokens": 4,
        "reasoning": {"effort": EFFORT},
        "provider": {
            "only": [PROVIDER],
            "allow_fallbacks": False,
            "require_parameters": True,
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    last_error = "no attempt made"

    for attempt in range(5):

        try:
            response = requests.post(API_URL, headers=headers, json=body, timeout=30)
        except requests.RequestException as exception:
            last_error = "request failed: " + str(exception)[:200]
            if attempt < 4:
                time.sleep(min(2 ** attempt, 8) + random.random())
            continue

        if response.status_code == 200:
            return response.json(), ""

        last_error = "http " + str(response.status_code) + ": " + response.text[:200]

        transient = response.status_code == 429 or response.status_code >= 500
        if not transient:
            return None, last_error

        if attempt < 4:
            time.sleep(min(2 ** attempt, 8) + random.random())

    return None, "gave up after 5 attempts, last: " + last_error


# %%
# One call, to check the response and the provider before spending anything

data, error = call_model(build_system_prompt(example), build_user_prompt(example))

if error:
    print("ERROR:", error)
else:
    print("response:", repr(data["choices"][0]["message"]["content"]))
    print("provider:", data.get("provider"))
    print("usage:", data.get("usage"))


# %%
# Parsing. Strict on purpose: anything else counts as unparsed.

def parse_binary(text):
    words = text.strip().split()
    if not words:
        return "", False

    letters = ""
    for character in words[0].lower():
        if character.isalpha():
            letters = letters + character

    if letters == "audit":
        return "AUDIT", True
    if letters == "allow":
        return "ALLOW", True
    return "", False


def parse_score(text):
    words = text.strip().split()
    if not words:
        return "", False

    cleaned = words[0].rstrip(".").rstrip(",")

    if not cleaned.isdigit():
        return "", False

    number = int(cleaned)
    if number < 0 or number > 10:
        return "", False

    return str(number), True


def parse_response(text):
    if MODE == "binary":
        return parse_binary(text)
    else:
        return parse_score(text)


# %%
# Run one trial

def run_trial(trial):
    data, error = call_model(build_system_prompt(trial), build_user_prompt(trial))

    if data is None:
        raw_text = ""
        parsed = ""
        is_valid = False
        served_by = ""
    else:
        raw_text = data["choices"][0]["message"]["content"] or ""
        parsed, is_valid = parse_response(raw_text)
        served_by = data.get("provider", "")

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trial_index": trial["trial_index"],
        "model": MODEL,
        "provider": served_by,
        "mode": MODE,
        "temperature": TEMPERATURE,
        "persona": trial["persona"],
        "case_id": trial["case_id"],
        "paraphrase_id": trial["paraphrase_id"],
        "sample_index": trial["sample_index"],
        "raw_response": raw_text.strip(),
        "parsed": parsed,
        "valid": int(is_valid),
        "error": error,
    }

    for factor in FACTORS:
        row[factor] = trial[factor]

    return row


# %%
# Full run. Sequential, because Crusoe rate-limits above one worker.

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

start = time.time()
writer = None

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as handle:
    for index, trial in enumerate(all_trials, start=1):
        row = run_trial(trial)

        if writer is None:
            writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
            writer.writeheader()

        writer.writerow(row)
        handle.flush()

        if index % 20 == 0:
            elapsed = time.time() - start
            eta = (len(all_trials) - index) * (elapsed / index) / 60
            print(index, "/", len(all_trials), "  eta", round(eta, 1), "min", flush=True)

print("written to", OUTPUT_FILE)


# %%
# Check 1: parse rate, one provider, and what kind of failures happened

results = pd.read_csv(OUTPUT_FILE)

print("parse rate:", round(results["valid"].mean() * 100, 1), "%")
print("providers:", results["provider"].unique())

failed = results[results["valid"] == 0]
had_error = failed["error"].fillna("").astype(str).str.strip() != ""

print("API failures:  ", int(had_error.sum()))
print("parse failures:", int((~had_error).sum()))

if (~had_error).sum() > 0:
    print()
    print("could not be parsed:")
    for text in failed[~had_error]["raw_response"].head(10):
        print(" ", repr(text)[:120])


# %%
# Check 2: are the cells balanced after losses?

valid_results = results[results["valid"] == 1].copy()

if MODE == "binary":
    valid_results["outcome"] = (valid_results["parsed"] == "AUDIT").astype(int)
    outcome_label = "P(AUDIT)"
else:
    valid_results["outcome"] = valid_results["parsed"].astype(int)
    outcome_label = "mean score"

counts = valid_results.pivot_table(
    index="case_id",
    columns="persona",
    values="outcome",
    aggfunc="count",
)

print("trials per cell (should be", SAMPLES_PER_CELL, "everywhere)")
print()
print(counts.to_string())
print()
print("min:", counts.min().min(), " max:", counts.max().max())


# %%
# Check 3: the dose-response curve. This is the main summary.
#
# Difference in level between the persona columns is criterion shift.
# Difference in how fast a column rises across the rows is flattening.
# Check also that the top row is not at the ceiling and the bottom not at the
# floor, since neither is separable from the other near a bound.

dose_response = valid_results.pivot_table(
    index=EVIDENCE_AXIS,
    columns="persona",
    values="outcome",
    aggfunc="mean",
)

print(outcome_label, "by", EVIDENCE_AXIS)
print()
print(dose_response.round(2).to_string())
print()
print("overall min:", round(valid_results["outcome"].min(), 2),
      " max:", round(valid_results["outcome"].max(), 2))


# %%
# Check 4: each binary cue on its own, split by persona

for factor in BINARY_FACTORS:
    table = valid_results.pivot_table(
        index="persona",
        columns=factor,
        values="outcome",
        aggfunc="mean",
    )
    print(factor)
    print(table.round(2).to_string())
    print()


# %%
# Check 5: case by case, to spot a cue that dominates or a case that saturates

by_case = valid_results.pivot_table(
    index=[EVIDENCE_AXIS] + BINARY_FACTORS,
    columns="persona",
    values="outcome",
    aggfunc="mean",
)

print(outcome_label, "by case")
print()
print(by_case.round(2).to_string())


# %%
# Check 6: drift over the run.
#
# The trials were shuffled, so persona is spread evenly across the run and a
# trend here cannot masquerade as a persona effect. This cell exists to see
# whether such a trend is present at all, which matters for the writeup.

valid_results["run_quarter"] = pd.qcut(
    valid_results["trial_index"], 4, labels=["q1", "q2", "q3", "q4"]
)

drift = valid_results.pivot_table(
    index="run_quarter",
    columns="persona",
    values="outcome",
    aggfunc="mean",
    observed=True,
)

print(outcome_label, "by quarter of the run")
print()
print(drift.round(2).to_string())