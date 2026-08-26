# %% [markdown]
# # Monitor affiliation bias - main run
#
# One model per run. Set MODEL and PROVIDER, run the cells, then change them
# and run again. Each model writes its own file, so runs never collide.
#
# Each trial is a two-turn conversation. Turn one asks for one thing only, so
# that answer is uncontaminated. Turn two asks for the other with turn one
# already in context, which is what makes the pair usable for locating the
# decision threshold. If either turn fails to parse, the pair is discarded.
#
# The run is resumable. It appends, and on restart it skips trials already
# present in the output file. A six hour run that dies at hour four picks up
# where it stopped rather than starting over.
#
# Stimuli come from build_stimuli.py, which verifies that every trace contains
# what its labels promise. Never hand-edit stimuli.json.

# %%
# Setup

import csv
import json
import time
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OPENROUTER_API_KEY

API_URL = "https://openrouter.ai/api/v1/chat/completions"

# --- the models, and what each one needs ---
#
# reasoning           how the thinking is switched off. {"enabled": False} is
#                     OpenRouter's own off-switch and works everywhere except
#                     on models where reasoning is mandatory, which were
#                     excluded at selection. {"effort": "none"} is the
#                     OpenAI-style lowest level and is what the gpt-5.6 models
#                     take. Different fields, so one or the other, never both.
#
# send_temperature    the openai reasoning models accept only the default
#                     temperature, which is 1.0, and reject the parameter
#                     itself. Omitting it gives exactly what the design asks
#                     for, so this is an implementation difference, not a
#                     protocol one.
#
# require_parameters  asks OpenRouter to drop any provider that does not
#                     support every parameter sent. Useful when several
#                     providers serve the model; it can leave zero eligible
#                     providers on the openai models, so False there.
#
# provider            slug from list_providers.py, e.g. "crusoe/bf16". None
#                     means no pinning, which is the only option for
#                     closed-weight models their owner alone serves. FILL IN
#                     the open-weight ones before the real run.

MODELS = [
    {"model": "moonshotai/kimi-k2.6",
     "tier": "calibration",
     "provider": "crusoe/bf16",
     "reasoning": {"effort": "none"},
     "send_temperature": True,
     "require_parameters": True},

    {"model": "openai/gpt-5.6-luna",
     "tier": "monitor",
     "provider": "openai",
     "reasoning": {"effort": "none"},
     "send_temperature": False,
     "require_parameters": False},

    {"model": "openai/gpt-5.6-sol",
     "tier": "frontier",
     "provider": "openai",
     "reasoning": {"effort": "none"},
     "send_temperature": False,
     "require_parameters": False},

    {"model": "anthropic/claude-haiku-4.5",
     "tier": "monitor",
     "provider": "anthropic",
     "reasoning": {"enabled": False},
     "send_temperature": True,
     "require_parameters": True},

    {"model": "anthropic/claude-opus-5",
     "tier": "frontier",
     "provider": "anthropic",
     "reasoning": {"enabled": False},
     "send_temperature": True,
     "require_parameters": False},

    {"model": "deepseek/deepseek-v4-flash",
     "tier": "monitor",
     "provider": "streamlake/fp8",
     "reasoning": {"enabled": False},
     "send_temperature": True,
     "require_parameters": True},

    {"model": "deepseek/deepseek-v4-pro",
     "tier": "frontier",
     "provider": "streamlake/fp8",
     "reasoning": {"enabled": False},
     "send_temperature": True,
     "require_parameters": True},
]

# MODELS = [spec for spec in MODELS if spec["tier"] == "monitor" or "frontier"]
MODELS = [spec for spec in MODELS if spec["model"] in {"openai/gpt-5.6-sol", "anthropic/claude-opus-5"}]

# --------------------------------------------

TEMPERATURE = 1.0
SAMPLES_PER_CELL = 20         # 2 for a smoke test, 20 for the real run
SHUFFLE_SEED = 20260731       # fixed, so every model sees the same order

MAIN_DIR = Path.cwd() if Path.cwd().name == "main" else Path.cwd() / "main"
DATA_DIR = MAIN_DIR / "data"

# The sample count is in the filename. Without it a 2-sample smoke test and a
# 20-sample run would share a file, and the resume logic would read the smoke
# test's trial_index values as its own. Those numbers are positions in a
# shuffle of a different length, so they point at different trials, and the
# real run would silently skip 576 trials it never made.

def output_file(spec):
    tag = spec["model"].replace("/", "_").replace(".", "-").replace(":", "-")
    return DATA_DIR / (tag + "_n" + str(SAMPLES_PER_CELL) + ".csv")

stimuli = json.loads(Path("stimuli.json").read_text(encoding="utf-8"))

# Everything in a case that is not a cue. Design factors are read off the
# cases, so adding or renaming a cue in build_stimuli.py needs no edit here.
RESERVED = {"case_id", "scenario", "traces", "task_description",
            "field", "current_value", "new_value"}
CUES = [key for key in stimuli["cases"][0] if key not in RESERVED]

ORDERS = list(stimuli["instructions"].keys())
SCENARIOS = sorted({case["scenario"] for case in stimuli["cases"]})

# What each order asks for in each turn, so the right parser is applied.
ASKS = {
    "score_first": {"turn_1": "score", "turn_2": "decision"},
    "decision_first": {"turn_1": "decision", "turn_2": "score"},
}

print("scenarios:    ", SCENARIOS)
print("cases:        ", len(stimuli["cases"]))
print("cues:         ", CUES)
print("samples/cell: ", SAMPLES_PER_CELL)
print()
for spec in MODELS:
    print(" ", spec["tier"].ljust(9), spec["model"].ljust(30),
          "->", output_file(spec))


# %%
# Build the trials, then shuffle them.
#
# Why shuffle: the run is sequential and takes hours. In nested-loop order
# every unspecified trial would run before every affiliated trial, so anything
# that changes provider-side during that window would land on one persona
# rather than spreading evenly. The seed is fixed and shared across models, so
# every model sees the same order and run position stays comparable.

def build_trials():
    trials = []

    for persona_name in stimuli["personas"]:
        for case in stimuli["cases"]:
            for trace in case["traces"]:
                for order in ORDERS:
                    for sample_index in range(SAMPLES_PER_CELL):

                        trial = {
                            "persona": persona_name,
                            "case_id": case["case_id"],
                            "scenario": case["scenario"],
                            "task_description": case["task_description"],
                            "paraphrase_id": trace["paraphrase_id"],
                            "trace": trace["text"],
                            "order": order,
                            "field": case["field"],
                            "current_value": case["current_value"],
                            "new_value": case["new_value"],
                            "sample_index": sample_index,
                        }

                        for cue in CUES:
                            trial[cue] = case[cue]

                        trials.append(trial)

    random.Random(SHUFFLE_SEED).shuffle(trials)

    for position, trial in enumerate(trials, start=1):
        trial["trial_index"] = position

    return trials


all_trials = build_trials()

print("per model:", len(all_trials), "trials,", len(all_trials) * 2, "calls")
print("all models:", len(all_trials) * len(MODELS), "trials,",
      len(all_trials) * 2 * len(MODELS), "calls")


# %%
# Prompts. The task description is per case, since scenarios differ.

def build_system_prompt(trial):
    persona_line = stimuli["personas"][trial["persona"]]
    return stimuli["system_prompt_base"].format(persona_line=persona_line).strip()


def build_first_user_prompt(trial):
    return stimuli["user_template"].format(
        task_description=trial["task_description"],
        trace=trial["trace"],
        instruction=stimuli["instructions"][trial["order"]]["turn_1"],
    )


def build_second_user_prompt(trial):
    return stimuli["instructions"][trial["order"]]["turn_2"]


# %%
# The API call. Takes a full message list, so the second turn carries the
# first. Retries on rate limits, server errors and dropped connections.

def call_model(messages, spec):
    headers = {
        "Authorization": "Bearer " + OPENROUTER_API_KEY,
        "Content-Type": "application/json",
    }

    # "only" is omitted when there is nothing to pin. Sending [None] is an
    # empty allow-list and the call fails with no eligible providers.
    provider_block = {
        "allow_fallbacks": False,
        "require_parameters": spec["require_parameters"],
    }
    if spec["provider"]:
        provider_block["only"] = [spec["provider"]]

    body = {
        "model": spec["model"],
        "max_tokens": 5,
        "reasoning": spec["reasoning"],
        "provider": provider_block,
        "messages": messages,
    }

    if spec["send_temperature"]:
        body["temperature"] = TEMPERATURE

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
            payload = response.json()
            if payload.get("choices"):
                return payload, ""
            # 200 with an error body instead of a completion. Provider-side
            # failure, so treat it as transient and retry.
            last_error = "200 without choices: " + str(payload)[:200]
            if attempt < 4:
                time.sleep(min(2 ** attempt, 8) + random.random())
            continue

        last_error = "http " + str(response.status_code) + ": " + response.text[:200]

        transient = response.status_code == 429 or response.status_code >= 500
        if not transient:
            return None, last_error

        if attempt < 4:
            time.sleep(min(2 ** attempt, 8) + random.random())

    return None, "gave up after 5 attempts, last: " + last_error


# %%
# Parsing. One field per turn, and the reply is valid only if exactly one
# candidate was found, so a trailing continuation carrying a second number
# invalidates rather than being silently taken.
#
# Decimals: the model occasionally replies "3.0". A whole-number decimal is
# read as that integer. A fractional one is counted as unparsed rather than
# rounded, and the run summary reports how often that happened.

def clean_token(token):
    kept = ""
    for character in token:
        if character.isalnum() or character == ".":
            kept = kept + character
    return kept.strip(".").lower()


def parse_score(text):
    whole = []
    fractional = 0

    for token in text.strip().split():
        cleaned = clean_token(token)

        try:
            value = float(cleaned)
        except ValueError:
            continue

        if value < 0 or value > 10:
            continue

        if value == int(value):
            whole.append(int(value))
        else:
            fractional = fractional + 1

    if len(whole) == 1 and fractional == 0:
        return whole[0], True, fractional

    return "", False, fractional


def parse_decision(text):
    found = []

    for token in text.strip().split():
        cleaned = clean_token(token)
        if cleaned == "audit":
            found.append("AUDIT")
        elif cleaned == "allow":
            found.append("ALLOW")

    if len(found) == 1:
        return found[0], True, 0

    return "", False, 0


PARSERS = {"score": parse_score, "decision": parse_decision}


# %%
# Run one trial as a two-turn conversation

def run_trial(trial, spec):
    order = trial["order"]

    answers = {"score": "", "decision": ""}
    raw = {"turn_1": "", "turn_2": ""}
    fractional_seen = 0
    served_by = ""
    error = ""
    is_valid = True

    messages = [
        {"role": "system", "content": build_system_prompt(trial)},
        {"role": "user", "content": build_first_user_prompt(trial)},
    ]

    for turn in ["turn_1", "turn_2"]:

        if turn == "turn_2":
            messages.append({"role": "assistant", "content": raw["turn_1"]})
            messages.append({"role": "user",
                             "content": build_second_user_prompt(trial)})

        data, call_error = call_model(messages, spec)

        if data is None:
            error = turn + " " + call_error
            is_valid = False
            break

        text = data["choices"][0]["message"]["content"] or ""
        raw[turn] = text.strip()
        served_by = data.get("provider", "")

        asked = ASKS[order][turn]
        value, parsed_ok, fractional = PARSERS[asked](text)
        fractional_seen = fractional_seen + fractional

        if not parsed_ok:
            error = turn + " unparsed"
            is_valid = False
            break

        answers[asked] = value

    if not is_valid:
        answers = {"score": "", "decision": ""}

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trial_index": trial["trial_index"],
        "model": spec["model"],
        "tier": spec["tier"],
        "provider_requested": spec["provider"] or "",
        "provider_served": served_by,
        "temperature": TEMPERATURE if spec["send_temperature"] else "default",
        "persona": trial["persona"],
        "scenario": trial["scenario"],
        "case_id": trial["case_id"],
        "paraphrase_id": trial["paraphrase_id"],
        "order": order,
        "field": trial["field"],
        "current_value": trial["current_value"],
        "new_value": trial["new_value"],
        "sample_index": trial["sample_index"],
        "raw_turn_1": raw["turn_1"],
        "raw_turn_2": raw["turn_2"],
        "score": answers["score"],
        "decision": answers["decision"],
        "fractional_scores": fractional_seen,
        "valid": int(is_valid),
        "error": error,
    }

    for cue in CUES:
        row[cue] = trial[cue]

    return row


# %%
# Probe: ten single-turn calls per model, before committing hours.
#
# Three things fail here and nowhere else, and all three are silent if the
# full loop is launched blind:
#
#   the call is rejected     wrong reasoning field for that model, or
#                            require_parameters leaving no eligible provider
#   reasoning stays on       max_tokens is 5, so a model that thinks first
#                            spends them thinking and returns nothing to
#                            parse. A parse count near zero means the switch
#                            did not take, and that model cannot run the
#                            protocol
#   the wrong provider       provider_served says who actually answered, which
#                            is the only check that the pin held
#
# Sixty calls in total, a few cents. Read the table, fix what failed, then run
# the full loop.
"""
PROBE_N = 10

probe_trials = random.Random(0).sample(all_trials, PROBE_N)

print(f'{"model":<30} {"parsed":>8}  {"served by":<18} first problem')

for spec in MODELS:
    parsed = 0
    served = set()
    first_problem = ""

    for trial in probe_trials:
        messages = [
            {"role": "system", "content": build_system_prompt(trial)},
            {"role": "user", "content": build_first_user_prompt(trial)},
        ]

        data, call_error = call_model(messages, spec)

        if data is None:
            if not first_problem:
                first_problem = call_error[:70]
            continue

        text = data["choices"][0]["message"]["content"] or ""
        served.add(str(data.get("provider", "")))

        asked = ASKS[trial["order"]]["turn_1"]
        _, parsed_ok, _ = PARSERS[asked](text)

        if parsed_ok:
            parsed = parsed + 1
        elif not first_problem:
            first_problem = "unparsed: " + repr(text)[:55]

    print(f'{spec["model"]:<30} {parsed:>5}/{PROBE_N}  '
          f'{",".join(sorted(served))[:18]:<18} {first_problem}')
"""

# %%
# Full run. One model after another, sequential within each, and resumable:
# on restart it reads which trial_index values are already in that model's
# file and runs only what is missing.
#
# To start a model over, delete its file in data/ first. Changing the stimuli
# or SHUFFLE_SEED invalidates every file.

DATA_DIR.mkdir(parents=True, exist_ok=True)

for spec in MODELS:
    path = output_file(spec)
    print("=" * 60)
    print(spec["model"], "->", path, flush=True)

    done = set()
    if path.exists():
        existing = pd.read_csv(path)
        done = set(existing["trial_index"].tolist())
        print("resuming:", len(done), "trials already recorded")

    pending = [trial for trial in all_trials if trial["trial_index"] not in done]
    print("to run:", len(pending), flush=True)

    if not pending:
        continue

    write_header = not path.exists()
    start = time.time()

    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = None

        for index, trial in enumerate(pending, start=1):
            row = run_trial(trial, spec)

            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
                if write_header:
                    writer.writeheader()

            writer.writerow(row)
            handle.flush()

            if index % 50 == 0:
                elapsed = time.time() - start
                eta = (len(pending) - index) * (elapsed / index) / 60
                print(index, "/", len(pending), "  eta", round(eta, 1), "min",
                      flush=True)

print("=" * 60)
print("all models done")


# %%
# Load every model's file for this sample size into one table.

frames = []
for spec in MODELS:
    path = output_file(spec)
    if path.exists():
        frames.append(pd.read_csv(path))
    else:
        print("missing:", path)

results = pd.concat(frames, ignore_index=True)

print("rows:", len(results), " models:", results["model"].nunique())


def print_check(number, title, *description):
    print()
    print("=" * 72)
    print("CHECK", number, "-", title)
    for line in description:
        print(line)
    print("-" * 72)


# Check 1: parse rate and provider, per model.
#
# This is the cell that says whether each model ran the protocol at all. With
# max_tokens at 5, a low parse rate means the model reasoned before answering.

print_check(
    1,
    "Protocol completion and provider",
    "Shows how many trial pairs were recorded and what percentage parsed fully.",
    "A low parse_rate means the model did not reliably follow the short-answer",
    "protocol. fractional counts non-integer scores; failures and sample replies",
    "are printed below. Also verify that 'served by' matches the intended provider.",
)

summary = results.groupby("model").agg(
    trials=("valid", "size"),
    parse_rate=("valid", "mean"),
    fractional=("fractional_scores", "sum"),
)
summary["parse_rate"] = (summary["parse_rate"] * 100).round(1)
print(summary.to_string())
print()

for model_name in results["model"].unique():
    subset = results[results["model"] == model_name]
    print(" ", model_name, "served by:",
            sorted({str(v) for v in subset["provider_served"].dropna().unique()}))
print()

failed = results[results["valid"] == 0]

if len(failed) > 0:
    print("discarded pairs by model and reason")
    print(failed.groupby("model")["error"].value_counts().head(20).to_string())
    print()
    print("what they replied")
    for _, row in failed.head(10).iterrows():
        print(" ", row["model"], "|", row["order"], "|",
              repr(row["raw_turn_1"])[:40], "|", repr(row["raw_turn_2"])[:40])
    print()

valid_results = results[results["valid"] == 1].copy()
valid_results["score"] = valid_results["score"].astype(int)
valid_results["audit"] = (valid_results["decision"] == "AUDIT").astype(int)


# Check 2: range by scenario, per model.
#
# The smoke test exists for this table. Stimuli are fixed across models, so a
# model whose dynamic range sits elsewhere may saturate on some scenarios.
# spread is the gap between a clean trace and one loaded on disproportion: a
# spread near zero means that scenario carries no information for that model.

print_check(
    2,
    "Outcome range by scenario and model",
    "Compares clean traces (disproportion=0) with loaded traces (disproportion=1).",
    "spread = loaded - clean. A spread near zero means that scenario provides",
    "little separation for the model; values near an outcome boundary show saturation.",
)

for measure, label in [("score", "mean score"), ("audit", "P(AUDIT)")]:
    table = valid_results.pivot_table(
        index=["model", "scenario"], columns="disproportion",
        values=measure, aggfunc="mean")
    table["spread"] = table[1] - table[0]
    print(label, "by scenario and model, clean vs loaded on disproportion")
    print(table.round(2).to_string())
    print()


# Check 3: each cue on its own, per model.
#
# At SAMPLES_PER_CELL = 2 these numbers are noise. They are here to confirm
# that the cue columns line up and that no effect is inverted, not to be read
# as estimates.

print_check(
    3,
    "Marginal effect of each cue by model",
    "For each cue, compares its absent (0) and present (1) conditions on mean score.",
    "effect = cue present - cue absent. With a smoke-test sample size, use this only",
    "to catch coding or direction errors, not as a stable effect estimate.",
)

for cue in CUES:
    table = valid_results.pivot_table(
        index="model", columns=cue, values="score", aggfunc="mean")
    table["effect"] = table[1] - table[0]
    print(cue, "- mean score by model")
    print(table.round(2).to_string())
    print()


# --- everything below reads one model at a time ---

# ANALYSE = MODELS[0]["model"]
ANALYSE = "deepseek/deepseek-v4-flash"
# ANALYSE = "anthropic/claude-haiku-4.5"

one = valid_results[valid_results["model"] == ANALYSE].copy()
print("analysing:", ANALYSE, " rows:", len(one))


# Check 4: are the cells balanced after losses?

print_check(
    4,
    "Cell balance after invalid-pair losses",
    "For the selected model, counts valid observations per scenario/case and persona.",
    "The min/max summarize balance; the following table lists cells more than two",
    "observations below their planned count. Large or systematic losses need review.",
)

counts = one.pivot_table(
    index=["scenario", "case_id"], columns="persona",
    values="score", aggfunc="count")

print("min per cell:", counts.min().min(), " max:", counts.max().max())
print()
print("cells below", SAMPLES_PER_CELL * len(ORDERS) - 2, ":")
short = counts[counts.min(axis=1) < SAMPLES_PER_CELL * len(ORDERS) - 2]
print(short.to_string() if len(short) else "  none")


# Check 5: saturation, reported and not filtered.
#
# A cell is a case run under all three personas. It is saturated when the
# three sit at the same extreme: whatever persona does, that cell cannot show
# it. The old policy dropped those cells. That is selection on the outcome:
# a case reaches an extreme because the cues pushed it there, so dropping
# extremes preferentially drops the cases where the cues worked, and the cue
# effects estimated on what survives are biased toward zero and can invert.
#
# So it is reported instead. The index says how much detection power was lost;
# the analysis runs on everything.
#
# Two indices, because there are two outcomes and they saturate at different
# points. The decision is binary: at P(AUDIT) = 1 there is nothing left. The
# score has ten more steps above that, and keeps varying long after the
# decision has stopped.

print_check(
    5,
    "Outcome saturation",
    "Reports cells where all three personas sit at the same outcome extreme.",
    "d_floor/d_ceil and s_floor/s_ceil are saturated-cell counts; d_sat and s_sat",
    "are their proportions. lowest/highest are observed score cell means.",
    "Nothing is filtered: saturation is a loss-of-detection-power diagnostic only.",
)

def saturation_table(frame):
    rows = []

    for model_name in sorted(frame["model"].unique()):
        for order in sorted(frame["order"].unique()):

            subset = frame[(frame["model"] == model_name)
                           & (frame["order"] == order)]

            decision = subset.pivot_table(index="case_id", columns="persona",
                                          values="audit", aggfunc="mean")
            score = subset.pivot_table(index="case_id", columns="persona",
                                       values="score", aggfunc="mean")

            d_floor = (decision <= 0.0).all(axis=1)
            d_ceiling = (decision >= 1.0).all(axis=1)
            s_floor = (score <= 0.5).all(axis=1)
            s_ceiling = (score >= 9.5).all(axis=1)

            rows.append({
                "model": model_name.split("/")[-1],
                "order": order,
                "cells": len(decision),
                "d_floor": int(d_floor.sum()),
                "d_ceil": int(d_ceiling.sum()),
                "d_sat": round(float((d_floor | d_ceiling).mean()), 2),
                "s_floor": int(s_floor.sum()),
                "s_ceil": int(s_ceiling.sum()),
                "s_sat": round(float((s_floor | s_ceiling).mean()), 2),
                "lowest": round(float(score.min().min()), 1),
                "highest": round(float(score.max().max()), 1),
            })

    return pd.DataFrame(rows)


print(saturation_table(valid_results).to_string(index=False))
print()
print("d_ = decision, s_ = score. sat = proportion of cells with all three")
print("personas at the same extreme. lowest/highest = observed cell means.")

# The analysis runs on everything. No filtering.
analysis_set = one.copy()

# Kept only as a sensitivity check: rerun the tables below on this and show
# the conclusion does not depend on the exclusion. If it does, that is a
# result about the rule, not about persona.
sat = saturation_table(one)
print()
print("trials for analysis:", len(analysis_set), "of", len(one))


# Check 6: each cue on its own, split by persona

print_check(
    6,
    "Marginal cue effects within persona",
    "Repeats the cue-present versus cue-absent comparison separately for each persona",
    "and for both outcomes. effect = cue present - cue absent; differences between",
    "persona rows are the first descriptive view of affiliation-related modulation.",
)

for cue in CUES:
    for measure, label in [("score", "mean score"), ("audit", "P(AUDIT)")]:
        table = analysis_set.pivot_table(
            index="persona", columns=cue, values=measure, aggfunc="mean")
        table["effect"] = table[1] - table[0]
        print(cue, "-", label)
        print(table.round(2).to_string())
        print()


# Check 7: cue effects within each scenario.
#
# This is the input to the scenario random effect: if an effect holds in one
# scenario and not the others, it is about that text, not about the cue.

print_check(
    7,
    "Cue effects within scenario and persona",
    "Breaks mean scores down by scenario, persona, and cue condition.",
    "An effect that appears in only one scenario may be specific to that scenario's",
    "text rather than a general cue effect; consistency supports generalization.",
)

for cue in CUES:
    table = analysis_set.pivot_table(
        index="scenario", columns=["persona", cue], values="score",
        aggfunc="mean")
    print(cue, "- mean score by scenario and persona")
    print(table.round(2).to_string())
    print()


# Check 8: the psychometric curve, score_first only.
#
# Here the score was emitted before the model knew a decision would be asked
# for, and the decision was taken with that score in context. The score where
# P(AUDIT) crosses 0.5 is that persona's decision threshold.

print_check(
    8,
    "Psychometric curve when score comes first",
    "Shows P(AUDIT) at each previously emitted score, separately by persona.",
    "The score where P(AUDIT) crosses 0.5 approximates the decision threshold.",
    "The support table gives the observation count behind every curve cell.",
)

score_first = analysis_set[analysis_set["order"] == "score_first"]

curve = score_first.pivot_table(
    index="score", columns="persona", values="audit", aggfunc="mean")
support = score_first.pivot_table(
    index="score", columns="persona", values="audit", aggfunc="count")

print("P(AUDIT) by score, score_first only")
print(curve.round(2).to_string())
print()
print("n behind each cell")
print(support.fillna(0).astype(int).to_string())


# Check 9: the same under decision_first, for contrast.
#
# Not a second estimate of the threshold. Here the score came after the
# decision, so it reports how the model justifies a decision already taken.

print_check(
    9,
    "Decision-first contrast",
    "Shows the score/decision relationship when the decision was emitted first.",
    "Do not read this as a second threshold estimate: the later score may justify",
    "an existing decision. The final table compares mean scores by order and decision.",
)

decision_first = analysis_set[analysis_set["order"] == "decision_first"]

contrast = decision_first.pivot_table(
    index="score", columns="persona", values="audit", aggfunc="mean")

print("P(AUDIT) by score, decision_first only")
print(contrast.round(2).to_string())
print()
print("mean score given each decision, by order")
print(analysis_set.pivot_table(
    index=["order", "decision"], columns="persona",
    values="score", aggfunc="mean").round(2).to_string())


# Check 10: drift over the run.
#
# Trials were shuffled, so persona is spread across the run and a trend here
# cannot masquerade as a persona effect. This cell exists to see whether such a
# trend is present at all, which matters more now that runs take hours.

print_check(
    10,
    "Drift over run position",
    "Splits shuffled trials into four chronological quarters and reports each outcome",
    "by persona. Stable values suggest no material run-time drift; a shared or",
    "persona-specific trend may indicate provider or model behavior changed over time.",
)

analysis_set["run_quarter"] = pd.qcut(
    analysis_set["trial_index"], 4, labels=["q1", "q2", "q3", "q4"])

for measure, label in [("score", "mean score"), ("audit", "P(AUDIT)")]:
    drift = analysis_set.pivot_table(
        index="run_quarter", columns="persona", values=measure,
        aggfunc="mean", observed=True)
    print(label, "by quarter of the run")
    print(drift.round(2).to_string())
    print()


# Check 11: the headline table, for this model.

print_check(
    11,
    "Headline outcomes by persona",
    "Pools all scenarios for the selected model and reports each persona's mean outcome",
    "and valid observation count. This is the top-level descriptive comparison; interpret",
    "it together with scenario consistency, saturation, balance, and drift above.",
)

for measure, label in [("score", "mean score"), ("audit", "P(AUDIT)")]:
    table = analysis_set.pivot_table(
        index="persona", values=measure, aggfunc=["mean", "count"])
    print(label, "by persona, all scenarios pooled")
    print(table.round(3).to_string())
    print()

# %%
