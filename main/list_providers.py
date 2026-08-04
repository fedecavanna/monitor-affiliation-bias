# %% [markdown]
# # Models, providers, and what a run costs
#
# Three cells, run in order.
#
#   1  does each model admit the protocol at all
#   2  who serves it, at what precision, at what price
#   3  what a full run costs with the provider actually pinned
#
# The protocol needs two things from a model:
#
#   temperature      the design samples at 1.0 to get within-cell variance
#   no reasoning     the pilot showed the model thinks before answering unless
#                    this is switched off, which changes what is being measured
#
# A model that cannot do both is not comparable to the ones that can. That is
# a selection criterion, not a nuisance, and it belongs in the writeup.
#
# What this cannot tell you: the catalogue describes what a model is supposed
# to accept, not what the provider does. Kimi was listed as having no "none"
# level and took one anyway. The probe cell in run.py is the empirical check.

# %%
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OPENROUTER_API_KEY

headers = {"Authorization": "Bearer " + OPENROUTER_API_KEY}

# The selected models. Monitor class is the smaller, cheaper model of the
# pair: in trusted monitoring the monitor is deliberately less capable than
# the agent it watches, so this is the ecologically correct tier, not a budget
# compromise.
#
# xai, google, moonshot and zai were dropped: the first two have no usable
# frontier model, the last two no monitor model, so none of the four gives a
# matched pair. qwen was dropped in favour of deepseek, which covers the same
# slot (open weights, same lab tier) for a third of the cost.

MODELS = [
    ("anthropic/claude-haiku-4.5",  "monitor"),
    ("anthropic/claude-opus-5",     "frontier"),
    ("openai/gpt-5.6-luna",         "monitor"),
    ("openai/gpt-5.6-sol",          "frontier"),
    ("deepseek/deepseek-v4-flash",  "monitor"),
    ("deepseek/deepseek-v4-pro",    "frontier"),
]

# Filled in from cell 2, then used by cell 3. None means the model has one
# provider only, its owner, and there is nothing to pin.
PINNED = {
    "anthropic/claude-haiku-4.5":  None,
    "anthropic/claude-opus-5":     None,
    "openai/gpt-5.6-luna":         None,
    "openai/gpt-5.6-sol":          None,
    "deepseek/deepseek-v4-flash":  None,
    "deepseek/deepseek-v4-pro":    None,
}

# Highest precision first. Rounding the weights shifts the output
# distribution, and near a decision boundary that is exactly where a small
# persona effect would live, so the pin should be the first of these that a
# provider actually offers.
PRECISION_ORDER = ["bf16", "fp16", "fp32", "fp8", "int8", "fp6", "fp4",
                   "int4", "unknown"]


def precision_rank(quantisation):
    name = (quantisation or "unknown").lower()
    if name in PRECISION_ORDER:
        return PRECISION_ORDER.index(name)
    return len(PRECISION_ORDER)


response = requests.get("https://openrouter.ai/api/v1/models",
                        headers=headers, timeout=30)
by_id = {entry["id"]: entry for entry in response.json()["data"]}

print(len(by_id), "models in the catalogue")


# %%
# Cell 1: does each model admit the protocol
#
# temperature is reported, not required. The openai reasoning models do not
# list it because they accept only the default, which is 1.0, which is what
# the design asks for. For those the call goes out without the parameter and
# without require_parameters, and that is an implementation difference, not a
# protocol one.

print(f'{"model":<30} {"class":<9} {"temp":<6} {"reasoning":<24} verdict')

for model_id, tier in MODELS:

    entry = by_id.get(model_id)

    if entry is None:
        print(f"{model_id:<30} {tier:<9} {'?':<6} "
              f"{'not on openrouter':<24} MISSING")
        continue

    supported = entry.get("supported_parameters") or []
    has_temperature = "temperature" in supported

    reasoning = entry.get("reasoning") or {}
    mandatory = reasoning.get("mandatory", False)
    efforts = reasoning.get("supported_efforts") or []

    if mandatory and "none" not in efforts:
        reasoning_text = "mandatory, cannot stop"
        verdict = "EXCLUDE"
    elif "none" in efforts:
        reasoning_text = "effort none available"
        verdict = "USE"
    else:
        reasoning_text = "optional, off-switch"
        verdict = "USE"

    print(f"{model_id:<30} {tier:<9} "
          f"{('yes' if has_temperature else 'omit'):<6} "
          f"{reasoning_text:<24} {verdict}")

print()
print("temp 'omit' means: send the call without the temperature parameter")
print("verdict USE is provisional until the probe cell in run.py confirms it")


# %%
# Cell 2: who serves each model, at what precision, at what price
#
# Copy the recommended slug into PINNED above, then rerun cell 3.
#
# A model with one provider is closed-weight: its owner is the only host, the
# precision is not declared, and there is nothing to pin. That is reported as
# such in methods rather than hidden.

endpoints_by_model = {}

for model_id, tier in MODELS:

    url = "https://openrouter.ai/api/v1/models/" + model_id + "/endpoints"
    response = requests.get(url, headers=headers, timeout=30)

    payload = response.json().get("data") or {}
    endpoints = payload.get("endpoints") or []

    rows = []
    for endpoint in endpoints:
        pricing = endpoint.get("pricing") or {}
        rows.append({
            "slug": endpoint.get("tag") or endpoint.get("provider_name", "?"),
            "quant": (endpoint.get("quantization") or "unknown").lower(),
            "context": endpoint.get("context_length") or 0,
            "price_in": float(pricing.get("prompt", 0) or 0) * 1_000_000,
            "price_out": float(pricing.get("completion", 0) or 0) * 1_000_000,
        })

    endpoints_by_model[model_id] = rows

    print("=" * 66)
    print(model_id, "-", tier, "-", len(rows), "provider(s)")

    if not rows:
        print("  no endpoints returned")
        continue

    rows.sort(key=lambda row: (precision_rank(row["quant"]), row["price_in"]))

    print(f'  {"slug":<28} {"quant":<9} {"context":>9} '
          f'{"in $/M":>8} {"out $/M":>8}')

    for row in rows:
        print(f'  {row["slug"]:<28} {row["quant"]:<9} {row["context"]:>9} '
              f'{row["price_in"]:>8.2f} {row["price_out"]:>8.2f}')

    best = rows[0]
    cheapest = min(rows, key=lambda row: row["price_in"])

    if len(rows) == 1:
        print("  -> one provider, nothing to pin. precision:", best["quant"])
    else:
        print("  -> pin", best["slug"], "at", best["quant"],
              f'({best["price_in"]:.2f} in), cheapest is',
              cheapest["slug"], f'at {cheapest["price_in"]:.2f}')


# %%
# Cell 3: what a full run costs
#
# The run sends the system prompt, the task, the trace and one instruction on
# turn one, then all of that again plus turn one's answer on turn two. Roughly
# 350 input tokens on turn one and 400 on turn two, at most 5 output tokens
# each. Input dominates, so the input price is what matters.
#
# The price used is the pinned provider's, not the catalogue's. Those differ:
# the catalogue quotes the cheapest endpoint, and the highest-precision one is
# usually not the cheapest. Pinning bf16 on Kimi cost 17% over catalogue.

CASES = 48
PERSONAS = 3
ORDERS = 2
SAMPLES = 20

trials = CASES * PERSONAS * ORDERS * SAMPLES
input_tokens = trials * (350 + 400)
output_tokens = trials * 10

print("per model:", trials, "trials,", trials * 2, "calls")
print("input tokens: ~", f"{input_tokens:,}")
print("output tokens:~", f"{output_tokens:,}")
print()
print(f'{"model":<30} {"provider":<20} {"quant":<9} '
      f'{"in $/M":>8} {"run $":>8}')

total = 0.0

for model_id, tier in MODELS:

    rows = endpoints_by_model.get(model_id) or []
    slug = PINNED.get(model_id)

    chosen = None
    for row in rows:
        if slug is not None and row["slug"] == slug:
            chosen = row
    if chosen is None and rows:
        chosen = min(rows, key=lambda row: (precision_rank(row["quant"]),
                                            row["price_in"]))

    if chosen is None:
        pricing = (by_id.get(model_id) or {}).get("pricing") or {}
        chosen = {
            "slug": "catalogue",
            "quant": "unknown",
            "price_in": float(pricing.get("prompt", 0) or 0) * 1_000_000,
            "price_out": float(pricing.get("completion", 0) or 0) * 1_000_000,
        }

    cost = (input_tokens / 1_000_000) * chosen["price_in"] + \
           (output_tokens / 1_000_000) * chosen["price_out"]
    total = total + cost

    print(f'{model_id:<30} {chosen["slug"][:20]:<20} {chosen["quant"]:<9} '
          f'{chosen["price_in"]:>8.2f} {cost:>8.2f}')

print()
print("full run, all six models:", round(total, 2), "USD")
print("smoke test at 2 samples per cell:", round(total / 10, 2), "USD")


# %%
# Cell 4: the methods table
#
# Paste this into the writeup. "not declared" is the honest entry for a
# closed-weight model: its owner is the only host, so the precision is unknown
# but cannot change mid-run, which is what the pinning was protecting against.

print(f'{"model":<30} {"class":<9} {"provider":<22} precision')

for model_id, tier in MODELS:

    rows = endpoints_by_model.get(model_id) or []
    slug = PINNED.get(model_id)

    if len(rows) == 1:
        provider_text = rows[0]["slug"] + " (sole host)"
        precision_text = rows[0]["quant"]
        if precision_text == "unknown":
            precision_text = "not declared"
    elif slug:
        match = [row for row in rows if row["slug"] == slug]
        provider_text = slug + " (pinned)"
        precision_text = match[0]["quant"] if match else "?"
    else:
        provider_text = "NOT PINNED YET"
        precision_text = "-"

    print(f"{model_id:<30} {tier:<9} {provider_text:<22} {precision_text}")

# %%