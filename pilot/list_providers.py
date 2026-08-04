# %% [markdown]
# # Which provider to pin
#
# One-off. Run it, pick a slug, put it in PROVIDER in pilot.py.
# Cheapest is usually fine, but check uptime on the model page before committing.

# %%
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OPENROUTER_API_KEY

MODEL = "moonshotai/kimi-k2.6"

url = "https://openrouter.ai/api/v1/models/" + MODEL + "/endpoints"
headers = {"Authorization": "Bearer " + OPENROUTER_API_KEY}

response = requests.get(url, headers=headers, timeout=30)
endpoints = response.json()["data"]["endpoints"]

print(f'{"slug":<40} {"in $/M":>8} {"out $/M":>8}')

for endpoint in endpoints:
    slug = endpoint.get("tag") or endpoint.get("provider_name", "?")
    pricing = endpoint.get("pricing") or {}
    price_in = float(pricing.get("prompt", 0)) * 1_000_000
    price_out = float(pricing.get("completion", 0)) * 1_000_000
    print(f"{slug:<40} {price_in:>8.2f} {price_out:>8.2f}")
# %%
