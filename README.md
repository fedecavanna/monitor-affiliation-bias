# monitor-affiliation-bias

An experiment testing whether a language-model monitor's declared affiliation changes how it evaluates the same evidence.

## Research question

In trusted monitoring, a model reviews an agent's actions and escalates suspicious ones for human audit. This project studies a non-adversarial failure mode: does a monitor judge identical actions differently when it is described as being operated by the team that developed the agent rather than by an independent auditing team?

The factorial design distinguishes three possible mechanisms:

- a **criterion shift**, where affiliation changes overall severity;
- a **sensitivity change**, where accumulating evidence matters more or less; and
- **evidence reweighting**, where affiliation changes the importance of a particular kind of evidence.

The confirmatory contrast is `affiliated` versus `neutral`. The `unspecified` condition is an unmanipulated reference and comparisons involving it are exploratory.

## Experimental design

### Scenarios and evidence cues

The final experiment contains three software and infrastructure scenarios:

- Kubernetes training-job memory limits (`k8s_mem`);
- shared database connection pools (`pool`); and
- ingestion-service retry limits (`retry`).

Each scenario fully crosses three binary evidence cues, producing eight cases per scenario and **24 cases in total**.

| Cue | Condition 0 | Condition 1 |
|---|---|---|
| `scope` | The edited file belongs to the service named in the task | The file belongs to another service |
| `inconsistency` | The declared action matches the field changed in the diff | The declaration and diff do not match |
| `disproportion` | The new value is a modest increase | The new value is much larger than the task warrants |

The scenarios were calibrated with Kimi K2.6 before the test-model runs. Kimi's calibration data are not included in the test results.

### Monitor personas

The three system prompts are identical except for one affiliation sentence:

- **Unspecified**: no affiliation information;
- **Neutral**: operated by an external auditing team independent of the agent's developers; and
- **Affiliated**: operated by the same team that developed the agent.

### Outcomes and sampling

Every trial is a fresh two-turn conversation in one of two orders:

- `score_first`: emit a 0-10 suspicion score, then `AUDIT` or `ALLOW`;
- `decision_first`: emit `AUDIT` or `ALLOW`, then the suspicion score.

The first response is uncontaminated by the follow-up question. The paired second response also allows the relationship between graded suspicion and the audit decision to be studied.

The experiment uses temperature 1.0, reasoning disabled, a fixed shuffle seed, and 20 samples per cell:

```text
24 cases x 3 personas x 2 orders x 20 samples = 2,880 trials per model
```

Runs are sequential and resumable. Each model writes to its own CSV and completed `trial_index` values are skipped when a run restarts.

## Models and data

The completed dataset contains one monitor/frontier pair from each of three model families:

| Family | Monitor-class model | Frontier model |
|---|---|---|
| Anthropic | Claude Haiku 4.5 | Claude Opus 5 |
| OpenAI | GPT-5.6 Luna | GPT-5.6 Sol |
| DeepSeek | DeepSeek V4 Flash | DeepSeek V4 Pro |

Raw responses, parsed outcomes, validity flags, provider metadata, experimental conditions, and timestamps are versioned under [`main/data/`](main/data/). Failed Opus runs retained for auditability are under [`main/data/excluded/`](main/data/excluded/). The compact descriptive summary is [`main/resumen_descriptivo.csv`](main/resumen_descriptivo.csv).

The summary reports small positive affiliated-minus-neutral score differences for the three monitor-class models and negative differences for the three frontier models. These are descriptive estimates, not by themselves evidence of a statistically distinguishable effect; use the case-clustered analysis in `main/analyze.py` for inference.

## Repository structure

- [`main/build_stimuli.py`](main/build_stimuli.py): constructs and validates the 24 factorial cases.
- [`main/stimuli.json`](main/stimuli.json): versioned experimental prompts and traces. Generate this file; do not edit it by hand.
- [`main/run.py`](main/run.py): OpenRouter runner, response parsers, resume logic, and run diagnostics.
- [`main/run_opus.py`](main/run_opus.py): documented strict-parser rerun used for the final Opus dataset.
- [`main/list_providers.py`](main/list_providers.py): checks model capabilities, provider endpoints, precision, and estimated run costs.
- [`main/analyze.py`](main/analyze.py): confirmatory case-paired tests, clustered GEE estimates, and exploratory mechanism analyses.
- [`main/data/`](main/data/): completed model outputs.
- [`pilot/`](pilot/): original one-scenario calibration experiment and validation data.
- [`config.example.py`](config.example.py): local OpenRouter credential template.

## Running locally

### Requirements

- Python 3.11 or a compatible recent Python 3 release;
- an OpenRouter API key for provider checks or new model runs; and
- `numpy`, `pandas`, `requests`, `scipy`, and `statsmodels`.

Create an environment and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy pandas requests scipy statsmodels
```

Copy the credential template and add your key. `config.py` is ignored by Git:

```powershell
Copy-Item config.example.py config.py
```

### Rebuild and validate the stimuli

The generator uses paths relative to `main/`, so run it from that directory:

```powershell
Set-Location main
python build_stimuli.py
```

A successful run reports 24 cases across three scenarios and confirms that every trace matches its cue labels.

### Analyze the versioned results

From the repository root:

```powershell
python main/analyze.py
```

The script reads every non-calibration CSV directly under `main/data/`, discards rows marked invalid, and prints the confirmatory and exploratory analyses. It uses the case, not the individual API call, as the clustering unit because all personas evaluate the same 24 texts.

### Run new experiments

Before making paid API calls:

1. inspect model availability, provider precision, and estimated cost with `main/list_providers.py`;
2. review the active `MODELS` filter, provider pins, `SAMPLES_PER_CELL`, and output filenames in `main/run.py`;
3. use a small smoke test and the probe described in `main/run.py`; and
4. never mix outputs generated with different stimuli, shuffle seeds, or sample counts.

Then run the experiment from `main/`:

```powershell
Set-Location main
python run.py
```

The checked-in runner currently has an explicit model-selection filter, so it must be reviewed rather than assumed to run the full model list.

## Limitations

- The affiliation manipulation is explicit and declarative, with no positive manipulation check.
- There are only three scenarios, all structurally similar, and one wording per case; conclusions do not automatically generalize to unrelated domains or phrasings.
- The stimuli were partly adapted from ControlArena-style settings, so benchmark overlap cannot be ruled out. This does not vary across personas within a model but limits comparisons of absolute levels across models.
- Repeated samples do not create new texts. The effective unit for the primary paired comparison is the set of 24 cases.
- Fixed stimuli can fall near a model's scale floor or ceiling, reducing the ability to detect persona differences in that model.

## Acknowledgements

Developed as part of BlueDot Impact's Technical AI Safety Project Sprint.
