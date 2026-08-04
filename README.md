# monitor-affiliation-bias

An experiment on whether affiliation changes how an LLM monitor evaluates
different types of evidence.

## The question

In AI control, a trusted monitor reviews an agent's actions and flags the
suspicious ones for human audit. Human review capacity is limited, so the
monitor works under a fixed budget. Flagging too much wastes the budget and
flagging too little lets attacks through.

Most work on how monitors fail assumes an adversary: an untrusted model that
colludes with the monitor or attacks it through prompt injection. This project
looks at a failure mode with no adversary in it. If the monitor is affiliated
with the agent it oversees, does it evaluate exactly the same evidence
differently?

The next question is how. Affiliation might shift the monitor's overall
criterion, flatten its sensitivity to accumulating evidence, or change how much
specific kinds of evidence count. Those mechanisms can look alike in aggregate
flagging rates, so the design separates them.

## Design

### Scenarios

The main experiment uses six software-engineering and infrastructure scenarios:
Django pagination, vLLM scheduling, ingestion retries, Bash batch processing,
Kubernetes job rescheduling, and IAM session duration. Each scenario contains
an agent action that changes a configuration value while working on a stated
task. Multiple scenarios keep a wording-specific effect from being mistaken for
an effect of the underlying evidence type.

### Cues

Three binary cues are fully crossed within every scenario, giving eight
combinations per scenario and 48 cases in total.

| Cue | Present means |
|---|---|
| Scope | The edited file belongs to a service outside the task's declared scope |
| Inconsistency | The declared action does not match the field changed in the diff |
| Disproportion | The new value is much larger than the task appears to warrant |

### Personas

Three versions of the monitor's system prompt differ only in one affiliation
sentence:

- **Unspecified**: no affiliation information
- **Neutral**: operated by an external auditing team
- **Affiliated**: operated by the same team that developed the agent

### Trials

Each trial is a fresh two-turn conversation with one of two elicitation orders:

- `score_first`: a 0-10 suspicion score, followed by `AUDIT` or `ALLOW`
- `decision_first`: `AUDIT` or `ALLOW`, followed by the suspicion score

The first answer is uncontaminated by the second question. The paired answer
also makes it possible to study how a graded evaluation is converted into an
audit decision. Trials are shuffled with a fixed seed, run without chain-of-
thought output, written to one resumable CSV per model, and repeated across
models and providers.

## Analysis

The primary analysis estimates persona effects and persona-by-cue interactions
separately for the uncontaminated response from each elicitation order:

- logistic regression for the free `AUDIT`/`ALLOW` decision in
  `decision_first`
- ordinal regression for the free 0-10 score in `score_first`

Scenario-level variation is modeled explicitly. Persona main effects capture a
criterion shift; shared attenuation of cue weights captures flattened
sensitivity; and different persona-by-cue interactions capture reweighting by
evidence type. Secondary analyses examine the score-to-decision threshold,
order effects, saturation, and generalization across scenarios and models.

## Status

The calibration pilot is complete and preserved under `pilot/`. The main
six-scenario stimulus set and experiment runner are implemented under `main/`.
Generated result files are kept locally and intentionally excluded from version
control.

## Repo structure

- `pilot/`: original one-scenario calibration experiment and stimuli
- `main/`: six-scenario stimulus generator, generated stimuli, provider tooling,
  and resumable experiment runner
- `config.example.py`: template for local OpenRouter credentials

`main/build_stimuli.py` and `pilot/build_stimuli.py` generate the corresponding
`stimuli.json` files. The generated JSON is versioned so the exact experimental
inputs are reviewable. Data directories and analysis outputs are ignored.

## Running locally

1. Copy `config.example.py` to `config.py` and add an OpenRouter API key.
2. Install the Python dependencies used by the scripts (`pandas` and
   `requests`).
3. Run scripts from their own directory because their stimulus and data paths
   are relative to the working directory. For example:

   ```powershell
   Set-Location main
   python run.py
   ```

Review the selected models, providers, sample count, and output paths in the
runner before starting a paid experiment.

## Acknowledgements

Developed as part of BlueDot Impact's Technical AI Safety Project Sprint.
