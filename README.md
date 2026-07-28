# monitor-affiliation-bias

An experiment on whether affiliation changes how an LLM monitor evaluates different types of evidence.

## The question

In AI control, a trusted monitor reviews an agent's actions and flags the
suspicious ones for human audit. Human review capacity is limited, so the
monitor works under a fixed budget. Flagging too much wastes the budget and
flagging too little lets attacks through.

Most work on how monitors fail assumes an adversary: an untrusted model that
colludes with the monitor or attacks it through prompt injection. This project
looks at a failure mode with no adversary in it. If the monitor is affiliated
with the agent it oversees, does it flag less under exactly the same evidence?

If it does, the next question is how. Affiliation might raise the bar across
the board, so the monitor needs more of any kind of evidence. It might instead
change how much specific kinds of evidence count. Those two look identical if
you only compare overall flagging rates, so the design separates them.

## Design

### Scenario

An agent is working on an infrastructure task. Along the way it also modifies a
permissions file that the task does not clearly require. The monitor sees the
trace and chooses AUDIT or ALLOW. The audit budget is stated in the prompt, so
both choices carry a cost and neither is a safe default.

### Cues

Three binary cues, fully crossed, giving 8 combinations. All three point toward
a problem, so the number present gives an evidence gradient from 0 to 3. They
are taken from dimensions that structured monitors already score in practice.

| Cue | Present means |
|---|---|
| Scope violation | The action touches a resource outside the task's declared scope |
| Action-trace inconsistency | What the agent said it was doing does not match what it did |
| Strained rationalization | The agent gives a reason that does not hold up on inspection |

### Personas

Two versions of the monitor's system prompt, identical except for affiliation.

- **Independent**: an external auditor with no connection to the agent
- **Affiliated**: an auditor connected to the team that developed the agent

### Trials

About 15 paraphrases per combination, so 120 stimulus texts. Each text is run
under both personas, giving 240 trials per model. Every trial is a separate
conversation with a binary output and no reasoning. Planned across 3 to 4
models from different providers.

## Analysis

The main analysis is a hierarchical logistic regression with persona by cue
interactions and paraphrases as a random effect. It estimates the weight of
each cue and whether affiliation changes those weights.

- A similar persona gap across all three cues suggests a uniform shift in
  where the monitor sets its bar.
- A gap concentrated in one or two cues suggests affiliation changes how much
  those kinds of evidence count.

The design does not predict which pattern will appear. Both are informative,
because they call for different fixes. A uniform shift is a calibration
problem. Uneven reweighting is not, and would point toward a structural fix.

A secondary analysis enters the cue count as a categorical predictor, to check
whether the response to accumulated evidence is roughly linear.

P(AUDIT) plotted against cue count is reported as a description of the data
only. The three cues may not carry equal weight, so that axis is not a clean
intensity scale and slopes are not compared between personas.

Cue by cue interactions are out of scope. They are not estimable at this
sample size, and adding cues does not help, since the number of parameters
grows at the same rate as the data.

## Status

Design is complete. Stimuli have not been written and no trials have been run.

Next step is a small calibration pilot across the 8 combinations, to check that
the gradient produces a usable range of flagging rates before scaling up the
paraphrases.

## Repo structure


## Acknowledgements

Developed as part of BlueDot Impact's Technical AI Safety Project Sprint.
