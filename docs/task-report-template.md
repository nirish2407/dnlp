# Task report template (For Further Research / Future Work)

Every task in this project gets one report under `docs/<n>_<Task_Name>/`. The
top-level `README.md` keeps only the summary tables the course template asks
for; the reasoning, the controls, and the failures belong here.

Copy the structure below and delete this paragraph. Keep the section order so
that the five task reports can be read side by side.

---

# Task Name <Task name> (<dataset>)

One paragraph: what the task is, which metric decides it, and what the final
model is.

## Outcome

The headline numbers, baseline first, with the metric named explicitly.

| Model | <Metric> |
|---|---:|
| Baseline | 0.000 |
| Best improvement | 0.000 |

## Architecture

What the baseline computes and what the improvement changes, with the equations
or a diagram. State which parts are taken from published work and which are
this project's own construction.

## Experimental protocol

The fixed recipe (optimizer, learning rate, batch size, epochs, seeds) and the
evaluation splits. Say explicitly which data is used for model selection and
confirm that official test labels are never read.

## Experiments

One subsection per experiment, each answering:

- **Question.** What is being tested, and how is it measured?
- **Expectation.** What was predicted before running it?
- **Change.** What differs from the baseline or from the previous experiment?
- **Result.** The numbers, including the ones that did not improve.
- **Discussion.** Why did it behave this way? Does it match the expectation?

## Results

The complete result table, three-digit precision, with every control that was
run — including the unsuccessful ones.

## Diagnostics

Analyses beyond the headline metric: error breakdowns, robustness probes,
calibration, or routing statistics, and what they rule out.

## Reproduction

The exact commands, in the order they must run, plus the tracked evidence files
(`analysis/<n>_<Task_Name>/diag/*.json`, prediction paths, tests).

## Limitations

What the numbers do not show: single-seed screens, selection on development
data, external data use, metric scale issues.

## References

Papers and repositories that the method builds on.
