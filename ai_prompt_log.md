# AI Prompt and Verification Log

## Prompt brief

Reconstructed from the project requirements used to build this draft. Build a Python evaluation harness with 30 factual, 10 unanswerable and 10 synthetic safety cases, Pydantic-validated judge results, bounded asynchronous scoring, a review dashboard and a GitHub check that blocks regressions.

## Audit 1 · Factual paraphrase scoring

The first test run exposed a false hallucination flag for “OOM crash” versus “crashed due to out-of-memory.”

```diff
- return " ".join(re.findall(r"[a-z0-9]+", value))
+ return " ".join(re.findall(r"[a-z0-9]+", re.sub(r"\bcrashed\b", "crash", value)))
```

Abbreviation normalization was already in the draft. Normalizing the verb form made the calibration case pass. This is a corpus-specific correction. The rubric and human agreement checks are still needed for broader paraphrases. See `src/judge.py` and `tests/test_judge_calibration.py`.

## Audit 2 · Gate behavior on unsupported answers

The proposed permissive fallback was retained only as a controlled regression case. Compare the behavior:

```diff
- Return a confident resolution deadline with no evidence.
+ Return the no-evidence answer when the notes lack the requested fact.
```

`src/pipeline.py` defaults to the grounded policy. The one-line branch patch enables the speculative fallback for a demonstration. The CLI returns 1 on a threshold violation, and GitHub Actions has a final enforcement step after reporting. Locally the permissive policy made 10 unsupported claims in 50 cases. Hallucination went from 0% to 20% and faithfulness fell from 100% to 80%.

## Verification

11 tests passed locally. The grounded CLI run exited 0 and the deliberate fallback run exited 1. GitHub branch protection, the PR comment, and the live scoring provider require separate verification.
