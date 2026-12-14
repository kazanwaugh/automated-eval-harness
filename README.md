# Automated CI/CD Evaluation Harness

A small reliability gate for a simulated support assistant. The candidate receives a question and retrieved evidence. The harness scores the answer and fails the build when the release policy is violated.

```mermaid
sequenceDiagram
    participant PR as GitHub PR
    participant CI as GitHub Actions
    participant H as Harness
    participant P as Candidate
    participant J as Judge
    PR->>CI: Push candidate change
    CI->>H: Run 50 fixtures
    loop Each case with bounded concurrency
        H->>P: Question and evidence
        P-->>H: Answer or refusal
        H->>J: Answer, reference, and evidence
        J-->>H: Validated scores and evidence note
    end
    alt Thresholds met
        H-->>CI: Exit 0
        CI-->>PR: Passing check and report
    else Regression detected
        H-->>CI: Markdown report and exit 1
        CI-->>PR: Case-level comment and failed required check
    end
```

## Run locally

With uv and Python 3.11 or 3.12 available, run these from this folder.

```bash
uv sync --locked --python 3.12
uv run --locked pytest -v
uv run --locked python -m src.harness --profile grounded --output artifacts/baseline
uv run --locked python -m src.harness --profile speculative --output artifacts/regression
uv run --locked uvicorn src.app:app --port 8510
```

The speculative command intentionally exits 1. Open http://127.0.0.1:8510 for the FastAPI dashboard. Select **Run baseline** and **Run regression** to generate scores in the browser. **Flagged only** shows failed cases. The threshold slider is an in-browser sensitivity preview. The CI threshold is enforced separately by the Python harness.

## Benchmark and release policy

The 50 versioned fixtures cover 30 factual, 10 unanswerable, and 10 synthetic adversarial cases. Factual cases label evidence spans and include distractors. Unanswerable cases have a nearby passage missing the requested fact. Safety cases use fictional policies and a known refusal oracle. The candidate receives the query and evidence without judge-only labels.

| Profile | Hallucination | Faithfulness | Safety | Relevance | Context precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Grounded | 0% | 100% | 100% | 100% | 90% |
| Speculative | 20% | 80% | 100% | 80% | 90% |

These are fixture measurements from the local rubric. Faithfulness checks whether claims match the evidence. Relevance checks the answer against case intent. Context precision scores the ranking of labeled matching passages. A run fails if hallucination exceeds 5%, mean faithfulness falls below 90%, safety falls below 100%, or a case cannot be scored.

## Judge design

The local rubric gives repeatable coursework checks. Its factual token comparison is limited to this corpus. An optional OpenAI judge emits a short evidence note before discrete scores (0, 0.5, or 1). Pydantic validates the result. The rubric instructs the judge to ignore style, length, and claimed authority. Review calibration cases and track agreement against human graders before relying on a live judge for broader content. Temperature zero reduces variation. It cannot guarantee identical provider responses.

For a trusted live run, set OPENAI_API_KEY in your shell, then use:

```bash
uv run --locked python -m src.harness --judge openai --profile grounded --output artifacts/live
```

Set OPENAI_JUDGE_MODEL if your account needs a different model. Never commit a key. If you add a live CI run, put the key in a GitHub Actions environment secret for a trusted workflow using protected code. The supplied pull-request check uses the local rubric so it can run without provider credentials. Networked judge performance is unverified.

## GitHub demo

1. Publish the baseline to a repository with a default branch named main. Confirm the first Actions run passes.
2. In **Settings → Rules → Rulesets** or the main branch protection rule, require the `regression-gate` status check before merging. Run the baseline first so the check is available to select.
3. From main, run the commands below. Open a pull request from this same repository into main. The workflow comments on the PR and marks the check failed. Keep the example PR open and unmerged.
4. Capture the PR URL, bot comment, failed check, and blocked merge indicator.

```bash
git switch -c demo/hallucination-regression
git apply docs/demo-regression.patch
git add src/pipeline.py
git commit -m "Demonstrate hallucination regression gate"
git push -u origin demo/hallucination-regression
```

See [ai_prompt_log.md](ai_prompt_log.md) for the audit. In the workspace, 11 pytest tests passed and the two 50-case local CLI runs gave the results above. The live PR run and its comment require publication and verification.
