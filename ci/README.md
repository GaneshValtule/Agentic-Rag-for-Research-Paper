# CI regression baseline

The eval-subset job compares the first 20 test-set questions against a committed baseline and
fails the build when `correctness` drops more than 0.05 below it. There is one baseline per LLM
path, because the two paths use different models:

| File | Used when | Model |
|---|---|---|
| `ci/baseline.remote.json` | the `OLLAMA_URL` secret is set (normal case) | `CI_MODEL` variable, default `gemma4:latest` on your Ollama server |
| `ci/baseline.local.json` | no secret (forks, not configured) | `qwen2.5:3b` on a CPU Ollama inside the runner, first 5 questions only (~6 min each on a runner) |

Neither file is committed yet on purpose: a baseline has to be measured, with exactly the CI
configuration (the pinned `SNAPSHOT_SOURCE` corpus, the same model for both tiers, web fallback
off, the same `EVAL_SYSTEM`). Until it exists the job still runs and uploads the results, but only
warns instead of gating.

## Create it

Recommended: let CI measure it.

1. Publish an index release and pin it: `gh variable set SNAPSHOT_SOURCE --body gh-release:index-YYYYMMDD`.
2. Commit `data/testset/questions.jsonl`.
3. Run CI on main (push, or Actions -> CI -> Run workflow) and download the `eval-subset` artifact.
4. Commit its `summary_<system>_sub20_<timestamp>.json` as `ci/baseline.remote.json`.

Or locally, against the same corpus, with the dev stack up and `OLLAMA_URL` in your `.env`:

```bash
make snapshot-restore SNAPSHOT=gh-release:index-YYYYMMDD FORCE=1   # same corpus as CI
make ci-baseline SYSTEM=agent                                      # writes ci/baseline.remote.json
```

The summary files contain only scores, counts, latencies and costs; no URLs or answers.

## Update it

Re-measure and commit a new baseline when the comparison stops being like-for-like: a new pinned
snapshot, a different `EVAL_SYSTEM` or model, or an intended quality change you accept. Say why in
the commit message.

## Files

- `docker-compose.ci.yml`: CI-only override that keeps the fallback Ollama's weights in a host directory so `actions/cache` can carry them between runs.
