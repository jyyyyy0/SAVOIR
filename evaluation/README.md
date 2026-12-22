# SOTOPIA evaluation

Run from the repository root. The bundled runtime is adapted from SOTOPIA 0.1.0-rc.5. Install its dependencies separately from the training stack.

```bash
python3.11 -m venv .venv-eval
.venv-eval/bin/python -m pip install -r evaluation/requirements.txt
PY=.venv-eval/bin/python
POLICY='custom/savoir@http://localhost:7020/v1'
```

## Check the configuration offline

[run.py](run.py) validates the 90 unique [All IDs](all.json) and 14 [Hard IDs](hard.json) and verifies that Hard is a subset. Without a mode flag it previews the underlying command. Add `--check` to import the local runtime and parse Gin without running episodes.

```bash
"$PY" evaluation/run.py all --agent1 "$POLICY" --tag check-all --check
"$PY" evaluation/run.py hard --agent1 "$POLICY" --agent2 gpt-4o-2024-08-06 --tag check-hard --check
```

## Run with models and Redis

Prepare a compatible [SOTOPIA](https://github.com/sotopia-lab/sotopia) Redis Stack database with JSON, search, environment profiles matching the ID files, agent profiles and the intended environment-agent combinations. Set `REDIS_OM_URL` to that database. An empty Redis instance lacks the benchmark profiles. The runner initializes indexes and can create missing pairings, which can change results. Preserve the same database snapshot when comparing models.

Serve your trained policy under the name in `custom/<served-name>@<base-url>`. Change `POLICY` above to match. Set `CUSTOM_API_KEY` if required by your endpoint. Set `OPENAI_API_KEY` for the default judge, OpenAI partner and fallback output repair. The inherited parser can send malformed outputs to `gpt-4o-mini` for repair. These calls send dialogue content to the configured providers and may incur charges. Use an appropriate dataset and keep logs private.

```bash
# Self-play on All. Omitting agent2 uses the first policy for both roles.
"$PY" evaluation/run.py all --agent1 "$POLICY" --judge gpt-4o-2024-08-06 \
  --batch-size 1 --tag savoir-all-self-01 --run

# Fixed partner on Hard. Swap the agents for a separate reversed-role run.
"$PY" evaluation/run.py hard --agent1 "$POLICY" --agent2 gpt-4o-2024-08-06 \
  --judge gpt-4o-2024-08-06 --batch-size 1 --tag savoir-hard-partner-01 --run

"$PY" evaluation/summarize.py --tag savoir-all-self-01 --no-per-env
"$PY" evaluation/summarize.py --tag savoir-hard-partner-01 --no-per-env
```

The [driver](examples/experiment_eval.py) takes the first available pairing per environment, alternates speakers and uses a 20-turn limit with a stale-turn threshold of two. It writes episode results to Redis. Use a fresh tag for each run. Reusing a tag can mix results. Check successful counts before comparing scores. Dedicated model I/O JSONL logging is opt-in via `SAVOIR_LOG_MODEL_IO=1`. Console output and ordinary runtime logs can still contain dialogue text.

[score_paths.py](score_paths.py) is the separate judge bridge for offline attribution files. It consumes simulated conversations and requires a judge endpoint. It does not run the All or Hard benchmark.
