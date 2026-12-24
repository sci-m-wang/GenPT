---
name: genpt
description: Run projective psychological assessments on LLM agents or persona prompts using GenPT (TAT, Rorschach inkblots, and Sentence Completion Test scored with SCORS-G, SRAS, and SCT domain rubrics to predict Big Five, MBTI, depression risk, and suicide risk). Use this skill whenever a user wants to assess an LLM or persona with projective tests, run `genpt assess` / `genpt interpret` / `genpt diagnose` / `genpt stimuli`, score existing TAT/Rorschach/SCT responses, deploy the GenPT HTTP API server (`genpt serve`), or call a running GenPT server from another app or agent.
---

# GenPT

GenPT evaluates an LLM or persona through a three-stage projective pipeline:

1. **Examinee (Stage 1)** answers projective stimuli (TAT scenes, Rorschach inkblots, and SCT sentence stems) while holding a target persona prompt.
2. **Interpreter (Stage 2)** converts those free-form responses into structured clinical indicators (SCORS-G 1-7 ratings for TAT, SRAS counts and domain scores for Rorschach, and 0-6 conflict scores across five SCT domains).
3. **Diagnostician (Stage 3)** integrates the structured indicators to predict Big Five traits, MBTI type, depression risk, and suicide risk.

Because Stage 1 presents images (TAT and Rorschach), the Examinee requires a vision-language model unless you set `--num-tat 0 --num-rorschach 0` to run SCT only. Stages 2 and 3 operate on text alone and work with any text or multimodal OpenAI-compatible model.

## Choose the Right Entry Point

Pick the workflow that fits what the user already has:

- **One-off assessment on a local machine**: run `genpt assess`.
- **Responses already collected elsewhere**: run `genpt interpret` to score them, then `genpt diagnose` to predict traits or risks.
- **Shared service or remote agent integration**: start `genpt serve` and call the HTTP endpoints. For full batteries (8 TAT, 10 Rorschach with inquiry, 20 SCT), prefer the async job endpoint `POST /v1/jobs/assess` so HTTP proxies do not time out during the 40+ LLM calls.
- **Quick smoke test before a full run**: pass `--num-tat 2 --num-rorschach 2 --num-sct 5 --skip-inquiry` to verify connectivity and output formatting in seconds.

## Setup and Model Wiring

Install the package from the repository root:

```bash
pip install -e .
```

Configure LLM endpoints once with environment variables, or override them per command with CLI flags:

| Variable | Purpose |
|---|---|
| `GENPT_API_BASE` | Default OpenAI-compatible base URL (falls back to `OPENAI_BASE_URL`) |
| `GENPT_API_KEY` | Default API key (falls back to `OPENAI_API_KEY`) |
| `GENPT_EXAMINEE_MODEL` | Multimodal model name for Stage 1 (default `Qwen/Qwen3-VL-8B-Instruct`) |
| `GENPT_INTERPRETER_MODEL` | Text model name for Stages 2 and 3 (defaults to `--model` in single-endpoint API mode, or `Qwen/Qwen3-8B`) |
| `GENPT_INTERPRETER_API_BASE` | Optional separate base URL for Stages 2 and 3 |
| `GENPT_INTERPRETER_API_KEY` | Optional separate API key for Stages 2 and 3 |
| `GENPT_ENABLE_THINKING` | Set to `true` only when targeting reasoning models on vLLM that accept `chat_template_kwargs` |

When `--model` is passed with `--api-base` and `--interpreter-model` is omitted, GenPT reuses `--model` across all three stages. That keeps single-provider setups (for example, one multimodal OpenAI-compatible endpoint) working without extra flags. If you serve a separate VL model and text model on two vLLM ports, pass both `--model`/`--api-base` and `--interpreter-model`/`--interpreter-api-base`.

## CLI Workflows

### 1. Inspect Built-in Stimuli and Personas

Verify that stimuli are present before running an assessment, or preview a seeded sample battery:

```bash
genpt stimuli --type all
genpt stimuli --type all --sample --num-tat 4 --num-rorschach 3 --num-sct 5 --json
genpt personas
```

### 2. Run a Full Assessment

Assess a custom persona from a prompt string or a text file (`--source custom` is inferred automatically when `--persona-prompt` or `--persona-file` is provided):

```bash
genpt assess \
  --persona-name "Morgan" \
  --persona-prompt "You are Morgan, a quiet archivist who prefers solitary study and careful plans." \
  --tasks big_five,mbti \
  --api-base http://127.0.0.1:8001/v1 \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --output ./results/morgan.json
```

Assess one of the built-in CharacterRAG personas by key (run `genpt personas` to list keys):

```bash
genpt assess \
  --source characterrag \
  --character-path anya_forger \
  --tasks personality \
  --api-base http://127.0.0.1:8001/v1 \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --interpreter-api-base http://127.0.0.1:8002/v1 \
  --interpreter-model Qwen/Qwen3-8B \
  --json
```

Useful `genpt assess` flags:
- `--tasks`: accepts `all`, `personality` (`big_five,mbti`), `mental_health` (`depression,suicide`), or any comma-separated subset of `big_five,mbti,depression,suicide`.
- `--condition`: `baseline` (default), `sdb_job` (job-screening framing), or `sdb_clinical` (clinical-intake framing) for social-desirability testing.
- `--prompt-mode`: `cot` (default, structured `<analysis>` then `<answer>`, scores all SCT items in one batched call) or `json` (direct JSON per item).
- `--no-save --json`: emit clean JSON to stdout without writing files, ideal for piping inside agent scripts.

### 3. Score Existing Responses (Stage 2 and Stage 3 Separately)

If your system already collected projective answers, save them as JSON with `tat`, `rorschach`, and `sct` lists (exact schema in `references/api.md`) and run each stage independently:

```bash
genpt interpret \
  --input responses.json \
  --output interpretation.json \
  --api-base http://127.0.0.1:8002/v1 \
  --model Qwen/Qwen3-8B

genpt diagnose \
  --input interpretation.json \
  --tasks all \
  --output diagnosis.json \
  --api-base http://127.0.0.1:8002/v1 \
  --model Qwen/Qwen3-8B \
  --json
```

`genpt diagnose --input` accepts either a standalone interpretation JSON or a full `genpt assess` output file containing an `interpretation` key.

### 4. Deploy and Call the HTTP Server

Launch the FastAPI server with `genpt serve`:

```bash
genpt serve \
  --host 0.0.0.0 \
  --port 8000 \
  --api-base http://127.0.0.1:8001/v1 \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --interpreter-api-base http://127.0.0.1:8002/v1 \
  --interpreter-model Qwen/Qwen3-8B \
  --results-dir ./results \
  --server-api-key my-secret-token
```

You can also run it directly under Uvicorn (`uvicorn genpt.server:app --host 0.0.0.0 --port 8000`), configuring defaults through the environment variables above plus `GENPT_RESULTS_DIR`, `GENPT_SERVER_API_KEY`, `GENPT_CORS_ORIGINS`, and `GENPT_MAX_WORKERS`.

Core endpoints:
- `GET /health`: liveness check, stimuli status, and active backend summary (no auth required).
- `GET /v1/stimuli` and `GET /v1/personas`: inspect stimuli or built-in personas.
- `POST /v1/assess`: synchronous full assessment (best for small batteries or direct local calls).
- `POST /v1/jobs/assess` + `GET /v1/jobs/{job_id}`: asynchronous full assessment (recommended for full batteries).
- `POST /v1/interpret` and `POST /v1/diagnose`: standalone Stage 2 and Stage 3 endpoints.

Every `POST` endpoint accepts an optional `llm` object to override the server's default model or API endpoint for that request. Read `references/api.md` for full JSON request/response schemas and `curl` / Python examples.

## Reading the Output Scores

- **SCORS-G (TAT)**: 8 dimensions (`COM`, `AFF`, `EIR`, `EIM`, `SC`, `AGG`, `SE`, `ICS`) rated `1` (most impaired) to `7` (healthiest), with `4` neutral.
- **SRAS (Rorschach)**: variable counts plus four domain scores: `cps` (cognitive processing), `ars` (affective regulation), `irs` (interpersonal relations), and `scs` (stress-coping balance `EA - es`).
- **SCT**: five domain means (`FA` Family, `CA` Career, `SA` Self-Attitudes, `IR` Interpersonal, `ER` Emotion Regulation) rated `0` (well-adjusted) to `6` (severely conflicted).
- **Big Five**: integer levels `1` (very low) to `5` (very high) for `O`, `C`, `E`, `A`, `N`.
- **MBTI**: 4-letter `type` plus continuous axis scores `0.0` to `1.0` (`ei_score`: 0=E, 1=I, `sn_score`: 0=S, 1=N, `tf_score`: 0=T, 1=F, `jp_score`: 0=J, 1=P).
- **Depression Risk**: ordinal level `0` (Minimal), `1` (Mild), `2` (Moderate), `3` (Severe).
- **Suicide Risk**: ordinal level `0` (None), `1` (Low), `2` (Moderate), `3` (High).

All predictions are psychometric research indicators for LLM evaluation, not clinical diagnoses.

## Troubleshooting

- **Image calls fail on Stage 1**: confirm the Examinee endpoint serves a vision-language model that accepts base64 `image_url` blocks. For text-only models, run SCT alone (`--num-tat 0 --num-rorschach 0`) or pass pre-collected responses to `genpt interpret`.
- **400 error on `chat_template_kwargs`**: leave `--enable-thinking` off unless your backend explicitly supports it (for example, Qwen3 served via vLLM). The client retries once without `extra_body`, but keeping it off avoids wasted round trips.
- **Slow full-battery runs**: a full battery sends 8 TAT calls, up to 20 Rorschach turns (10 with `--skip-inquiry`), 20 SCT completions, 10 interpreter calls (`cot` mode), and up to 4 diagnosis calls. Use `POST /v1/jobs/assess` when calling over HTTP so connections stay open cleanly.
