# GenPT HTTP API Reference

Start the server with `genpt serve` or `uvicorn genpt.server:app`. Interactive OpenAPI docs are automatically served at `/docs`.

## Authentication

When `--server-api-key` or `GENPT_SERVER_API_KEY` is set, include a Bearer token header on every `/v1/*` request:

```http
Authorization: Bearer <your-server-api-key>
```

`GET /health` stays unauthenticated for container liveness probes.

## Endpoints

### `GET /health`

Checks service status, stimulus availability, and active backend defaults (with API keys omitted).

```bash
curl http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "version": "0.2.0",
  "stimuli_ready": true,
  "backend": {
    "use_api": true,
    "examinee_model": "Qwen/Qwen3-VL-8B-Instruct",
    "examinee_api_base": "http://127.0.0.1:8001/v1",
    "interpreter_model": "Qwen/Qwen3-8B",
    "interpreter_api_base": "http://127.0.0.1:8002/v1",
    "enable_thinking": false
  }
}
```

### `GET /v1/stimuli`

Inspect available TAT, Rorschach, and SCT stimuli.

Query parameters:
- `type`: `all` (default), `tat`, `rorschach`, `sct`
- `sample`: `false` (default) or `true` to include a sampled assessment battery
- `num_tat` (default `8`), `num_rorschach` (default `10`), `num_sct` (default `20`), `seed` (default `42`)

```bash
curl "http://127.0.0.1:8000/v1/stimuli?type=all&sample=true&num_tat=2&num_rorschach=2&num_sct=5"
```

### `GET /v1/personas`

List built-in CharacterRAG persona keys installed on the server.

```bash
curl http://127.0.0.1:8000/v1/personas
```

### `POST /v1/assess`

Run a synchronous three-stage assessment and return the full JSON result.

Request fields:
- `source`: `"custom"` (default), `"characterrag"`, or `"annaagent"`
- `persona_name`: display name for custom personas (optional)
- `persona_prompt`: system prompt string (required when `source="custom"`)
- `character`: CharacterRAG key like `"anya_forger"` or local path (required for `"characterrag"` and `"annaagent"`)
- `character_id`: character ID (required when `source="annaagent"`)
- `tasks`: list of tasks from `["big_five", "mbti", "depression", "suicide"]` (or aliases `"all"`, `"personality"`, `"mental_health"`)
- `num_tat` (`0-28`, default `8`), `num_rorschach` (`0-10`, default `10`), `num_sct` (`0-97`, default `20`)
- `include_rorschach_inquiry`: boolean (default `true`)
- `condition`: `"baseline"` (default), `"sdb_job"`, or `"sdb_clinical"`
- `prompt_mode`: `"cot"` (default) or `"json"`
- `seed`: integer (default `42`), `temperature`: float (default `0.8`), `max_tokens`: int (default `1024`)
- `include_responses`: boolean (default `true`), set `false` to omit raw Stage 1 transcripts from the HTTP payload
- `llm`: optional per-request backend override (`api_base`, `api_key`, `examinee_model`, `interpreter_model`, `interpreter_api_base`, `interpreter_api_key`, `enable_thinking`)

Example request:

```bash
curl -X POST http://127.0.0.1:8000/v1/assess \
  -H "Content-Type: application/json" \
  -d '{
    "source": "custom",
    "persona_name": "Morgan",
    "persona_prompt": "You are Morgan, a calm archivist who enjoys quiet reading and structured routines.",
    "tasks": ["big_five", "mbti"],
    "num_tat": 4,
    "num_rorschach": 4,
    "num_sct": 10
  }'
```

### `POST /v1/jobs/assess`, `GET /v1/jobs`, `GET /v1/jobs/{job_id}`

Submit an assessment asynchronously (`202 Accepted`). Accepts the exact same JSON body as `POST /v1/assess`.

Job lifecycle statuses: `pending` -> `running` -> `completed` or `failed`.

```python
import time
import httpx

base = "http://127.0.0.1:8000"
payload = {
    "source": "characterrag",
    "character": "anya_forger",
    "tasks": ["big_five", "mbti"],
}

with httpx.Client(base_url=base, timeout=30.0) as client:
    job = client.post("/v1/jobs/assess", json=payload).json()
    job_id = job["job_id"]

    while True:
        state = client.get(f"/v1/jobs/{job_id}").json()
        if state["status"] in ("completed", "failed"):
            break
        time.sleep(5)

    if state["status"] == "failed":
        raise RuntimeError(state["error"])
    print(state["result"]["diagnosis"])
```

### `POST /v1/interpret`

Run Stage 2 (Interpreter) on pre-collected projective responses. At least one of `tat`, `rorschach`, or `sct` must be non-empty.

```bash
curl -X POST http://127.0.0.1:8000/v1/interpret \
  -H "Content-Type: application/json" \
  -d '{
    "tat": [
      {"image_id": "inter_01", "narrative": "Two friends sit by a harbor discussing a long journey ahead."}
    ],
    "rorschach": [
      {"card_number": 1, "perception": "Two butterflies flying together.", "inquiry": "The symmetrical wings stand out."}
    ],
    "sct": [
      {"stem_id": "1.1_01", "stem": "我觉得我的母亲很少……", "completion": "抱怨生活，总是温和地鼓励我。"}
    ],
    "prompt_mode": "cot"
  }'
```

Response contains `{"interpretation": {"tat_scores": [...], "rorschach_scores": {...}, "sct_scores": {...}, "aggregated_tat_scores": {...}}}`.

### `POST /v1/diagnose`

Run Stage 3 (Diagnostician) on an interpretation object returned by `/v1/interpret` (or an entire `/v1/assess` response containing an `interpretation` field).

```bash
curl -X POST http://127.0.0.1:8000/v1/diagnose \
  -H "Content-Type: application/json" \
  -d '{
    "interpretation": {
      "tat_scores": [
        {"response_id": "inter_01", "scores": {"COM": 5, "AFF": 6, "EIR": 6, "EIM": 5, "SC": 5, "AGG": 5, "SE": 5, "ICS": 5}, "explanations": {}}
      ],
      "rorschach_scores": {"encoding": {"P": 2, "FQo": 3, "M": 2, "COP": 1}, "cps": 7.0, "ars": 2.0, "irs": 8.0, "scs": 2.0, "explanations": {}},
      "sct_scores": {"domain_scores": {"FA": 1.5, "CA": 2.0, "SA": 2.0, "IR": 1.5, "ER": 2.0}, "item_scores": {"1.1_01": 1}, "explanations": {}}
    },
    "tasks": ["big_five", "mbti", "depression", "suicide"]
  }'
```

Response returns `{"diagnosis": {"big_five": {...}, "mbti": {...}, "depression": {...}, "suicide": {...}}}` with unrequested tasks set to `null`.
