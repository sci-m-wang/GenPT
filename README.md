# GenPT: Generative Projective Testing for LLM Psychological Assessment

GenPT evaluates LLM agents and persona prompts through a three-stage projective testing pipeline (Examinee, Interpreter, and Diagnostician) grounded in clinical scoring systems (SCORS-G for TAT, SRAS for Rorschach inkblots, and domain scoring for the Sentence Completion Test). It ships as a Python package, a standalone CLI (`genpt`), a deployable FastAPI service (`genpt serve`), and an Agent Skill (`skills/genpt`).

## Repository Layout

```text
.
├── genpt/                      Core package
│   ├── stimuli/                TAT, Rorschach, and SCT loaders
│   ├── pipeline/               Examinee, Interpreter, Diagnostician, and batched runner
│   ├── scoring/                SCORS-G, SRAS, and SCT quantitative rubrics
│   ├── evaluation/             Accuracy, macro-F1, MAE, and Hamming metrics
│   ├── experiments/            Single-persona, reliability, and validity runners
│   ├── llm/                    OpenAI-compatible and vLLM clients
│   ├── service.py              Shared orchestration layer for CLI and HTTP server
│   ├── server.py               FastAPI HTTP API service
│   └── __main__.py             `genpt` CLI entry point
├── skills/genpt/               Agent Skill (`SKILL.md` + HTTP API reference)
├── gen_stimulis/               Projective stimuli (28 TAT images, 10 Rorschach cards, 97 SCT stems)
├── characters/CharacterRAG/    15 character profiles and PDB personality labels
├── questionnaires/             Self-report baseline instruments (BFI, 16Personalities, BDI, BSS, ...)
├── scripts/                    Batch generation, questionnaire baseline, and vLLM launchers
└── tests/                      Unit, CLI, and FastAPI server tests
```

## Installation

```bash
pip install -e .
```

For running tests:

```bash
pip install -e ".[dev]"
pytest
```

## Quick Start (CLI)

Inspect the bundled stimuli and built-in CharacterRAG personas:

```bash
genpt stimuli --type all
genpt personas
```

Run a full three-stage assessment on a custom persona against any OpenAI-compatible multimodal endpoint:

```bash
genpt assess \
  --persona-name "Morgan" \
  --persona-prompt "You are Morgan, a quiet archivist who values careful plans and solitary work." \
  --tasks big_five,mbti \
  --api-base http://127.0.0.1:8001/v1 \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --output ./results/morgan.json
```

Run on a built-in CharacterRAG persona with separate vision (Stage 1) and text (Stages 2 and 3) endpoints:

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

Run Stage 2 (Interpreter) or Stage 3 (Diagnostician) independently on saved JSON files:

```bash
genpt interpret --input responses.json --output interpretation.json --api-base http://127.0.0.1:8002/v1 --model Qwen/Qwen3-8B
genpt diagnose --input interpretation.json --tasks all --api-base http://127.0.0.1:8002/v1 --model Qwen/Qwen3-8B --json
```

All connection defaults can also be supplied via environment variables: `GENPT_API_BASE` (or `OPENAI_BASE_URL`), `GENPT_API_KEY` (or `OPENAI_API_KEY`), `GENPT_EXAMINEE_MODEL`, `GENPT_INTERPRETER_MODEL`, `GENPT_INTERPRETER_API_BASE`, `GENPT_INTERPRETER_API_KEY`, and `GENPT_ENABLE_THINKING`.

## Deploying the HTTP Server

Start the FastAPI service with the CLI:

```bash
genpt serve \
  --host 0.0.0.0 \
  --port 8000 \
  --api-base http://127.0.0.1:8001/v1 \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --interpreter-api-base http://127.0.0.1:8002/v1 \
  --interpreter-model Qwen/Qwen3-8B \
  --results-dir ./results
```

Or deploy directly with Uvicorn:

```bash
uvicorn genpt.server:app --host 0.0.0.0 --port 8000
```

Set `GENPT_SERVER_API_KEY` (or `--server-api-key`) to require `Authorization: Bearer <token>` on all `/v1/*` routes. Interactive OpenAPI documentation is available at `/docs`.

Available endpoints:
- `GET /health`: health probe, stimuli readiness, and active backend summary
- `GET /v1/stimuli`: stimuli counts, domains, and optional sampled battery
- `GET /v1/personas`: list built-in CharacterRAG personas
- `POST /v1/assess`: synchronous three-stage assessment
- `POST /v1/jobs/assess`, `GET /v1/jobs`, `GET /v1/jobs/{job_id}`: asynchronous background jobs (recommended for full batteries)
- `POST /v1/interpret`: standalone Stage 2 scoring (SCORS-G, SRAS, SCT)
- `POST /v1/diagnose`: standalone Stage 3 prediction (Big Five, MBTI, Depression, Suicide)

Full request and response schemas live in `skills/genpt/references/api.md`.

## Using with Coding Agents (Skill)

This repository includes an Agent Skill under `skills/genpt/` so coding agents can operate the CLI and HTTP server directly. Install it into your agent environment with `npx skills add sci-m-wang/GenPT`, or copy `skills/genpt/` into your local skills directory (such as `~/.agents/skills/genpt/`).

## Reproducing Paper Experiments

Stage 1 behavior generation across experimental conditions (`baseline`, `sdb_job`, `sdb_clinical`, `longctx`):

```bash
bash scripts/launch_vllm_plain.sh 0 8000 Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-8B-Instruct

python scripts/generate_behaviors.py \
  --sources characterrag \
  --num-groups 1 \
  --output-dir data/behaviors \
  --condition baseline \
  --api-base http://127.0.0.1:8000/v1
```

Full pipeline evaluation across configured personas:

```bash
python scripts/run_experiments.py --scope characterrag
```

Questionnaire baseline (BFI, 16Personalities, BDI, BSS):

```bash
python scripts/evaluate_questionnaire.py --source characterrag --gpu 0
```

Reliability and validity analysis on saved assessment outputs:

```bash
genpt eval --experiment reliability --results-dir ./results --output-dir ./eval_output
genpt eval --experiment validity --results-dir ./results --output-dir ./eval_output
```

## Persona Formats and Metrics

- **Custom personas**: pass `--persona-prompt` or `--persona-file` in the CLI, or `source="custom"` with `persona_prompt` in the HTTP API.
- **CharacterRAG**: one directory per character under `characters/CharacterRAG/` with `{name}_en.prompt.txt` and ground-truth labels in `characters/CharacterRAG/pdb_labels.json`.
- **AnnaAgent**: dialogue-grounded clinical personas with 0-3 depression and suicide risk grades. The original dialogue files are not redistributed here, while the `--source annaagent` loader and evaluation paths remain ready for compatible local datasets.

Evaluation metrics in `genpt/evaluation/metrics.py` cover exact accuracy, macro-F1, and MAE for Big Five (1-5), Depression (0-3), and Suicide (0-3), plus per-axis accuracy, 4-of-4 type accuracy, and Hamming distance (0-4) for MBTI.

## Citation

If you use GenPT or its stimuli in your research, please cite the ACL 2026 paper:

```bibtex
@inproceedings{wang-etal-2026-genpt,
    title = "{G}en{PT}: Beyond Self-Report for Reliable {LLM} Psychometrics via Generative Projective Testing",
    author = "Wang, Ming  and
      Wu, Shuang  and
      Wang, Bixuan  and
      Lin, Lu  and
      Chen, Yuxin  and
      Yang, Xiaocui  and
      Wang, Daling  and
      Feng, Shi  and
      Zhang, Yifei  and
      Sun, Yufan",
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.1901/",
    doi = "10.18653/v1/2026.acl-long.1901",
    pages = "40958--40974",
    ISBN = "979-8-89176-390-6",
    abstract = "Self-report questionnaires remain the default tool for probing the psychological characteristics of Large Language Model (LLM) agents, yet classical instruments (BFI, BDI, MBTI, BSS) inherit three well-known threats under LLMs: contamination from training corpora, directional bias under social-desirability framing, and limited responsiveness to context beyond the item text. We ask whether a \textit{projective} paradigm can be adapted into a usable psychometric tool for LLM agents. We introduce \textbf{GenPT} (Generative Projective Testing), which reformulates TAT, Rorschach, and SCT with newly generated stimuli and organises assessment as a three-stage pipeline (Behavior Collection $\to$ Interpretation $\to$ Diagnosis) grounded in SCORS-G and a Simplified Rorschach Analysis System. On personality traits (Big Five, MBTI) and mental-health risks (depression, suicide ideation), questionnaires exhibit systematic directional shifts under social-desirability framing, most strongly on suicide ideation, whereas GenPT{'}s collected behavioral patterns stay near the symmetric baseline; under a longitudinal counselling context, GenPT-based depression assessment shifts by roughly an order of magnitude more than its questionnaire counterpart. Questionnaires remain competitive on clean-persona trait tasks where items align lexically with the persona description. Overall, GenPT complements rather than replaces self-report when contamination resistance, bias asymmetry, and context sensitivity matter. Code and stimuli: \url{https://github.com/sci-m-wang/GenPT}."
}
```
