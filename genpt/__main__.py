"""
GenPT CLI entry point.

Usage:
    genpt assess ...
    genpt interpret ...
    genpt diagnose ...
    genpt stimuli ...
    genpt personas ...
    genpt eval ...
    genpt serve ...
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _add_backend_args(parser: argparse.ArgumentParser, *, include_examinee: bool = True) -> None:
    """Attach shared LLM backend flags to a subcommand parser."""
    if include_examinee:
        parser.add_argument(
            "--model",
            default=None,
            help="Examinee model name (or shared model when --interpreter-model is omitted).",
        )
        parser.add_argument(
            "--interpreter-model",
            default=None,
            help="Model name for Stage 2 Interpreter and Stage 3 Diagnostician.",
        )
        parser.add_argument(
            "--interpreter-api-base",
            default=None,
            help="Separate OpenAI-compatible API base URL for Interpreter/Diagnostician.",
        )
        parser.add_argument(
            "--interpreter-api-key",
            default=None,
            help="Separate API key for Interpreter/Diagnostician.",
        )
    else:
        parser.add_argument(
            "--model",
            default=None,
            help="Text model name for Interpreter/Diagnostician.",
        )

    parser.add_argument(
        "--use-api",
        action="store_true",
        help="Force OpenAI-compatible API mode (auto-enabled when --api-base or --api-key is set).",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Force local HuggingFace transformers inference instead of API mode.",
    )
    parser.add_argument(
        "--api-base",
        default=None,
        help="OpenAI-compatible API base URL (env: GENPT_API_BASE / OPENAI_BASE_URL).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key (env: GENPT_API_KEY / OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable reasoning/thinking chat template kwargs (for models such as Qwen3 on vLLM).",
    )


def _backend_from_args(args: argparse.Namespace, *, examinee_included: bool = True):
    from .service import BackendSettings

    env_defaults = BackendSettings.from_env()
    use_api: Optional[bool] = None
    if getattr(args, "local", False):
        use_api = False
    elif getattr(args, "use_api", False) or args.api_base or args.api_key:
        use_api = True

    if examinee_included:
        override = BackendSettings(
            examinee_model=args.model,
            api_base=args.api_base,
            api_key=args.api_key,
            interpreter_model=args.interpreter_model,
            interpreter_api_base=args.interpreter_api_base,
            interpreter_api_key=args.interpreter_api_key,
            use_api=use_api,
            enable_thinking=True if args.enable_thinking else None,
        )
    else:
        override = BackendSettings(
            interpreter_model=args.model,
            interpreter_api_base=args.api_base,
            interpreter_api_key=args.api_key,
            api_base=args.api_base,
            api_key=args.api_key,
            use_api=use_api,
            enable_thinking=True if args.enable_thinking else None,
        )

    return env_defaults.merge(override)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="genpt",
        description="GenPT: Generative Projective Testing for LLM Psychological Assessment",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable INFO logging to stderr.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ---- assess ----
    assess_parser = subparsers.add_parser(
        "assess",
        help="Run the full three-stage projective assessment (Examinee -> Interpreter -> Diagnostician).",
    )
    assess_parser.add_argument(
        "--source",
        choices=["characterrag", "annaagent", "custom"],
        default=None,
        help="Persona source (auto-selects 'custom' when --persona-prompt or --persona-file is given).",
    )
    assess_parser.add_argument(
        "--character-path",
        default="",
        help="CharacterRAG key (e.g. 'anya_forger'), profile path, or AnnaAgent JSON path.",
    )
    assess_parser.add_argument(
        "--character-id",
        default=None,
        help="Character ID (required for --source annaagent).",
    )
    assess_parser.add_argument(
        "--persona-name",
        default=None,
        help="Display name for a custom persona (or override for CharacterRAG).",
    )
    assess_parser.add_argument(
        "--persona-prompt",
        default=None,
        help="Inline system prompt for --source custom.",
    )
    assess_parser.add_argument(
        "--persona-file",
        default=None,
        help="Text file containing a system prompt for --source custom.",
    )
    assess_parser.add_argument(
        "--tasks",
        default="all",
        help="Comma-separated tasks or aliases: all, personality, mental_health, big_five, mbti, depression, suicide.",
    )
    assess_parser.add_argument(
        "--condition",
        choices=["baseline", "sdb_job", "sdb_clinical"],
        default="baseline",
        help="Optional situational framing applied to the examinee.",
    )
    assess_parser.add_argument(
        "--prompt-mode",
        choices=["cot", "json"],
        default="cot",
        help="Stage 2/3 prompt mode: 'cot' (batched analysis + answer) or 'json' (direct JSON).",
    )
    assess_parser.add_argument("--num-tat", type=int, default=8, help="TAT images (default: 8)")
    assess_parser.add_argument(
        "--num-rorschach", type=int, default=10, help="Rorschach cards (default: 10)"
    )
    assess_parser.add_argument("--num-sct", type=int, default=20, help="SCT stems (default: 20)")
    assess_parser.add_argument(
        "--skip-inquiry",
        action="store_true",
        help="Skip the Rorschach inquiry follow-up turn.",
    )
    assess_parser.add_argument("--temperature", type=float, default=0.8, help="Examinee temperature")
    assess_parser.add_argument("--max-tokens", type=int, default=1024, help="Examinee max tokens")
    assess_parser.add_argument("--seed", type=int, default=42, help="Random seed for stimuli sampling")
    assess_parser.add_argument(
        "--output-dir",
        default="./results",
        help="Directory for timestamped JSON results (default: ./results).",
    )
    assess_parser.add_argument(
        "--output",
        dest="output_file",
        default=None,
        help="Write result JSON to this exact file path instead of --output-dir.",
    )
    assess_parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write output files to disk.",
    )
    assess_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Print the complete result as JSON to stdout.",
    )
    _add_backend_args(assess_parser, include_examinee=True)

    # ---- interpret ----
    interpret_parser = subparsers.add_parser(
        "interpret",
        help="Run Stage 2 (Interpreter) on pre-collected TAT/Rorschach/SCT responses JSON.",
    )
    interpret_parser.add_argument(
        "--input",
        required=True,
        help="Path to JSON file containing responses ({tat, rorschach, sct} or an assessment output).",
    )
    interpret_parser.add_argument("--output", default=None, help="Optional output JSON file path.")
    interpret_parser.add_argument(
        "--prompt-mode", choices=["cot", "json"], default="cot", help="Prompt mode (default: cot)."
    )
    interpret_parser.add_argument(
        "--json", dest="as_json", action="store_true", help="Print interpretation JSON to stdout."
    )
    _add_backend_args(interpret_parser, include_examinee=False)

    # ---- diagnose ----
    diagnose_parser = subparsers.add_parser(
        "diagnose",
        help="Run Stage 3 (Diagnostician) on a structured interpretation JSON file.",
    )
    diagnose_parser.add_argument(
        "--input",
        required=True,
        help="Path to interpretation JSON file (or full assessment output containing 'interpretation').",
    )
    diagnose_parser.add_argument(
        "--tasks",
        default="all",
        help="Tasks to predict: all, personality, mental_health, big_five, mbti, depression, suicide.",
    )
    diagnose_parser.add_argument("--output", default=None, help="Optional output JSON file path.")
    diagnose_parser.add_argument(
        "--prompt-mode", choices=["cot", "json"], default="cot", help="Prompt mode (default: cot)."
    )
    diagnose_parser.add_argument(
        "--json", dest="as_json", action="store_true", help="Print diagnosis JSON to stdout."
    )
    _add_backend_args(diagnose_parser, include_examinee=False)

    # ---- stimuli ----
    stimuli_parser = subparsers.add_parser("stimuli", help="Inspect or sample loaded stimuli.")
    stimuli_parser.add_argument(
        "--type",
        choices=["tat", "rorschach", "sct", "all"],
        default="all",
        help="Stimuli type to inspect.",
    )
    stimuli_parser.add_argument(
        "--sample",
        action="store_true",
        help="Include a sampled assessment battery preview.",
    )
    stimuli_parser.add_argument("--num-tat", type=int, default=8)
    stimuli_parser.add_argument("--num-rorschach", type=int, default=10)
    stimuli_parser.add_argument("--num-sct", type=int, default=20)
    stimuli_parser.add_argument("--seed", type=int, default=42)
    stimuli_parser.add_argument(
        "--json", dest="as_json", action="store_true", help="Emit JSON output."
    )

    # ---- personas ----
    personas_parser = subparsers.add_parser(
        "personas", help="List built-in CharacterRAG personas."
    )
    personas_parser.add_argument(
        "--json", dest="as_json", action="store_true", help="Emit JSON output."
    )

    # ---- eval ----
    eval_parser = subparsers.add_parser("eval", help="Run evaluation experiments on saved results.")
    eval_parser.add_argument(
        "--experiment",
        required=True,
        choices=["reliability", "validity"],
        help="Experiment to run.",
    )
    eval_parser.add_argument("--results-dir", required=True, help="Results directory.")
    eval_parser.add_argument("--output-dir", default="./eval_output", help="Output directory.")

    # ---- serve ----
    serve_parser = subparsers.add_parser(
        "serve", help="Start the GenPT HTTP API server."
    )
    serve_parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    serve_parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    serve_parser.add_argument(
        "--results-dir",
        default=None,
        help="Optional directory to persist completed assessment JSON files.",
    )
    serve_parser.add_argument(
        "--server-api-key",
        default=None,
        help="Optional Bearer token required on /v1/* endpoints (env: GENPT_SERVER_API_KEY).",
    )
    serve_parser.add_argument(
        "--cors-origins",
        default="*",
        help="Comma-separated allowed CORS origins (default: '*').",
    )
    serve_parser.add_argument(
        "--max-workers",
        type=int,
        default=2,
        help="Background worker threads for async assessment jobs (default: 2).",
    )
    serve_parser.add_argument(
        "--log-level",
        default="info",
        choices=["critical", "error", "warning", "info", "debug"],
        help="Uvicorn log level (default: info).",
    )
    _add_backend_args(serve_parser, include_examinee=True)

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )

    if args.command == "assess":
        _run_assess(args)
    elif args.command == "interpret":
        _run_interpret(args)
    elif args.command == "diagnose":
        _run_diagnose(args)
    elif args.command == "stimuli":
        _run_stimuli(args)
    elif args.command == "personas":
        _run_personas(args)
    elif args.command == "eval":
        _run_eval(args)
    elif args.command == "serve":
        _run_serve(args)


def _print_diagnosis_summary(diag: dict) -> None:
    if not diag:
        return
    if diag.get("big_five"):
        bf = diag["big_five"]
        print(
            f"Big Five: O={bf.get('O')} C={bf.get('C')} E={bf.get('E')} "
            f"A={bf.get('A')} N={bf.get('N')}"
        )
    if diag.get("mbti"):
        print(f"MBTI: {diag['mbti'].get('type')}")
    if diag.get("depression"):
        dep = diag["depression"]
        print(f"Depression: {dep.get('level')} ({dep.get('label')})")
    if diag.get("suicide"):
        sui = diag["suicide"]
        print(f"Suicide: {sui.get('level')} ({sui.get('label')})")


def _run_assess(args: argparse.Namespace) -> None:
    from .experiments.run_assessment import AssessmentConfig, run_single_assessment
    from .service import parse_task_list

    source = args.source
    if source is None:
        if args.persona_prompt or args.persona_file:
            source = "custom"
        else:
            source = "characterrag"

    backend = _backend_from_args(args, examinee_included=True)
    ex_cfg = backend.to_examinee_model_config()
    it_cfg = backend.to_interpreter_model_config()

    output_dir = None if (args.no_save or args.output_file) else args.output_dir
    output_file = None if args.no_save else args.output_file

    config = AssessmentConfig(
        source_type=source,
        character_path=args.character_path,
        character_id=args.character_id,
        persona_name=args.persona_name,
        persona_prompt=args.persona_prompt,
        persona_file=args.persona_file,
        num_tat_images=args.num_tat,
        num_rorschach_cards=args.num_rorschach,
        num_sct_stems=args.num_sct,
        include_rorschach_inquiry=not args.skip_inquiry,
        condition=args.condition,
        tasks=parse_task_list(args.tasks),
        prompt_mode=args.prompt_mode,
        seed=args.seed,
        model_name=ex_cfg.model_name,
        use_api=bool(ex_cfg.api_base or ex_cfg.api_key),
        api_base=ex_cfg.api_base,
        api_key=ex_cfg.api_key,
        interpreter_model=it_cfg.model_name,
        interpreter_api_base=it_cfg.api_base,
        interpreter_api_key=it_cfg.api_key,
        enable_thinking=it_cfg.enable_thinking,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        output_dir=output_dir,
        output_file=output_file,
    )

    result = run_single_assessment(config)
    if args.as_json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return

    print(f"Assessment complete for {result.persona_name} ({result.duration_seconds:.1f}s)")
    _print_diagnosis_summary(result.diagnosis or {})


def _run_interpret(args: argparse.Namespace) -> None:
    from .service import (
        build_clients,
        parse_responses_payload,
        run_interpretation,
        serialize_interpretation,
    )

    raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    tat, ror, sct = parse_responses_payload(raw)
    backend = _backend_from_args(args, examinee_included=False)
    _, it_llm = build_clients(backend, need_examinee=False, need_interpreter=True)
    assert it_llm is not None

    result = run_interpretation(
        tat_responses=tat,
        rorschach_responses=ror,
        sct_responses=sct,
        llm=it_llm,
        prompt_mode=args.prompt_mode,
    )
    payload = {"interpretation": serialize_interpretation(result)}

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if args.as_json or not args.output:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Interpretation saved to {args.output}")


def _run_diagnose(args: argparse.Namespace) -> None:
    from .service import (
        build_clients,
        deserialize_interpretation,
        parse_task_list,
        run_diagnosis,
        serialize_diagnosis,
    )

    raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    interp_obj = deserialize_interpretation(raw)
    tasks = parse_task_list(args.tasks)

    backend = _backend_from_args(args, examinee_included=False)
    _, it_llm = build_clients(backend, need_examinee=False, need_interpreter=True)
    assert it_llm is not None

    result = run_diagnosis(
        interpretation=interp_obj,
        llm=it_llm,
        tasks=tasks,
        prompt_mode=args.prompt_mode,
    )
    diag_dict = serialize_diagnosis(result)
    payload = {"diagnosis": diag_dict}

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_diagnosis_summary(diag_dict)
        if args.output:
            print(f"Diagnosis saved to {args.output}")


def _run_stimuli(args: argparse.Namespace) -> None:
    if args.as_json or args.sample:
        from .service import inspect_stimuli

        data = inspect_stimuli(
            args.type,
            sample=args.sample,
            num_tat=args.num_tat,
            num_rorschach=args.num_rorschach,
            num_sct=args.num_sct,
            seed=args.seed,
        )
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return

    from .stimuli.rorschach import RorschachStimuli
    from .stimuli.sct import SCTStimuli
    from .stimuli.tat import TATStimuli

    if args.type in ("tat", "all"):
        print(TATStimuli().summary())
        print()
    if args.type in ("rorschach", "all"):
        print(RorschachStimuli().summary())
        print()
    if args.type in ("sct", "all"):
        print(SCTStimuli().summary())
        print()


def _run_personas(args: argparse.Namespace) -> None:
    from .service import list_characterrag_personas

    personas = list_characterrag_personas()
    if args.as_json:
        print(json.dumps({"count": len(personas), "personas": personas}, ensure_ascii=False, indent=2))
        return

    if not personas:
        print("No built-in CharacterRAG personas found.")
        return

    print(f"Built-in CharacterRAG personas ({len(personas)}):")
    for item in personas:
        gt_mark = " [GT]" if item["has_ground_truth"] else ""
        print(f"  {item['key']:18s} {item['name']}{gt_mark}")


def _run_eval(args: argparse.Namespace) -> None:
    print(f"[eval] Experiment: {args.experiment}")
    if args.experiment == "reliability":
        from .experiments.eval_reliability import run_reliability_evaluation

        run_reliability_evaluation(args.results_dir, args.output_dir)
    elif args.experiment == "validity":
        from .experiments.eval_validity import run_validity_evaluation

        run_validity_evaluation(args.results_dir, args.output_dir)


def _run_serve(args: argparse.Namespace) -> None:
    try:
        import uvicorn
        from .server import ServerSettings, create_app
    except ImportError as exc:
        raise SystemExit(
            "Server dependencies missing. Install them with: pip install fastapi uvicorn"
        ) from exc

    env_settings = ServerSettings.from_env()
    backend = _backend_from_args(args, examinee_included=True)
    origins = [o.strip() for o in args.cors_origins.split(",") if o.strip()] or ["*"]

    settings = ServerSettings(
        backend=backend,
        results_dir=Path(args.results_dir) if args.results_dir else env_settings.results_dir,
        server_api_key=args.server_api_key or env_settings.server_api_key,
        cors_origins=origins,
        max_workers=max(1, args.max_workers),
    )
    app = create_app(settings=settings)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
