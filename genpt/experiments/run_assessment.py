"""
GenPT Assessment Runner

Main entry point for running psychological assessments using the GenPT framework.
Supports custom persona prompts, CharacterRAG profiles, and AnnaAgent entries.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ..config import (
    EXAMINEE_MODEL_CONFIG,
    RORSCHACH_DIR,
    SCT_DATA_FILE,
    TAT_DIR,
)
from ..llm.base import BaseLLM, GenerationConfig
from ..pipeline.examinee import RorschachResponse, SCTResponse, TATResponse
from ..service import (
    BackendSettings,
    build_clients,
    create_examinee,
    parse_task_list,
    run_diagnosis,
    run_interpretation,
    serialize_diagnosis,
    serialize_interpretation,
)
from ..stimuli.rorschach import RorschachStimuli
from ..stimuli.sct import SCTStimuli
from ..stimuli.tat import TATStimuli

logger = logging.getLogger("genpt.assessment")


@dataclass
class AssessmentConfig:
    """Configuration for a single assessment run."""

    # Character source: "characterrag", "annaagent", or "custom"
    source_type: str = "characterrag"
    character_path: str = ""
    character_id: Optional[str] = None
    persona_name: Optional[str] = None
    persona_prompt: Optional[str] = None
    persona_file: Optional[str] = None

    # Stimuli selection (paper defaults: 8 TAT 4:3:1, 10 Rorschach, 20 SCT)
    num_tat_images: int = 8
    tat_categories: Optional[List[str]] = None
    num_rorschach_cards: int = 10
    num_sct_stems: int = 20
    sct_domains: Optional[List[str]] = None
    seed: int = 42

    # Assessment options
    include_rorschach_inquiry: bool = True
    condition: str = "baseline"  # baseline | sdb_job | sdb_clinical
    tasks: Optional[List[str]] = None  # None = all 4 tasks
    prompt_mode: str = "cot"  # cot | json

    # Model settings
    model_name: Optional[str] = None
    use_api: Optional[bool] = None
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    interpreter_model: Optional[str] = None
    interpreter_api_base: Optional[str] = None
    interpreter_api_key: Optional[str] = None
    enable_thinking: Optional[bool] = None

    # Generation settings
    max_tokens: Optional[int] = 1024
    temperature: float = 0.8

    # Output
    output_dir: Optional[str] = "./results"
    output_file: Optional[str] = None
    save_raw_responses: bool = True

    def to_backend_settings(self) -> BackendSettings:
        """Build merged BackendSettings (explicit config fields override env defaults)."""
        env_defaults = BackendSettings.from_env()
        override = BackendSettings(
            examinee_model=self.model_name,
            api_base=self.api_base,
            api_key=self.api_key,
            interpreter_model=self.interpreter_model,
            interpreter_api_base=self.interpreter_api_base,
            interpreter_api_key=self.interpreter_api_key,
            use_api=self.use_api,
            enable_thinking=self.enable_thinking,
        )
        return env_defaults.merge(override)

    def safe_dict(self) -> Dict[str, Any]:
        """Return config dict with API keys redacted."""
        data = asdict(self)
        if data.get("api_key"):
            data["api_key"] = "***"
        if data.get("interpreter_api_key"):
            data["interpreter_api_key"] = "***"
        return data


@dataclass
class AssessmentResult:
    """Complete result from an assessment."""

    config: AssessmentConfig
    persona_name: str
    source_type: str
    source_id: str

    # Raw responses
    tat_responses: List[Dict[str, Any]]
    rorschach_responses: List[Dict[str, Any]]
    sct_responses: List[Dict[str, Any]]

    # Interpreted scores
    interpretation: Optional[Dict[str, Any]] = None

    # Final diagnosis
    diagnosis: Optional[Dict[str, Any]] = None

    # Metadata
    timestamp: str = ""
    duration_seconds: float = 0.0

    def to_dict(self, include_responses: bool = True) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "persona_name": self.persona_name,
            "source_type": self.source_type,
            "source_id": self.source_id,
            "timestamp": self.timestamp,
            "duration_seconds": round(self.duration_seconds, 3),
            "config": self.config.safe_dict(),
            "interpretation": self.interpretation,
            "diagnosis": self.diagnosis,
        }
        if include_responses:
            payload["responses"] = {
                "tat": self.tat_responses,
                "rorschach": self.rorschach_responses,
                "sct": self.sct_responses,
            }
        return payload


def run_single_assessment(
    config: AssessmentConfig,
    examinee_model: Optional[BaseLLM] = None,
    interpreter_model: Optional[BaseLLM] = None,
    diagnostician_model: Optional[BaseLLM] = None,
) -> AssessmentResult:
    """
    Run a complete psychological assessment on a single persona.

    Args:
        config: Assessment configuration
        examinee_model: Pre-initialized multimodal LLM for examinee
        interpreter_model: Pre-initialized text LLM for interpreter
        diagnostician_model: Pre-initialized text LLM for diagnostician

    Returns:
        AssessmentResult with responses, structured interpretation, and diagnosis
    """
    start_time = datetime.now()
    logger.info(
        "Starting assessment: source=%s, target=%s",
        config.source_type,
        config.character_path or config.persona_name or "custom",
    )

    backend = config.to_backend_settings()
    if examinee_model is None or interpreter_model is None:
        built_ex, built_it = build_clients(
            backend,
            need_examinee=examinee_model is None,
            need_interpreter=interpreter_model is None,
        )
        if examinee_model is None:
            examinee_model = built_ex
        if interpreter_model is None:
            interpreter_model = built_it

    if diagnostician_model is None:
        diagnostician_model = interpreter_model

    assert examinee_model is not None
    assert interpreter_model is not None
    assert diagnostician_model is not None

    generation_config = GenerationConfig(
        max_tokens=config.max_tokens,
        temperature=config.temperature,
    )

    # Load persona and construct Examinee
    examinee = create_examinee(
        llm=examinee_model,
        source=config.source_type,
        character_path=config.character_path or None,
        character_id=config.character_id,
        persona_name=config.persona_name,
        persona_prompt=config.persona_prompt,
        persona_file=config.persona_file,
        condition=config.condition,
        generation_config=generation_config,
    )
    persona = examinee.persona
    logger.info("Loaded persona: %s", persona.name)

    # Load and select stimuli
    tat_stimuli = TATStimuli(stimuli_dir=TAT_DIR)
    rorschach_stimuli = RorschachStimuli(stimuli_dir=RORSCHACH_DIR)
    sct_stimuli = SCTStimuli(data_file=SCT_DATA_FILE)

    tat_images = (
        tat_stimuli.select_for_assessment(
            num_total=config.num_tat_images, seed=config.seed
        )
        if config.num_tat_images > 0
        else []
    )
    rorschach_cards = (
        rorschach_stimuli.select_variants(seed=config.seed)[: config.num_rorschach_cards]
        if config.num_rorschach_cards > 0
        else []
    )
    sct_stems = (
        sct_stimuli.select_for_assessment(
            num_total=config.num_sct_stems, seed=config.seed
        )
        if config.num_sct_stems > 0
        else []
    )

    logger.info(
        "Selected stimuli: %d TAT, %d Rorschach, %d SCT",
        len(tat_images),
        len(rorschach_cards),
        len(sct_stems),
    )

    # Stage 1: Examinee response generation
    logger.info("Stage 1: Generating examinee responses...")
    tat_resp_objects: List[TATResponse] = []
    for i, img in enumerate(tat_images, 1):
        logger.info("  TAT %d/%d: %s", i, len(tat_images), img.id)
        tat_resp_objects.append(examinee.respond_tat(img))

    tat_responses = [
        {"image_id": r.image_id, "narrative": r.narrative} for r in tat_resp_objects
    ]

    rorschach_resp_objects: List[RorschachResponse] = []
    if rorschach_cards:
        logger.info("  Rorschach (%d cards)...", len(rorschach_cards))
        rorschach_resp_objects = examinee.respond_rorschach(
            rorschach_cards,
            include_inquiry=config.include_rorschach_inquiry,
        )
    rorschach_responses = [
        {
            "card_number": r.card_number,
            "perception": r.perception,
            "inquiry": r.inquiry,
        }
        for r in rorschach_resp_objects
    ]

    sct_resp_objects: List[SCTResponse] = []
    for i, stem in enumerate(sct_stems, 1):
        logger.info("  SCT %d/%d: %s", i, len(sct_stems), stem.id)
        sct_resp_objects.append(examinee.respond_sct(stem))

    sct_responses = [
        {"stem_id": r.stem_id, "stem": r.stem, "completion": r.completion}
        for r in sct_resp_objects
    ]

    # Stage 2: Interpretation
    logger.info("Stage 2: Interpreting responses (mode=%s)...", config.prompt_mode)
    interpretation_result = run_interpretation(
        tat_responses=tat_resp_objects,
        rorschach_responses=rorschach_resp_objects,
        sct_responses=sct_resp_objects,
        llm=interpreter_model,
        prompt_mode=config.prompt_mode,
    )
    interpretation_dict = serialize_interpretation(interpretation_result)

    # Stage 3: Diagnosis
    selected_tasks = parse_task_list(config.tasks)
    logger.info(
        "Stage 3: Running diagnosis for tasks=%s (mode=%s)...",
        selected_tasks,
        config.prompt_mode,
    )
    diagnosis_result = run_diagnosis(
        interpretation=interpretation_result,
        llm=diagnostician_model,
        tasks=selected_tasks,
        prompt_mode=config.prompt_mode,
    )
    diagnosis_dict = serialize_diagnosis(diagnosis_result)

    duration = (datetime.now() - start_time).total_seconds()
    logger.info("Assessment completed in %.1fs", duration)

    result = AssessmentResult(
        config=config,
        persona_name=persona.name,
        source_type=persona.source_type,
        source_id=persona.source_id or "",
        tat_responses=tat_responses,
        rorschach_responses=rorschach_responses,
        sct_responses=sct_responses,
        interpretation=interpretation_dict,
        diagnosis=diagnosis_dict,
        timestamp=start_time.isoformat(),
        duration_seconds=duration,
    )

    if config.output_file:
        save_results_to_file(
            result,
            config.output_file,
            include_responses=config.save_raw_responses,
        )
    elif config.output_dir:
        save_results(
            result,
            config.output_dir,
            include_responses=config.save_raw_responses,
        )

    return result


def run_batch_assessment(
    configs: List[AssessmentConfig],
    shared_model: bool = True,
) -> List[AssessmentResult]:
    """Run assessments on multiple personas, optionally sharing model clients."""
    results: List[AssessmentResult] = []
    examinee = None
    interp = None

    if shared_model and configs:
        backend = configs[0].to_backend_settings()
        examinee, interp = build_clients(backend)

    for i, config in enumerate(configs, 1):
        logger.info("Assessment %d/%d", i, len(configs))
        result = run_single_assessment(
            config,
            examinee_model=examinee,
            interpreter_model=interp,
            diagnostician_model=interp,
        )
        results.append(result)

    return results


def save_results_to_file(
    result: AssessmentResult,
    output_path: Union[str, Path],
    *,
    include_responses: bool = True,
) -> Path:
    """Save assessment results to an explicit JSON file path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            result.to_dict(include_responses=include_responses),
            f,
            ensure_ascii=False,
            indent=2,
        )
    logger.info("Results saved to: %s", path)
    return path


def save_results(
    result: AssessmentResult,
    output_dir: Union[str, Path],
    *,
    include_responses: bool = True,
) -> Path:
    """Save assessment results to a timestamped JSON file inside ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = result.persona_name.replace(" ", "_").replace("/", "_")
    filename = f"{safe_name}_{timestamp}.json"
    return save_results_to_file(
        result,
        output_dir / filename,
        include_responses=include_responses,
    )


def main() -> None:
    """Standalone CLI entry point for running a single assessment."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run GenPT psychological assessment")
    parser.add_argument(
        "--source",
        choices=["characterrag", "annaagent", "custom"],
        default="characterrag",
        help="Persona data source",
    )
    parser.add_argument("--character-path", default="", help="Character path or key")
    parser.add_argument("--character-id", help="Character ID (for AnnaAgent)")
    parser.add_argument("--persona-name", help="Persona name (for custom source)")
    parser.add_argument("--persona-prompt", help="Inline system prompt (for custom source)")
    parser.add_argument("--persona-file", help="Path to system prompt file (for custom source)")
    parser.add_argument("--num-tat", type=int, default=8)
    parser.add_argument("--num-rorschach", type=int, default=10)
    parser.add_argument("--num-sct", type=int, default=20)
    parser.add_argument("--skip-inquiry", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks", default="all")
    parser.add_argument("--prompt-mode", choices=["cot", "json"], default="cot")
    parser.add_argument("--model", default=None, help="Examinee model name")
    parser.add_argument("--interpreter-model", default=None, help="Interpreter/Diagnostician model")
    parser.add_argument("--use-api", action="store_true")
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--interpreter-api-base", default=None)
    parser.add_argument("--interpreter-api-key", default=None)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument("--output", dest="output_file", default=None)

    args = parser.parse_args()

    config = AssessmentConfig(
        source_type=args.source,
        character_path=args.character_path,
        character_id=args.character_id,
        persona_name=args.persona_name,
        persona_prompt=args.persona_prompt,
        persona_file=args.persona_file,
        num_tat_images=args.num_tat,
        num_rorschach_cards=args.num_rorschach,
        num_sct_stems=args.num_sct,
        include_rorschach_inquiry=not args.skip_inquiry,
        seed=args.seed,
        tasks=parse_task_list(args.tasks),
        prompt_mode=args.prompt_mode,
        model_name=args.model or EXAMINEE_MODEL_CONFIG.model_name if not args.use_api else args.model,
        use_api=True if (args.use_api or args.api_base or args.api_key) else None,
        api_base=args.api_base,
        api_key=args.api_key,
        interpreter_model=args.interpreter_model,
        interpreter_api_base=args.interpreter_api_base,
        interpreter_api_key=args.interpreter_api_key,
        enable_thinking=args.enable_thinking or None,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        output_dir=None if args.output_file else args.output_dir,
        output_file=args.output_file,
    )

    result = run_single_assessment(config)
    print(f"Persona: {result.persona_name} ({result.duration_seconds:.1f}s)")
    if result.diagnosis:
        if result.diagnosis.get("big_five"):
            bf = result.diagnosis["big_five"]
            print(
                f"Big Five: O={bf.get('O')}, C={bf.get('C')}, E={bf.get('E')}, "
                f"A={bf.get('A')}, N={bf.get('N')}"
            )
        if result.diagnosis.get("mbti"):
            print(f"MBTI: {result.diagnosis['mbti'].get('type')}")
        if result.diagnosis.get("depression"):
            dep = result.diagnosis["depression"]
            print(f"Depression: {dep.get('level')} ({dep.get('label')})")
        if result.diagnosis.get("suicide"):
            sui = result.diagnosis["suicide"]
            print(f"Suicide: {sui.get('level')} ({sui.get('label')})")


if __name__ == "__main__":
    main()
