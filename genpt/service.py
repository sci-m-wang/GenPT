"""
GenPT Service and Orchestration Layer

Shared core functions backing the CLI (``genpt``), the HTTP API server
(``genpt serve``), and direct Python callers.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .config import (
    CHARACTERRAG_DIR,
    EXAMINEE_MODEL_CONFIG,
    INTERPRETER_MODEL_CONFIG,
    PDB_LABELS_PATH,
    RORSCHACH_DIR,
    SCT_DATA_FILE,
    TAT_DIR,
    ModelConfig,
)
from .llm.base import BaseLLM, GenerationConfig
from .llm.qwen import create_client_from_config
from .pipeline.batch_runner import (
    BatchDiagnostician,
    BatchInterpreter,
    DiagJob,
    _InterpJob,
)
from .pipeline.diagnostician import (
    BigFivePrediction,
    DepressionPrediction,
    DiagnosisResult,
    Diagnostician,
    MBTIPrediction,
    SuicidePrediction,
)
from .pipeline.examinee import (
    Examinee,
    RorschachResponse,
    SCTResponse,
    TATResponse,
)
from .pipeline.interpreter import (
    InterpretationResult,
    Interpreter,
    SCORSGScore,
    SCTScore,
    SRASScore,
)
from .pipeline.validity import sdb_system_message
from .stimuli.rorschach import RorschachStimuli
from .stimuli.sct import SCTStimuli
from .stimuli.tat import TATStimuli

VALID_TASKS: Tuple[str, ...] = ("big_five", "mbti", "depression", "suicide")
TASK_ALIASES: Dict[str, Tuple[str, ...]] = {
    "all": VALID_TASKS,
    "personality": ("big_five", "mbti"),
    "mental_health": ("depression", "suicide"),
}
VALID_CONDITIONS: Tuple[str, ...] = ("baseline", "sdb_job", "sdb_clinical")


def parse_task_list(tasks: Optional[Union[str, Sequence[str]]]) -> List[str]:
    """Normalize a task specification into an ordered, deduplicated list of task names."""
    if tasks is None:
        return list(VALID_TASKS)

    raw_items: List[str] = []
    if isinstance(tasks, str):
        raw_items = [part.strip().lower() for part in tasks.split(",") if part.strip()]
    else:
        for item in tasks:
            for part in str(item).split(","):
                cleaned = part.strip().lower()
                if cleaned:
                    raw_items.append(cleaned)

    if not raw_items:
        return list(VALID_TASKS)

    resolved: List[str] = []
    for item in raw_items:
        expanded = TASK_ALIASES.get(item)
        if expanded is not None:
            for t in expanded:
                if t not in resolved:
                    resolved.append(t)
        elif item in VALID_TASKS:
            if item not in resolved:
                resolved.append(item)
        else:
            raise ValueError(
                f"Unknown task {item!r}. Valid tasks: {list(VALID_TASKS)} "
                f"or aliases: {list(TASK_ALIASES)}"
            )
    return resolved


@dataclass
class BackendSettings:
    """Model and API connection settings for Examinee and Interpreter/Diagnostician."""

    examinee_model: Optional[str] = None
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    interpreter_model: Optional[str] = None
    interpreter_api_base: Optional[str] = None
    interpreter_api_key: Optional[str] = None
    use_api: Optional[bool] = None
    enable_thinking: Optional[bool] = None

    @classmethod
    def from_env(cls) -> "BackendSettings":
        """Build default backend settings from environment variables."""
        api_base = os.environ.get("GENPT_API_BASE") or os.environ.get("OPENAI_BASE_URL")
        api_key = os.environ.get("GENPT_API_KEY") or os.environ.get("OPENAI_API_KEY")
        interp_base = os.environ.get("GENPT_INTERPRETER_API_BASE")
        interp_key = os.environ.get("GENPT_INTERPRETER_API_KEY")
        thinking_env = os.environ.get("GENPT_ENABLE_THINKING", "").strip().lower()
        enable_thinking = (
            thinking_env in ("1", "true", "yes") if thinking_env else False
        )
        return cls(
            examinee_model=os.environ.get("GENPT_EXAMINEE_MODEL"),
            api_base=api_base,
            api_key=api_key,
            interpreter_model=os.environ.get("GENPT_INTERPRETER_MODEL"),
            interpreter_api_base=interp_base,
            interpreter_api_key=interp_key,
            use_api=True if (api_base or api_key or interp_base or interp_key) else None,
            enable_thinking=enable_thinking,
        )

    def merge(self, override: Optional["BackendSettings"]) -> "BackendSettings":
        """Return a new BackendSettings with non-None values from ``override`` applied."""
        if override is None:
            return BackendSettings(**asdict(self))
        return BackendSettings(
            examinee_model=override.examinee_model or self.examinee_model,
            api_base=override.api_base or self.api_base,
            api_key=override.api_key or self.api_key,
            interpreter_model=override.interpreter_model or self.interpreter_model,
            interpreter_api_base=(
                override.interpreter_api_base or self.interpreter_api_base
            ),
            interpreter_api_key=override.interpreter_api_key or self.interpreter_api_key,
            use_api=override.use_api if override.use_api is not None else self.use_api,
            enable_thinking=(
                override.enable_thinking
                if override.enable_thinking is not None
                else self.enable_thinking
            ),
        )

    def to_examinee_model_config(self) -> ModelConfig:
        use_api = (
            self.use_api
            if self.use_api is not None
            else bool(self.api_base or self.api_key)
        )
        model_name = self.examinee_model or EXAMINEE_MODEL_CONFIG.model_name
        return ModelConfig(
            model_name=model_name,
            model_path=None if use_api else EXAMINEE_MODEL_CONFIG.model_path,
            api_base=self.api_base if use_api else None,
            api_key=(self.api_key or "EMPTY") if use_api else None,
            is_multimodal=True,
            enable_thinking=False,
        )

    def to_interpreter_model_config(self) -> ModelConfig:
        interp_base = self.interpreter_api_base or self.api_base
        interp_key = self.interpreter_api_key or self.api_key
        use_api = (
            self.use_api
            if self.use_api is not None
            else bool(interp_base or interp_key)
        )
        # When an API user specifies a single --model without --interpreter-model,
        # reuse that model so single-endpoint providers (e.g. OpenAI) work out of the box.
        if self.interpreter_model:
            model_name = self.interpreter_model
        elif use_api and self.examinee_model and not self.interpreter_api_base:
            model_name = self.examinee_model
        else:
            model_name = INTERPRETER_MODEL_CONFIG.model_name

        return ModelConfig(
            model_name=model_name,
            model_path=None if use_api else INTERPRETER_MODEL_CONFIG.model_path,
            api_base=interp_base if use_api else None,
            api_key=(interp_key or "EMPTY") if use_api else None,
            is_multimodal=False,
            enable_thinking=bool(self.enable_thinking),
        )

    def summary(self) -> Dict[str, Any]:
        """Safe non-secret summary suitable for health endpoints and logs."""
        ex = self.to_examinee_model_config()
        it = self.to_interpreter_model_config()
        return {
            "use_api": bool(ex.api_base or ex.api_key or it.api_base or it.api_key),
            "examinee_model": ex.model_name,
            "examinee_api_base": ex.api_base,
            "interpreter_model": it.model_name,
            "interpreter_api_base": it.api_base,
            "enable_thinking": it.enable_thinking,
        }


def build_clients(
    backend: BackendSettings,
    *,
    need_examinee: bool = True,
    need_interpreter: bool = True,
) -> Tuple[Optional[BaseLLM], Optional[BaseLLM]]:
    """Instantiate Examinee and Interpreter/Diagnostician LLM clients."""
    examinee_llm = (
        create_client_from_config(backend.to_examinee_model_config())
        if need_examinee
        else None
    )
    interpreter_llm = (
        create_client_from_config(backend.to_interpreter_model_config())
        if need_interpreter
        else None
    )
    return examinee_llm, interpreter_llm


# ============================================================
# Persona Resolution
# ============================================================


def list_characterrag_personas(
    characters_dir: Path = CHARACTERRAG_DIR,
) -> List[Dict[str, Any]]:
    """List built-in CharacterRAG personas available on disk."""
    labels: Dict[str, Any] = {}
    if PDB_LABELS_PATH.exists():
        try:
            with open(PDB_LABELS_PATH, "r", encoding="utf-8") as f:
                labels = json.load(f)
        except (OSError, json.JSONDecodeError):
            labels = {}

    personas: List[Dict[str, Any]] = []
    if not characters_dir.exists():
        return personas

    for entry in sorted(characters_dir.iterdir()):
        if not entry.is_dir():
            continue
        prompts = sorted(entry.glob("*_en.prompt.txt")) or sorted(
            entry.glob("*.prompt.txt")
        )
        if not prompts:
            continue
        key = entry.name
        personas.append(
            {
                "key": key,
                "name": key.replace("_", " ").title(),
                "prompt_file": str(prompts[0].relative_to(characters_dir.parent.parent)),
                "has_ground_truth": key in labels,
            }
        )
    return personas


def resolve_characterrag_path(
    character_or_path: str,
    characters_dir: Path = CHARACTERRAG_DIR,
) -> Path:
    """Resolve either a filesystem path or a CharacterRAG persona key (e.g. ``anya_forger``)."""
    direct = Path(character_or_path)
    if direct.exists():
        return direct

    candidate = (characters_dir / character_or_path).resolve()
    root = characters_dir.resolve()
    if root in candidate.parents and candidate.exists():
        return candidate

    available = [p["key"] for p in list_characterrag_personas(characters_dir)]
    raise FileNotFoundError(
        f"CharacterRAG persona not found: {character_or_path!r}. "
        f"Pass a valid path or one of the built-in keys: {available}"
    )


def create_examinee(
    llm: BaseLLM,
    *,
    source: str = "custom",
    character_path: Optional[str] = None,
    character_id: Optional[str] = None,
    persona_name: Optional[str] = None,
    persona_prompt: Optional[str] = None,
    persona_file: Optional[str] = None,
    condition: str = "baseline",
    generation_config: Optional[GenerationConfig] = None,
) -> Examinee:
    """Build an :class:`Examinee` from custom prompt text/file, CharacterRAG, or AnnaAgent."""
    if condition not in VALID_CONDITIONS:
        raise ValueError(
            f"Unknown condition {condition!r}. Valid conditions: {list(VALID_CONDITIONS)}"
        )

    extra_sys: List[str] = []
    if condition == "sdb_job":
        extra_sys.append(sdb_system_message("job"))
    elif condition == "sdb_clinical":
        extra_sys.append(sdb_system_message("clinical"))

    if source == "custom":
        prompt_text = persona_prompt
        if not prompt_text and persona_file:
            prompt_text = Path(persona_file).read_text(encoding="utf-8").strip()
        if not prompt_text:
            raise ValueError(
                "Custom persona requires either persona_prompt or persona_file."
            )
        name = persona_name or (
            Path(persona_file).stem if persona_file else "Custom_Persona"
        )
        return Examinee.from_custom(
            llm=llm,
            name=name,
            system_prompt=prompt_text,
            generation_config=generation_config,
            extra_system_messages=extra_sys or None,
        )

    if source == "characterrag":
        if not character_path:
            raise ValueError("characterrag source requires character_path or persona key.")
        resolved = resolve_characterrag_path(character_path)
        return Examinee.from_characterrag(
            llm=llm,
            profile_path=resolved,
            character_name=persona_name,
            generation_config=generation_config,
            extra_system_messages=extra_sys or None,
        )

    if source == "annaagent":
        if not character_path or not character_id:
            raise ValueError("annaagent source requires both character_path and character_id.")
        return Examinee.from_annaagent(
            llm=llm,
            json_path=character_path,
            character_id=character_id,
            generation_config=generation_config,
            extra_system_messages=extra_sys or None,
        )

    raise ValueError(
        f"Unknown persona source {source!r}. Expected 'custom', 'characterrag', or 'annaagent'."
    )


# ============================================================
# Serialization Helpers
# ============================================================


def serialize_interpretation(result: InterpretationResult) -> Dict[str, Any]:
    """Serialize an :class:`InterpretationResult` into a plain JSON-safe dict."""
    return {
        "tat_scores": [
            {
                "response_id": s.response_id,
                "scores": s.scores,
                "explanations": s.explanations,
                "mean_score": s.mean_score(),
            }
            for s in result.tat_scores
        ],
        "rorschach_scores": {
            "encoding": result.rorschach_scores.encoding,
            "cps": result.rorschach_scores.cps,
            "ars": result.rorschach_scores.ars,
            "irs": result.rorschach_scores.irs,
            "scs": result.rorschach_scores.scs,
            "explanations": result.rorschach_scores.explanations,
        },
        "sct_scores": {
            "domain_scores": result.sct_scores.domain_scores,
            "item_scores": result.sct_scores.item_scores,
            "explanations": result.sct_scores.explanations,
        },
        "aggregated_tat_scores": result.get_aggregated_tat_scores(),
    }


def deserialize_interpretation(payload: Dict[str, Any]) -> InterpretationResult:
    """Reconstruct an :class:`InterpretationResult` from JSON dict or full assessment output."""
    data = payload.get("interpretation", payload) if isinstance(payload, dict) else {}
    if not isinstance(data, dict):
        raise ValueError("Expected an interpretation dictionary.")

    tat_scores = [
        SCORSGScore(
            response_id=str(item.get("response_id", f"tat_{idx}")),
            scores={k: int(v) for k, v in (item.get("scores") or {}).items()},
            explanations={
                k: str(v) for k, v in (item.get("explanations") or {}).items()
            },
        )
        for idx, item in enumerate(data.get("tat_scores") or [], 1)
    ]

    ror_raw = data.get("rorschach_scores") or {}
    rorschach_scores = SRASScore(
        encoding={k: int(v) for k, v in (ror_raw.get("encoding") or {}).items()},
        cps=float(ror_raw.get("cps", 0.0)),
        ars=float(ror_raw.get("ars", 0.0)),
        irs=float(ror_raw.get("irs", 0.0)),
        scs=float(ror_raw.get("scs", 0.0)),
        explanations={
            k: str(v) for k, v in (ror_raw.get("explanations") or {}).items()
        },
    )

    sct_raw = data.get("sct_scores") or {}
    sct_scores = SCTScore(
        domain_scores={
            k: float(v) for k, v in (sct_raw.get("domain_scores") or {}).items()
        },
        item_scores={
            k: int(v) for k, v in (sct_raw.get("item_scores") or {}).items()
        },
        explanations={
            k: str(v) for k, v in (sct_raw.get("explanations") or {}).items()
        },
    )

    return InterpretationResult(
        tat_scores=tat_scores,
        rorschach_scores=rorschach_scores,
        sct_scores=sct_scores,
    )


def serialize_diagnosis(result: DiagnosisResult) -> Dict[str, Any]:
    """Serialize a :class:`DiagnosisResult` into a plain JSON-safe dict."""
    bf_out = None
    if result.big_five is not None:
        bf_out = {
            **result.big_five.to_dict(),
            "explanations": result.big_five.explanations,
        }

    mbti_out = None
    if result.mbti is not None:
        mbti_out = {
            "type": result.mbti.type_code,
            **asdict(result.mbti),
        }

    dep_out = None
    if result.depression is not None:
        dep_out = {
            **asdict(result.depression),
            "label": result.depression.label,
        }

    sui_out = None
    if result.suicide is not None:
        sui_out = {
            **asdict(result.suicide),
            "label": result.suicide.label,
        }

    return {
        "big_five": bf_out,
        "mbti": mbti_out,
        "depression": dep_out,
        "suicide": sui_out,
    }


# ============================================================
# Stage 2 & Stage 3 Standalone Runners
# ============================================================


def parse_responses_payload(
    payload: Dict[str, Any],
) -> Tuple[List[TATResponse], List[RorschachResponse], List[SCTResponse]]:
    """Extract typed TAT, Rorschach, and SCT response lists from a raw or assessment dict."""
    source = payload.get("responses", payload)
    tat = [
        TATResponse(
            image_id=str(item["image_id"]),
            narrative=str(item["narrative"]),
        )
        for item in (source.get("tat") or [])
    ]
    rorschach = [
        RorschachResponse(
            card_number=int(item["card_number"]),
            perception=str(item["perception"]),
            inquiry=item.get("inquiry"),
        )
        for item in (source.get("rorschach") or [])
    ]
    sct = [
        SCTResponse(
            stem_id=str(item["stem_id"]),
            stem=str(item["stem"]),
            completion=str(item["completion"]),
        )
        for item in (source.get("sct") or [])
    ]
    return tat, rorschach, sct


def run_interpretation(
    tat_responses: List[TATResponse],
    rorschach_responses: List[RorschachResponse],
    sct_responses: List[SCTResponse],
    llm: BaseLLM,
    *,
    prompt_mode: str = "cot",
    generation_config: Optional[GenerationConfig] = None,
) -> InterpretationResult:
    """Run Stage 2 interpretation using either CoT (``cot``) or direct JSON (``json``) mode."""
    if prompt_mode == "cot":
        job = _InterpJob(
            persona_key="subject",
            tat_responses=tat_responses,
            rorschach_responses=rorschach_responses,
            sct_responses=sct_responses,
        )
        batch_interp = BatchInterpreter(llm, config=generation_config)
        results = batch_interp.interpret_many([job])
        return results.get(
            "subject",
            InterpretationResult(
                tat_scores=[],
                rorschach_scores=SRASScore(),
                sct_scores=SCTScore(domain_scores={}, item_scores={}, explanations={}),
            ),
        )
    if prompt_mode == "json":
        interpreter = Interpreter(llm, generation_config=generation_config)
        return interpreter.interpret_all(
            tat_responses=tat_responses,
            rorschach_responses=rorschach_responses,
            sct_responses=sct_responses,
        )
    raise ValueError(f"Unknown prompt_mode {prompt_mode!r}. Expected 'cot' or 'json'.")


def run_diagnosis(
    interpretation: InterpretationResult,
    llm: BaseLLM,
    *,
    tasks: Optional[Sequence[str]] = None,
    prompt_mode: str = "cot",
    generation_config: Optional[GenerationConfig] = None,
) -> DiagnosisResult:
    """Run Stage 3 diagnosis using either CoT (``cot``) or direct JSON (``json``) mode."""
    selected_tasks = parse_task_list(tasks)

    if prompt_mode == "cot":
        jobs = [
            DiagJob(persona_key="subject", task=task, interpretation=interpretation)
            for task in selected_tasks
        ]
        batch_diag = BatchDiagnostician(llm, config=generation_config)
        outputs = batch_diag.diagnose_many(jobs)
        result = DiagnosisResult()
        for out in outputs:
            if out.task == "big_five" and isinstance(out.prediction, BigFivePrediction):
                result.big_five = out.prediction
            elif out.task == "mbti" and isinstance(out.prediction, MBTIPrediction):
                result.mbti = out.prediction
            elif out.task == "depression" and isinstance(
                out.prediction, DepressionPrediction
            ):
                result.depression = out.prediction
            elif out.task == "suicide" and isinstance(out.prediction, SuicidePrediction):
                result.suicide = out.prediction
        return result

    if prompt_mode == "json":
        diagnostician = Diagnostician(llm, generation_config=generation_config)
        return diagnostician.diagnose_all(interpretation, tasks=selected_tasks)

    raise ValueError(f"Unknown prompt_mode {prompt_mode!r}. Expected 'cot' or 'json'.")


# ============================================================
# Stimuli Inspection
# ============================================================


def inspect_stimuli(
    stimuli_type: str = "all",
    *,
    sample: bool = False,
    num_tat: int = 8,
    num_rorschach: int = 10,
    num_sct: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Return structured metadata (and optional sampled items) for GenPT stimuli."""
    out: Dict[str, Any] = {}

    if stimuli_type in ("tat", "all"):
        tat = TATStimuli(stimuli_dir=TAT_DIR)
        tat_info: Dict[str, Any] = {
            "total": len(tat),
            "by_category": {
                "interpersonal": len(tat.get_interpersonal()),
                "solitary": len(tat.get_solitary()),
                "environmental": len(tat.get_environmental()),
            },
            "valid": tat.validate(),
        }
        if sample:
            selected = tat.select_for_assessment(num_total=num_tat, seed=seed)
            tat_info["sample"] = [
                {
                    "id": img.id,
                    "category": img.category.value,
                    "path": str(img.path),
                }
                for img in selected
            ]
        out["tat"] = tat_info

    if stimuli_type in ("rorschach", "all"):
        ror = RorschachStimuli(stimuli_dir=RORSCHACH_DIR)
        ror_info: Dict[str, Any] = {
            "total": len(ror),
            "expected": ror.NUM_CARDS,
            "cards": [
                {
                    "card_number": c.card_number,
                    "roman_numeral": c.roman_numeral,
                    "variants": len(c.variants),
                }
                for c in ror
            ],
            "valid": all(ror.validate().values()),
        }
        if sample:
            selected = ror.select_variants(seed=seed)[:num_rorschach]
            ror_info["sample"] = [
                {
                    "card_number": c.card_number,
                    "roman_numeral": c.roman_numeral,
                    "path": str(c.path),
                }
                for c in selected
            ]
        out["rorschach"] = ror_info

    if stimuli_type in ("sct", "all"):
        sct = SCTStimuli(data_file=SCT_DATA_FILE)
        sct_info: Dict[str, Any] = {
            "total": len(sct),
            "by_domain": {d: len(sct.get_by_domain(d)) for d in sct.get_domains()},
            "valid": sct.validate(),
        }
        if sample:
            selected = sct.select_for_assessment(num_total=num_sct, seed=seed)
            sct_info["sample"] = [
                {
                    "id": s.id,
                    "domain": s.domain,
                    "stem": s.stem,
                }
                for s in selected
            ]
        out["sct"] = sct_info

    return out
