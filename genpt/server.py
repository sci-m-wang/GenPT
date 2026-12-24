"""
GenPT HTTP API Server

Deployable FastAPI service exposing the GenPT projective psychological
assessment pipeline over HTTP.

Start via CLI::

    genpt serve --host 0.0.0.0 --port 8000 --api-base http://127.0.0.1:8001/v1

Or directly with uvicorn::

    uvicorn genpt.server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import hmac
import logging
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import __version__
from .experiments.run_assessment import AssessmentConfig, run_single_assessment
from .llm.base import BaseLLM
from .pipeline.examinee import RorschachResponse, SCTResponse, TATResponse
from .service import (
    BackendSettings,
    build_clients,
    deserialize_interpretation,
    inspect_stimuli,
    list_characterrag_personas,
    parse_task_list,
    run_diagnosis,
    run_interpretation,
    serialize_diagnosis,
    serialize_interpretation,
)

logger = logging.getLogger("genpt.server")

ClientFactory = Callable[
    [BackendSettings, bool, bool], Tuple[Optional[BaseLLM], Optional[BaseLLM]]
]


def _default_client_factory(
    backend: BackendSettings,
    need_examinee: bool,
    need_interpreter: bool,
) -> Tuple[Optional[BaseLLM], Optional[BaseLLM]]:
    return build_clients(
        backend,
        need_examinee=need_examinee,
        need_interpreter=need_interpreter,
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ============================================================
# Server Configuration
# ============================================================


@dataclass
class ServerSettings:
    """Runtime settings for the GenPT HTTP service."""

    backend: BackendSettings = field(default_factory=BackendSettings.from_env)
    results_dir: Optional[Path] = None
    server_api_key: Optional[str] = None
    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    max_workers: int = 2
    max_jobs_retained: int = 200

    @classmethod
    def from_env(cls) -> "ServerSettings":
        results_env = os.environ.get("GENPT_RESULTS_DIR")
        cors_env = os.environ.get("GENPT_CORS_ORIGINS", "*")
        origins = [o.strip() for o in cors_env.split(",") if o.strip()] or ["*"]
        workers_env = os.environ.get("GENPT_MAX_WORKERS", "2")
        try:
            max_workers = max(1, int(workers_env))
        except ValueError:
            max_workers = 2
        return cls(
            backend=BackendSettings.from_env(),
            results_dir=Path(results_env) if results_env else None,
            server_api_key=os.environ.get("GENPT_SERVER_API_KEY") or None,
            cors_origins=origins,
            max_workers=max_workers,
        )


# ============================================================
# Request / Response Schemas
# ============================================================


class LLMOverride(BaseModel):
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    examinee_model: Optional[str] = None
    interpreter_model: Optional[str] = None
    interpreter_api_base: Optional[str] = None
    interpreter_api_key: Optional[str] = None
    enable_thinking: Optional[bool] = None

    def to_backend_settings(self) -> BackendSettings:
        has_api = bool(
            self.api_base
            or self.api_key
            or self.interpreter_api_base
            or self.interpreter_api_key
        )
        return BackendSettings(
            examinee_model=self.examinee_model,
            api_base=self.api_base,
            api_key=self.api_key,
            interpreter_model=self.interpreter_model,
            interpreter_api_base=self.interpreter_api_base,
            interpreter_api_key=self.interpreter_api_key,
            use_api=True if has_api else None,
            enable_thinking=self.enable_thinking,
        )


class AssessRequest(BaseModel):
    source: Literal["custom", "characterrag", "annaagent"] = "custom"
    persona_name: Optional[str] = None
    persona_prompt: Optional[str] = None
    character: Optional[str] = Field(
        default=None,
        description="CharacterRAG persona key (e.g. 'anya_forger') or profile path.",
    )
    character_id: Optional[str] = Field(
        default=None,
        description="Character ID when source is 'annaagent'.",
    )
    tasks: List[str] = Field(
        default_factory=lambda: ["big_five", "mbti", "depression", "suicide"],
    )
    num_tat: int = Field(default=8, ge=0, le=28)
    num_rorschach: int = Field(default=10, ge=0, le=10)
    num_sct: int = Field(default=20, ge=0, le=97)
    include_rorschach_inquiry: bool = True
    condition: Literal["baseline", "sdb_job", "sdb_clinical"] = "baseline"
    prompt_mode: Literal["cot", "json"] = "cot"
    seed: int = 42
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=1024, ge=64, le=16384)
    include_responses: bool = True
    llm: Optional[LLMOverride] = None


class TATItem(BaseModel):
    image_id: str
    narrative: str


class RorschachItem(BaseModel):
    card_number: int = Field(ge=1, le=10)
    perception: str
    inquiry: Optional[str] = None


class SCTItem(BaseModel):
    stem_id: str
    stem: str
    completion: str


class InterpretRequest(BaseModel):
    tat: List[TATItem] = Field(default_factory=list)
    rorschach: List[RorschachItem] = Field(default_factory=list)
    sct: List[SCTItem] = Field(default_factory=list)
    prompt_mode: Literal["cot", "json"] = "cot"
    llm: Optional[LLMOverride] = None


class DiagnoseRequest(BaseModel):
    interpretation: Dict[str, Any]
    tasks: List[str] = Field(
        default_factory=lambda: ["big_five", "mbti", "depression", "suicide"],
    )
    prompt_mode: Literal["cot", "json"] = "cot"
    llm: Optional[LLMOverride] = None


# ============================================================
# Background Job Store
# ============================================================


class _JobStore:
    def __init__(self, max_workers: int = 2, max_retained: int = 200) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []
        self._max_retained = max_retained
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="genpt-job"
        )

    def submit(
        self,
        persona_label: str,
        fn: Callable[[], Dict[str, Any]],
    ) -> Dict[str, Any]:
        job_id = uuid.uuid4().hex
        record: Dict[str, Any] = {
            "job_id": job_id,
            "status": "pending",
            "persona": persona_label,
            "created_at": _utc_now(),
            "started_at": None,
            "completed_at": None,
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = record
            self._order.append(job_id)
            while len(self._order) > self._max_retained:
                oldest = self._order.pop(0)
                self._jobs.pop(oldest, None)

        def _runner() -> None:
            with self._lock:
                if job_id in self._jobs:
                    self._jobs[job_id]["status"] = "running"
                    self._jobs[job_id]["started_at"] = _utc_now()
            try:
                output = fn()
            except Exception as exc:  # pragma: no cover - verified via error test
                logger.exception("Assessment job %s failed", job_id)
                with self._lock:
                    if job_id in self._jobs:
                        self._jobs[job_id]["status"] = "failed"
                        self._jobs[job_id]["error"] = str(exc)
                        self._jobs[job_id]["completed_at"] = _utc_now()
                return
            with self._lock:
                if job_id in self._jobs:
                    self._jobs[job_id]["status"] = "completed"
                    self._jobs[job_id]["result"] = output
                    self._jobs[job_id]["completed_at"] = _utc_now()

        self._executor.submit(_runner)
        return dict(record)

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._jobs.get(job_id)
            return dict(rec) if rec is not None else None

    def list_summary(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "job_id": self._jobs[jid]["job_id"],
                    "status": self._jobs[jid]["status"],
                    "persona": self._jobs[jid]["persona"],
                    "created_at": self._jobs[jid]["created_at"],
                    "started_at": self._jobs[jid]["started_at"],
                    "completed_at": self._jobs[jid]["completed_at"],
                    "error": self._jobs[jid]["error"],
                }
                for jid in reversed(self._order)
                if jid in self._jobs
            ]


# ============================================================
# FastAPI App Factory
# ============================================================


def create_app(
    settings: Optional[ServerSettings] = None,
    client_factory: Optional[ClientFactory] = None,
) -> FastAPI:
    """Create a configured GenPT FastAPI application."""
    cfg = settings or ServerSettings.from_env()
    factory = client_factory or _default_client_factory
    job_store = _JobStore(
        max_workers=cfg.max_workers, max_retained=cfg.max_jobs_retained
    )

    app = FastAPI(
        title="GenPT Assessment Server",
        version=__version__,
        description=(
            "HTTP API for Generative Projective Testing (TAT, Rorschach, SCT) "
            "with SCORS-G, SRAS, and SCT scoring plus personality and mental-health diagnosis."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _require_auth(authorization: Optional[str] = Header(default=None)) -> None:
        if not cfg.server_api_key:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid Bearer token.",
            )
        token = authorization[len("Bearer ") :].strip()
        if not hmac.compare_digest(token, cfg.server_api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key.",
            )

    def _merge_backend(override: Optional[LLMOverride]) -> BackendSettings:
        if override is None:
            return cfg.backend
        return cfg.backend.merge(override.to_backend_settings())

    def _validate_assess_request(req: AssessRequest) -> List[str]:
        try:
            tasks = parse_task_list(req.tasks)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if req.source == "custom" and not (req.persona_prompt and req.persona_prompt.strip()):
            raise HTTPException(
                status_code=400,
                detail="persona_prompt is required when source='custom'.",
            )
        if req.source == "characterrag" and not req.character:
            raise HTTPException(
                status_code=400,
                detail="character is required when source='characterrag'.",
            )
        if req.source == "annaagent" and (not req.character or not req.character_id):
            raise HTTPException(
                status_code=400,
                detail="Both character (path) and character_id are required when source='annaagent'.",
            )
        return tasks

    def _execute_assess(req: AssessRequest, tasks: List[str]) -> Dict[str, Any]:
        backend = _merge_backend(req.llm)
        ex_llm, it_llm = factory(backend, True, True)
        ex_cfg = backend.to_examinee_model_config()
        it_cfg = backend.to_interpreter_model_config()

        assess_cfg = AssessmentConfig(
            source_type=req.source,
            character_path=req.character or "",
            character_id=req.character_id,
            persona_name=req.persona_name,
            persona_prompt=req.persona_prompt,
            num_tat_images=req.num_tat,
            num_rorschach_cards=req.num_rorschach,
            num_sct_stems=req.num_sct,
            include_rorschach_inquiry=req.include_rorschach_inquiry,
            condition=req.condition,
            tasks=tasks,
            prompt_mode=req.prompt_mode,
            seed=req.seed,
            model_name=ex_cfg.model_name,
            use_api=bool(ex_cfg.api_base or ex_cfg.api_key),
            api_base=ex_cfg.api_base,
            api_key=ex_cfg.api_key,
            interpreter_model=it_cfg.model_name,
            interpreter_api_base=it_cfg.api_base,
            interpreter_api_key=it_cfg.api_key,
            enable_thinking=it_cfg.enable_thinking,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            output_dir=str(cfg.results_dir) if cfg.results_dir else None,
            save_raw_responses=req.include_responses,
        )
        result = run_single_assessment(
            assess_cfg,
            examinee_model=ex_llm,
            interpreter_model=it_llm,
            diagnostician_model=it_llm,
        )
        return result.to_dict(include_responses=req.include_responses)

    # ---- Routes ----

    @app.get("/health")
    def health() -> Dict[str, Any]:
        stimuli_meta = inspect_stimuli("all", sample=False)
        stimuli_ok = (
            all(stimuli_meta["tat"]["valid"].values())
            and bool(stimuli_meta["rorschach"]["valid"])
            and all(stimuli_meta["sct"]["valid"].values())
        )
        return {
            "status": "ok",
            "version": __version__,
            "stimuli_ready": stimuli_ok,
            "backend": cfg.backend.summary(),
        }

    @app.get("/v1/stimuli", dependencies=[Depends(_require_auth)])
    def get_stimuli(
        type: Literal["all", "tat", "rorschach", "sct"] = Query(default="all"),
        sample: bool = Query(default=False),
        num_tat: int = Query(default=8, ge=0, le=28),
        num_rorschach: int = Query(default=10, ge=0, le=10),
        num_sct: int = Query(default=20, ge=0, le=97),
        seed: int = Query(default=42),
    ) -> Dict[str, Any]:
        return inspect_stimuli(
            type,
            sample=sample,
            num_tat=num_tat,
            num_rorschach=num_rorschach,
            num_sct=num_sct,
            seed=seed,
        )

    @app.get("/v1/personas", dependencies=[Depends(_require_auth)])
    def get_personas() -> Dict[str, Any]:
        personas = list_characterrag_personas()
        return {"count": len(personas), "personas": personas}

    @app.post("/v1/assess", dependencies=[Depends(_require_auth)])
    def assess(req: AssessRequest) -> Dict[str, Any]:
        tasks = _validate_assess_request(req)
        try:
            return _execute_assess(req, tasks)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/interpret", dependencies=[Depends(_require_auth)])
    def interpret(req: InterpretRequest) -> Dict[str, Any]:
        if not (req.tat or req.rorschach or req.sct):
            raise HTTPException(
                status_code=400,
                detail="Provide at least one TAT, Rorschach, or SCT response.",
            )
        backend = _merge_backend(req.llm)
        _, it_llm = factory(backend, False, True)
        assert it_llm is not None

        tat_objs = [TATResponse(image_id=x.image_id, narrative=x.narrative) for x in req.tat]
        ror_objs = [
            RorschachResponse(
                card_number=x.card_number,
                perception=x.perception,
                inquiry=x.inquiry,
            )
            for x in req.rorschach
        ]
        sct_objs = [
            SCTResponse(stem_id=x.stem_id, stem=x.stem, completion=x.completion)
            for x in req.sct
        ]

        result = run_interpretation(
            tat_responses=tat_objs,
            rorschach_responses=ror_objs,
            sct_responses=sct_objs,
            llm=it_llm,
            prompt_mode=req.prompt_mode,
        )
        return {"interpretation": serialize_interpretation(result)}

    @app.post("/v1/diagnose", dependencies=[Depends(_require_auth)])
    def diagnose(req: DiagnoseRequest) -> Dict[str, Any]:
        try:
            tasks = parse_task_list(req.tasks)
            interp_obj = deserialize_interpretation(req.interpretation)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        backend = _merge_backend(req.llm)
        _, it_llm = factory(backend, False, True)
        assert it_llm is not None

        result = run_diagnosis(
            interpretation=interp_obj,
            llm=it_llm,
            tasks=tasks,
            prompt_mode=req.prompt_mode,
        )
        return {"diagnosis": serialize_diagnosis(result)}

    @app.post(
        "/v1/jobs/assess",
        status_code=status.HTTP_202_ACCEPTED,
        dependencies=[Depends(_require_auth)],
    )
    def submit_assess_job(req: AssessRequest) -> Dict[str, Any]:
        tasks = _validate_assess_request(req)
        label = req.persona_name or req.character or req.source
        return job_store.submit(label, lambda: _execute_assess(req, tasks))

    @app.get("/v1/jobs", dependencies=[Depends(_require_auth)])
    def list_jobs() -> Dict[str, Any]:
        jobs = job_store.list_summary()
        return {"count": len(jobs), "jobs": jobs}

    @app.get("/v1/jobs/{job_id}", dependencies=[Depends(_require_auth)])
    def get_job(job_id: str) -> Dict[str, Any]:
        rec = job_store.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found.")
        return rec

    return app


app = create_app()
