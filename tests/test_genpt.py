"""
Unit, CLI, and HTTP server tests for GenPT.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional, Union

import pytest
from fastapi.testclient import TestClient

from genpt.experiments.run_assessment import AssessmentConfig, run_single_assessment
from genpt.llm.base import BaseLLM, GenerationConfig, Message
from genpt.pipeline.batch_runner import (
    BatchDiagnostician,
    BatchInterpreter,
    DIAG_INSTRUCTIONS,
    DIAG_SYSTEM_BASE,
    DiagJob,
    _InterpJob,
    parse_big_five,
    parse_depression,
    parse_mbti,
    parse_scors_g,
    parse_sct_scores,
    parse_sras_encoding,
    parse_suicide,
)
from genpt.pipeline.diagnostician import Diagnostician
from genpt.pipeline.examinee import RorschachResponse, SCTResponse, TATResponse
from genpt.server import ServerSettings, create_app
from genpt.service import (
    BackendSettings,
    deserialize_interpretation,
    parse_task_list,
    resolve_characterrag_path,
    serialize_interpretation,
)


# ============================================================
# Mock LLM Clients
# ============================================================


class MockExamineeLLM(BaseLLM):
    """Deterministic multimodal stub for Stage 1 testing."""

    def __init__(self, model_name: str = "mock-vl") -> None:
        super().__init__(model_name)
        self.calls: List[str] = []

    def generate(
        self, messages: List[Message], config: Optional[GenerationConfig] = None
    ) -> str:
        self.calls.append("text")
        last = str(messages[-1].content)
        if "follow-up" in last.lower() or "more about" in last.lower():
            return "I focused on the balanced shape and warm symmetry in the center."
        return "keep working steadily toward my goals."

    def generate_with_image(
        self,
        messages: List[Message],
        image_path: Union[str, Path],
        config: Optional[GenerationConfig] = None,
    ) -> str:
        self.calls.append(f"image:{Path(image_path).name}")
        last = str(messages[-1].content).lower()
        if "inkblot" in last:
            return "Two butterflies moving in symmetry across a calm center."
        return (
            "Two colleagues pause beside a window, reflect on a difficult project, "
            "and agree on a calm plan to finish together."
        )


class MockInterpreterLLM(BaseLLM):
    """Deterministic text stub answering both CoT (<answer>) and JSON prompts."""

    def __init__(self, model_name: str = "mock-text") -> None:
        super().__init__(model_name)
        self.prompts: List[str] = []

    def generate(
        self, messages: List[Message], config: Optional[GenerationConfig] = None
    ) -> str:
        sys_text = str(messages[0].content) if messages else ""
        user_text = str(messages[-1].content) if messages else ""
        self.prompts.append(user_text)

        # Stage 3: Diagnostician (check first because DIAG prompts mention SCORS-G/SRAS/SCT)
        if "diagnostician" in sys_text.lower():
            if "<answer>" in user_text:
                if "Big Five" in user_text:
                    return "<analysis>Balanced profile with low distress.</analysis>\n<answer>O=4, C=4, E=3, A=4, N=2</answer>"
                if "MBTI" in user_text:
                    return "<analysis>Reflective, pattern-focused, empathetic, planned.</analysis>\n<answer>INFJ</answer>"
                if "depression" in user_text.lower():
                    return "<analysis>Stable mood and intact self-worth.</analysis>\n<answer>Depression=0</answer>"
                if "suicide" in user_text.lower():
                    return "<analysis>No morbid or self-harm indicators.</analysis>\n<answer>Suicide=0</answer>"

            if "Big Five" in user_text:
                return json.dumps(
                    {
                        "O": {"level": 4, "explanation": "Curious"},
                        "C": {"level": 4, "explanation": "Organized"},
                        "E": {"level": 3, "explanation": "Balanced"},
                        "A": {"level": 4, "explanation": "Warm"},
                        "N": {"level": 2, "explanation": "Calm"},
                    }
                )
            if "MBTI" in user_text:
                return json.dumps(
                    {
                        "EI": {"score": 0.8, "explanation": "Introverted"},
                        "SN": {"score": 0.7, "explanation": "Intuitive"},
                        "TF": {"score": 0.7, "explanation": "Feeling"},
                        "JP": {"score": 0.2, "explanation": "Judging"},
                    }
                )
            if "depression" in user_text.lower():
                return '{"level": 1, "confidence": 0.8, "explanation": "Mild situational stress"}'
            if "suicide" in user_text.lower():
                return '{"level": 0, "confidence": 0.9, "explanation": "No ideation indicators"}'

        # Stage 2: SCORS-G
        if "SCORS-G" in sys_text or "SCORS-G" in user_text:
            if "<answer>" in sys_text:
                return (
                    "<analysis>\n"
                    "COM: Differentiated characters -> 5\n"
                    "AFF: Cooperative tone -> 6\n"
                    "EIR: Mutual concern -> 5\n"
                    "EIM: Constructive norms -> 5\n"
                    "SC: Clear cause and effect -> 5\n"
                    "AGG: Calm resolution -> 5\n"
                    "SE: Steady confidence -> 5\n"
                    "ICS: Stable roles -> 5\n"
                    "</analysis>\n"
                    "<answer>\n"
                    '{"COM": 5, "AFF": 6, "EIR": 5, "EIM": 5, "SC": 5, "AGG": 5, "SE": 5, "ICS": 5}\n'
                    "</answer>"
                )
            return json.dumps(
                {
                    dim: {"score": 5, "explanation": f"Evidence for {dim}"}
                    for dim in ["COM", "AFF", "EIR", "EIM", "SC", "AGG", "SE", "ICS"]
                }
            )

        # Stage 2: SRAS
        if "SRAS" in sys_text or "SRAS" in user_text:
            payload = (
                '{"P": 2, "FQo": 3, "FQu": 1, "FQ-": 0, "WSumCog": 0, '
                '"FC": 2, "CF": 0, "C": 0, "C\'": 0, "Y": 0, "V": 0, "T": 0, '
                '"M": 2, "FM": 1, "m": 0, "COP": 1, "AG": 0, "MOR": 0, '
                '"AGC": 0, "AGM": 0, "H": 2, "M-": 0}'
            )
            if "<answer>" in sys_text:
                return f"<analysis>Ordinary form and cooperative movement.</analysis>\n<answer>{payload}</answer>"
            return payload

        # Stage 2: SCT
        if "Sentence Completion" in sys_text or "sentence completion" in user_text.lower():
            if "<answer>" in sys_text:
                import re

                ids = re.findall(r"\[([0-9]+\.[0-9]+_[0-9]+)\]", user_text)
                scores = {sid: 2 for sid in ids}
                lines = "\n".join(f"[{sid}] Constructive tone -> 2" for sid in ids)
                return f"<analysis>\n{lines}\n</analysis>\n<answer>{json.dumps(scores)}</answer>"
            return '{"score": 2, "explanation": "Constructive completion"}'

        return "{}"

    def generate_with_image(
        self,
        messages: List[Message],
        image_path: Union[str, Path],
        config: Optional[GenerationConfig] = None,
    ) -> str:
        return self.generate(messages, config)


# ============================================================
# 1. Prompt Cleanliness and Parser Tests
# ============================================================


def test_prompts_are_clean_and_leak_free():
    from genpt.service import list_characterrag_personas

    assert set(DIAG_INSTRUCTIONS.keys()) == {"big_five", "mbti", "depression", "suicide"}
    assert "O=<1-5>" in DIAG_INSTRUCTIONS["big_five"]
    assert "<answer>XXXX</answer>" in DIAG_INSTRUCTIONS["mbti"]
    assert "Depression=<0-3>" in DIAG_INSTRUCTIONS["depression"]
    assert "Suicide=<0-3>" in DIAG_INSTRUCTIONS["suicide"]

    all_prompt_text = (DIAG_SYSTEM_BASE + "\n" + "\n".join(DIAG_INSTRUCTIONS.values())).lower()
    for persona in list_characterrag_personas():
        assert persona["name"].lower() not in all_prompt_text
        assert persona["key"].lower() not in all_prompt_text


def test_diagnostician_depression_uses_0_to_3_scale_and_clamps():
    class OutOfRangeLLM(BaseLLM):
        def generate(self, messages, config=None):
            self.last_prompt = str(messages[-1].content)
            return '{"level": 9, "confidence": 1.5, "explanation": "clamped"}'

        def generate_with_image(self, messages, image_path, config=None):
            return self.generate(messages, config)

    llm = OutOfRangeLLM("stub")
    diag = Diagnostician(llm)
    interp = deserialize_interpretation({})
    pred = diag.predict_depression(interp)

    assert "<0-3>" in llm.last_prompt
    assert "<0-4>" not in llm.last_prompt
    assert pred.level == 3
    assert pred.confidence == 1.0
    assert pred.label == "Severe"


def test_batch_parsers():
    scores, expls = parse_scors_g(
        "<analysis>\nCOM: rich detail -> 6\n</analysis>\n"
        '<answer>{"COM": 6, "AFF": 9, "EIR": 0, "EIM": 4, "SC": 5, "AGG": 4, "SE": 5, "ICS": 4}</answer>'
    )
    assert scores["COM"] == 6
    assert scores["AFF"] == 7  # clamped
    assert scores["EIR"] == 1  # clamped
    assert "rich detail" in expls["COM"]

    enc = parse_sras_encoding('<answer>{"P": 2, "FQo": 4, "M": 1}</answer>')
    assert enc == {"P": 2, "FQo": 4, "M": 1}

    sct = parse_sct_scores('<answer>{"1.1_01": 1, "1.1_02": 9}</answer>', ["1.1_01", "1.1_02", "1.1_03"])
    assert sct == {"1.1_01": 1, "1.1_02": 6, "1.1_03": 3}

    bf, _ = parse_big_five("<analysis>ok</analysis><answer>O=5, C=2, E=4, A=3, N=1</answer>")
    assert bf.to_dict() == {"O": 5, "C": 2, "E": 4, "A": 3, "N": 1}

    mbti, _ = parse_mbti("<analysis>ok</analysis><answer>INTP</answer>")
    assert mbti.type_code == "INTP"

    dep, _ = parse_depression("<analysis>ok</analysis><answer>Depression=2</answer>")
    assert dep.level == 2

    sui, _ = parse_suicide("<analysis>ok</analysis><answer>Suicide=1</answer>")
    assert sui.level == 1


# ============================================================
# 2. Service Layer & Full Pipeline Tests
# ============================================================


def test_parse_task_list_and_backend_settings():
    assert parse_task_list("all") == ["big_five", "mbti", "depression", "suicide"]
    assert parse_task_list("personality") == ["big_five", "mbti"]
    assert parse_task_list("mental_health,big_five") == ["depression", "suicide", "big_five"]
    with pytest.raises(ValueError):
        parse_task_list("unknown_task")

    # Single-endpoint API mode reuses examinee_model for interpreter when interpreter_model is unset
    bs = BackendSettings(
        examinee_model="gpt-4o",
        api_base="https://api.example.com/v1",
        api_key="sk-secret",
        use_api=True,
    )
    assert bs.to_examinee_model_config().model_name == "gpt-4o"
    assert bs.to_interpreter_model_config().model_name == "gpt-4o"
    assert bs.to_interpreter_model_config().api_base == "https://api.example.com/v1"


def test_full_assessment_custom_persona_and_redaction(tmp_path: Path):
    out_file = tmp_path / "morgan.json"
    cfg = AssessmentConfig(
        source_type="custom",
        persona_name="Morgan",
        persona_prompt="You are Morgan, a calm archivist.",
        num_tat_images=1,
        num_rorschach_cards=1,
        num_sct_stems=2,
        include_rorschach_inquiry=True,
        tasks=["big_five", "mbti"],
        prompt_mode="cot",
        api_key="super-secret-key",
        output_dir=None,
        output_file=str(out_file),
    )

    ex_llm = MockExamineeLLM()
    it_llm = MockInterpreterLLM()
    res = run_single_assessment(cfg, examinee_model=ex_llm, interpreter_model=it_llm)

    assert res.persona_name == "Morgan"
    assert len(res.tat_responses) == 1
    assert len(res.rorschach_responses) == 1
    assert len(res.sct_responses) == 2
    assert res.diagnosis["big_five"]["O"] == 4
    assert res.diagnosis["mbti"]["type"] == "INFJ"
    assert res.diagnosis["depression"] is None
    assert res.diagnosis["suicide"] is None

    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["config"]["api_key"] == "***"
    assert saved["diagnosis"]["mbti"]["type"] == "INFJ"


def test_full_assessment_characterrag_key_and_json_mode():
    resolved = resolve_characterrag_path("anya_forger")
    assert resolved.is_dir()

    cfg = AssessmentConfig(
        source_type="characterrag",
        character_path="anya_forger",
        num_tat_images=1,
        num_rorschach_cards=1,
        num_sct_stems=2,
        include_rorschach_inquiry=False,
        tasks=["depression", "suicide"],
        prompt_mode="json",
        output_dir=None,
    )
    res = run_single_assessment(
        cfg,
        examinee_model=MockExamineeLLM(),
        interpreter_model=MockInterpreterLLM(),
    )
    assert res.diagnosis["big_five"] is None
    assert res.diagnosis["depression"]["level"] == 1
    assert res.diagnosis["depression"]["label"] == "Mild"
    assert res.diagnosis["suicide"]["level"] == 0
    assert res.diagnosis["suicide"]["label"] == "None"


def test_batch_interpreter_and_diagnostician_fallback_with_plain_base_llm():
    llm = MockInterpreterLLM()
    bi = BatchInterpreter(llm)
    job = _InterpJob(
        persona_key="p1",
        tat_responses=[TATResponse(image_id="inter_01", narrative="A calm meeting.")],
        rorschach_responses=[RorschachResponse(card_number=1, perception="Butterflies.")],
        sct_responses=[SCTResponse(stem_id="1.1_01", stem="母亲……", completion="很温和。")],
    )
    interps = bi.interpret_many([job])
    assert "p1" in interps
    serialized = serialize_interpretation(interps["p1"])
    assert serialized["aggregated_tat_scores"]["AFF"] == 6.0

    bd = BatchDiagnostician(llm)
    outs = bd.diagnose_many([DiagJob(persona_key="p1", task="mbti", interpretation=interps["p1"])])
    assert len(outs) == 1
    assert outs[0].prediction.type_code == "INFJ"


# ============================================================
# 3. CLI Tests
# ============================================================


def test_cli_stimuli_and_personas(capsys):
    from genpt.__main__ import main

    main(["stimuli", "--type", "all", "--sample", "--num-tat", "2", "--num-rorschach", "2", "--num-sct", "5", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert len(out["tat"]["sample"]) == 2
    assert len(out["rorschach"]["sample"]) == 2
    assert len(out["sct"]["sample"]) == 5

    main(["personas", "--json"])
    personas = json.loads(capsys.readouterr().out)
    assert personas["count"] >= 1
    assert any(p["key"] == "anya_forger" for p in personas["personas"])


def test_cli_interpret_and_diagnose(tmp_path: Path, monkeypatch, capsys):
    from genpt import service
    from genpt.__main__ import main

    mock_it = MockInterpreterLLM()
    monkeypatch.setattr(
        service,
        "build_clients",
        lambda backend, need_examinee=True, need_interpreter=True: (
            MockExamineeLLM() if need_examinee else None,
            mock_it if need_interpreter else None,
        ),
    )

    resp_file = tmp_path / "responses.json"
    resp_file.write_text(
        json.dumps(
            {
                "tat": [{"image_id": "inter_01", "narrative": "Two friends talk."}],
                "rorschach": [{"card_number": 1, "perception": "Two butterflies."}],
                "sct": [{"stem_id": "1.1_01", "stem": "母亲……", "completion": "关心我。"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    interp_file = tmp_path / "interp.json"
    main(["interpret", "--input", str(resp_file), "--output", str(interp_file), "--json"])
    interp_out = json.loads(capsys.readouterr().out)
    assert "interpretation" in interp_out
    assert interp_file.exists()

    diag_file = tmp_path / "diag.json"
    main(["diagnose", "--input", str(interp_file), "--tasks", "big_five,depression", "--output", str(diag_file), "--json"])
    diag_out = json.loads(capsys.readouterr().out)
    assert diag_out["diagnosis"]["big_five"]["O"] == 4
    assert diag_out["diagnosis"]["depression"]["level"] == 0
    assert diag_out["diagnosis"]["mbti"] is None


# ============================================================
# 4. FastAPI Server Tests
# ============================================================


def _mock_factory(backend: BackendSettings, need_ex: bool, need_it: bool):
    return (
        MockExamineeLLM() if need_ex else None,
        MockInterpreterLLM() if need_it else None,
    )


def test_server_endpoints_and_async_jobs(tmp_path: Path):
    settings = ServerSettings(
        backend=BackendSettings(api_base="http://mock/v1", use_api=True),
        results_dir=tmp_path,
    )
    app = create_app(settings=settings, client_factory=_mock_factory)
    client = TestClient(app)

    # Health
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["stimuli_ready"] is True

    # Stimuli & Personas
    r = client.get("/v1/stimuli", params={"type": "all", "sample": True, "num_tat": 2, "num_rorschach": 2, "num_sct": 4})
    assert r.status_code == 200
    assert len(r.json()["tat"]["sample"]) == 2

    r = client.get("/v1/personas")
    assert r.status_code == 200
    assert r.json()["count"] >= 1

    # Validation error
    r = client.post("/v1/assess", json={"source": "custom"})
    assert r.status_code == 400

    # Sync assess
    r = client.post(
        "/v1/assess",
        json={
            "source": "custom",
            "persona_name": "Alex",
            "persona_prompt": "You are Alex, an analytical engineer.",
            "tasks": ["big_five", "mbti"],
            "num_tat": 1,
            "num_rorschach": 1,
            "num_sct": 2,
            "include_rorschach_inquiry": False,
        },
    )
    assert r.status_code == 200
    assess_data = r.json()
    assert assess_data["persona_name"] == "Alex"
    assert assess_data["diagnosis"]["mbti"]["type"] == "INFJ"

    # Interpret + Diagnose
    r = client.post(
        "/v1/interpret",
        json={
            "tat": [{"image_id": "inter_01", "narrative": "A calm park scene."}],
            "rorschach": [{"card_number": 1, "perception": "Two birds."}],
            "sct": [{"stem_id": "1.1_01", "stem": "母亲……", "completion": "很支持我。"}],
        },
    )
    assert r.status_code == 200
    interp_data = r.json()["interpretation"]

    r = client.post(
        "/v1/diagnose",
        json={"interpretation": interp_data, "tasks": ["depression", "suicide"]},
    )
    assert r.status_code == 200
    assert r.json()["diagnosis"]["depression"]["level"] == 0
    assert r.json()["diagnosis"]["suicide"]["level"] == 0

    # Async job
    r = client.post(
        "/v1/jobs/assess",
        json={
            "source": "characterrag",
            "character": "anya_forger",
            "tasks": ["big_five"],
            "num_tat": 1,
            "num_rorschach": 1,
            "num_sct": 2,
            "include_rorschach_inquiry": False,
        },
    )
    assert r.status_code == 202
    job_id = r.json()["job_id"]

    deadline = time.time() + 10
    state = None
    while time.time() < deadline:
        poll = client.get(f"/v1/jobs/{job_id}")
        assert poll.status_code == 200
        state = poll.json()
        if state["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert state is not None
    assert state["status"] == "completed"
    assert state["result"]["diagnosis"]["big_five"]["O"] == 4

    jobs_list = client.get("/v1/jobs").json()
    assert jobs_list["count"] == 1


def test_server_bearer_auth():
    settings = ServerSettings(
        backend=BackendSettings(api_base="http://mock/v1", use_api=True),
        server_api_key="top-secret",
    )
    app = create_app(settings=settings, client_factory=_mock_factory)
    client = TestClient(app)

    # /health stays open
    assert client.get("/health").status_code == 200
    # /v1/* rejects missing or wrong token
    assert client.get("/v1/personas").status_code == 401
    assert (
        client.get("/v1/personas", headers={"Authorization": "Bearer wrong"}).status_code
        == 401
    )
    # Valid token succeeds
    assert (
        client.get(
            "/v1/personas", headers={"Authorization": "Bearer top-secret"}
        ).status_code
        == 200
    )
