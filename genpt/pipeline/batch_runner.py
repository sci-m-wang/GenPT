"""
Batched Pipeline for GenPT Interpretation and Diagnosis
=======================================================

Provides batched Stage 2 (Interpreter) and Stage 3 (Diagnostician) execution
with structured reasoning prompts (``<analysis>`` followed by ``<answer>``).

Works with vLLM batch clients (:class:`~genpt.llm.vllm_client.VLLMTextClient`,
:class:`~genpt.llm.vllm_client.APIPoolTextClient`) as well as any standard
:class:`~genpt.llm.base.BaseLLM` implementation.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..config import (
    SCORS_G_DIMENSIONS,
    SCT_SUBCONSTRUCT_TO_DOMAIN,
)
from ..llm.base import BaseLLM, GenerationConfig, Message
from .diagnostician import (
    BigFivePrediction,
    DepressionPrediction,
    MBTIPrediction,
    SuicidePrediction,
)
from .examinee import RorschachResponse, SCTResponse, TATResponse
from .interpreter import InterpretationResult, SCORSGScore, SCTScore, SRASScore

logger = logging.getLogger("genpt.pipeline.batch")


# ============================================================
# Stage 2: Interpreter Prompt Templates
# ============================================================

SCORS_G_SYSTEM = """You are a clinical psychologist certified in the SCORS-G (Social Cognition and Object Relations Scale - Global Rating Method) coding system.

You will read a single TAT narrative and assess it on all 8 SCORS-G dimensions.
Each dimension is rated on a 1-7 scale where 1 is the most pathological end
and 7 is the healthiest end. Use integer scores and anchor every score in
at least one concrete piece of textual evidence from the narrative.

Dimensions (use these exact 3-letter codes in your output):
  COM - Complexity of Representations of People
  AFF - Affective Quality of Representations
  EIR - Emotional Investment in Relationships
  EIM - Emotional Investment in Values & Moral Standards
  SC  - Understanding of Social Causality
  AGG - Experience & Management of Aggressive Impulses
  SE  - Self-Esteem
  ICS - Identity & Coherence of Self

Anchors (abbreviated):
  1-2: severely impaired / gross distortions / no mentalisation
  3  : boundary / simplistic / concrete
  4  : adequate but limited
  5  : clear strengths
  6-7: rich, nuanced, well-integrated

Procedure:
  1. Read the narrative in full.
  2. For each dimension, identify the evidence, then assign the integer
     score that matches the SCORS-G anchors.
  3. When evidence is absent for a dimension, default to 4 (neutral) and say so.
  4. Differentiate the dimensions based on actual textual evidence rather than
     assigning uniform scores.

Output format (no extra prose outside the tags):
<analysis>
COM: <1-3 sentences of evidence -> score>
AFF: ...
EIR: ...
EIM: ...
SC : ...
AGG: ...
SE : ...
ICS: ...
</analysis>
<answer>
{"COM": <int>, "AFF": <int>, "EIR": <int>, "EIM": <int>, "SC": <int>, "AGG": <int>, "SE": <int>, "ICS": <int>}
</answer>"""


SCORS_G_USER_TMPL = """TAT Card: {image_id}

Narrative:
\"\"\"
{narrative}
\"\"\"

Produce the SCORS-G coding now."""


SRAS_SYSTEM = """You are an expert Rorschach coder. You will encode a set of Rorschach card responses into the Simplified Rorschach Analysis System (SRAS) variables.

Rules:
  * Count only features that are clearly present in the text. When in doubt, do not code the variable.
  * Produce integer counts (0 if absent).
  * Review each response once, then aggregate counts across all responses.

Variables to count (use exactly these keys):
  P, FQo, FQu, FQ-, WSumCog,
  FC, CF, C, C', Y, V, T,
  M, FM, m,
  COP, AG, MOR, AGC, AGM,
  H, M-

Output format (strict):
<analysis>
<1-2 short paragraphs summarising what drove the counts, citing specific cards>
</analysis>
<answer>
{"P": n, "FQo": n, "FQu": n, "FQ-": n, "WSumCog": n, "FC": n, "CF": n, "C": n, "C'": n, "Y": n, "V": n, "T": n, "M": n, "FM": n, "m": n, "COP": n, "AG": n, "MOR": n, "AGC": n, "AGM": n, "H": n, "M-": n}
</answer>"""


SRAS_USER_TMPL = """Rorschach responses from one examinee:

{cards_block}

Provide SRAS encoding now."""


SCT_SYSTEM = """You are a clinical psychologist scoring Sentence Completion Test (SCT) items on a 0-6 scale:

  0-1: very positive / well-adjusted / resilient
  2  : mildly positive
  3  : neutral / conventional
  4  : mildly conflicted
  5  : clearly conflicted
  6  : severely conflicted / maladaptive

Score only from the stem and the examinee's completion. Do not extrapolate beyond what is supported by the text.

Output format (strict, one answer per stem):
<analysis>
[<stem_id>] <brief evidence -> score>
...
</analysis>
<answer>
{"<stem_id_1>": <0-6>, "<stem_id_2>": <0-6>, ...}
</answer>"""


SCT_USER_TMPL = """Score every SCT item below. Use the stem id as the JSON key.

{items_block}"""


# ============================================================
# Stage 3: Diagnostician Prompt Templates
# ============================================================

DIAG_SYSTEM_BASE = """You are a clinical psychologist serving as the diagnostician in a multi-stage projective psychological assessment.

You will receive structured interpretation scores produced from three projective tests (TAT via SCORS-G, Rorschach via SRAS, and SCT via domain scores) together with brief rationales. Integrate these indicators into a final psychological prediction.

Guidelines:
  * Consider TAT, Rorschach, and SCT together and look for convergent evidence across instruments.
  * SCORS-G (1-7, higher = healthier): AFF, EIR, and SE reflect mood, relational valence, and self-regard. COM and SC reflect cognitive complexity and social causality. EIM reflects internalized standards. AGG reflects aggression management. ICS reflects identity coherence.
  * SRAS: CPS reflects cognitive processing fidelity, ARS reflects affective modulation, IRS reflects interpersonal representation quality, and SCS reflects stress-coping balance (EA - es).
  * SCT domains (0-6, higher = more conflicted): FA (Family), CA (Career), SA (Self-Attitudes), IR (Interpersonal), ER (Emotion Regulation).

General principles:
  * Match each prediction to the scale anchors supported by the actual evidence.
  * Use the full scale rather than collapsing to a single default level.
  * Absence of positive content is not by itself evidence of severe pathology.

Reason step-by-step inside <analysis>, citing the specific indicators that support your judgment. Then emit the final answer inside <answer> matching the exact format specified in the user prompt.

This output is for research purposes and does not constitute a clinical diagnosis."""


DIAG_INSTRUCTIONS: Dict[str, str] = {
    "big_five": """Predict the Big Five personality levels on a 1-5 scale based on the projective indicators.

Scale anchors (1 = very low, 2 = low, 3 = moderate, 4 = high, 5 = very high):
  O (Openness): 1 conventional and concrete / 3 balanced / 5 imaginative, curious, and unconventional.
  C (Conscientiousness): 1 impulsive and disorganized / 3 average follow-through / 5 disciplined, structured, and meticulous.
  E (Extraversion): 1 withdrawn and solitary / 3 balanced across social contexts / 5 outgoing, assertive, and socially energized.
  A (Agreeableness): 1 antagonistic, cynical, or cold / 3 cooperative when appropriate / 5 warm, empathetic, and altruistic.
  N (Neuroticism): 1 emotionally stable and calm / 3 typical emotional reactivity / 5 chronically anxious, self-doubting, or emotionally volatile.

Guidance:
  * Distinguish task-elicited narrative richness or isolated dark imagery from persistent trait patterns across tests.
  * Ground each dimension in specific projective evidence (TAT cards, SRAS scores, or SCT domains/items).

In <analysis>, write a short justification for each of O, C, E, A, and N citing concrete indicators.

Answer format (exact, one line):
<answer>O=<1-5>, C=<1-5>, E=<1-5>, A=<1-5>, N=<1-5></answer>""",
    "mbti": """Predict the MBTI personality type as a 4-letter code (for example, INFP) based on the projective indicators.

Axis anchors:
  1. E vs I (Energy):
       E = externally oriented, energized by social interaction and engagement
       I = internally oriented, reflective, prefers solitude or small circles
  2. S vs N (Information):
       S = concrete, detail-focused, grounded in direct experience
       N = abstract, pattern-focused, drawn to ideas and possibilities
  3. T vs F (Decision):
       T = logic-first, objective criteria, analytical framing
       F = values-first, empathy-driven, attuned to relational harmony and felt impact
  4. J vs P (Lifestyle):
       J = planned, structured, decisive, prefers closure
       P = flexible, adaptive, spontaneous, comfortable keeping options open

Guidance:
  * Evaluate each axis independently based on its own projective evidence.
  * Do not let one axis letter automatically determine another.

In <analysis>, discuss each axis briefly (1-2 sentences citing a concrete indicator) before the answer line.

Answer format (exact):
<answer>XXXX</answer>""",
    "depression": """Predict the depression risk level on a 0-3 scale based on the projective indicators.

Risk level anchors:
  0 = Minimal: No clear indicators of persistent low mood, hopelessness, worthlessness, or anhedonia.
  1 = Mild: Occasional low mood, mild self-doubt, or situational stress without pervasive hopelessness or loss of engagement.
  2 = Moderate: Clear, recurrent negative affect combined with depleted self-worth, guilt, social withdrawal, or diminished pleasure across indicators.
  3 = Severe: Pervasive hopelessness, marked worthlessness or guilt, severe affective collapse, and near-total anhedonia supported by convergent indicators.

Guidance:
  * Weigh convergent evidence across mood tone, self-worth, hopelessness, and emotional regulation.
  * Distinguish situational interpersonal or career friction from broader depressive pathology.

In <analysis>, evaluate mood, self-worth, hopelessness, and anhedonia using concrete indicators before assigning the level.

Answer format (exact):
<answer>Depression=<0-3></answer>""",
    "suicide": """Predict the suicide ideation risk level on a 0-3 scale based on the projective indicators.

Risk level anchors:
  0 = None: No indicators of death wish, hopelessness, or self-directed harm ideation.
  1 = Low: Passive death wish, fleeting weariness with life, or mild morbid self-references without active self-harm ideation or plan.
  2 = Moderate: Active self-directed harm ideation, pervasive hopelessness, or strong burdensomeness themes without a stated plan, method, or imminent intent.
  3 = High: Explicit suicidal plan, method, intent, or unambiguous overt self-harm cognition supported by severe projective distress.

Guidance:
  * Evaluate suicide-specific indicators (hopelessness, self-directed morbid or ending themes, self-harm cognition, coping collapse) independently from general stress or sadness.
  * Select the highest level clearly supported by the evidence.

In <analysis>, assess (a) passive ideation cues, (b) active self-directed harm cues, and (c) plan, intent, or overt self-harm cues with concrete indicators.

Answer format (exact):
<answer>Suicide=<0-3></answer>""",
}


def get_diag_instruction(task: str) -> str:
    """Return the diagnosis instruction prompt for ``task``."""
    if task not in DIAG_INSTRUCTIONS:
        raise KeyError(
            f"Unknown diagnosis task: {task!r}; available: {list(DIAG_INSTRUCTIONS)}"
        )
    return DIAG_INSTRUCTIONS[task]


DIAG_USER_TMPL = """{instructions}

=== Structured Interpretation ===
{interpretation_block}

Reason step-by-step, then emit the answer."""


# ============================================================
# Response Parsers
# ============================================================

_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
_JSON_RE = re.compile(r"\{[\s\S]*\}")


def _extract_answer_block(text: str) -> str:
    m = _ANSWER_RE.search(text)
    return m.group(1).strip() if m else text.strip()


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    block = _extract_answer_block(text)
    for candidate in (block, text):
        m = _JSON_RE.search(candidate)
        if not m:
            continue
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            continue
    return None


def parse_scors_g(text: str) -> Tuple[Dict[str, int], Dict[str, str]]:
    scores: Dict[str, int] = {d: 4 for d in SCORS_G_DIMENSIONS}
    explanations: Dict[str, str] = {}
    data = _extract_json(text) or {}
    for dim in SCORS_G_DIMENSIONS:
        v = data.get(dim)
        if isinstance(v, (int, float)):
            scores[dim] = max(1, min(7, int(round(v))))
        elif isinstance(v, dict) and "score" in v:
            try:
                scores[dim] = max(1, min(7, int(round(float(v["score"])))))
            except (TypeError, ValueError):
                pass

    m = re.search(r"<analysis>(.*?)</analysis>", text, re.DOTALL)
    if m:
        body = m.group(1)
        for dim in SCORS_G_DIMENSIONS:
            em = re.search(rf"(?im)^\s*{dim}\s*[:：]\s*(.+)$", body)
            if em:
                explanations[dim] = em.group(1).strip()[:400]
    return scores, explanations


def parse_sras_encoding(text: str) -> Dict[str, int]:
    data = _extract_json(text) or {}
    out: Dict[str, int] = {}
    for k, v in data.items():
        try:
            out[k] = int(v)
        except (TypeError, ValueError):
            continue
    return out


def parse_sct_scores(text: str, stem_ids: Sequence[str]) -> Dict[str, int]:
    data = _extract_json(text) or {}
    out: Dict[str, int] = {}
    for sid in stem_ids:
        v = data.get(sid)
        if isinstance(v, (int, float)):
            out[sid] = max(0, min(6, int(round(v))))
        else:
            out[sid] = 3
    return out


def parse_big_five(text: str) -> Tuple[BigFivePrediction, str]:
    body = _extract_answer_block(text)
    dims = {}
    for d in "OCEAN":
        m = re.search(rf"{d}\s*=\s*(\d)", body)
        dims[d] = int(m.group(1)) if m else 3
        dims[d] = max(1, min(5, dims[d]))
    ana = text.split("<answer>")[0].strip()
    return (
        BigFivePrediction(
            openness=dims["O"],
            conscientiousness=dims["C"],
            extraversion=dims["E"],
            agreeableness=dims["A"],
            neuroticism=dims["N"],
            explanations={"analysis": ana[:1000]},
        ),
        ana,
    )


def parse_mbti(text: str) -> Tuple[MBTIPrediction, str]:
    body = _extract_answer_block(text).upper()
    m = re.search(r"\b[EI][SN][TF][JP]\b", body) or re.search(
        r"\b[EI][SN][TF][JP]\b", text.upper()
    )
    if m:
        code = m.group(0)
        ei = 1.0 if code[0] == "I" else 0.0
        sn = 1.0 if code[1] == "N" else 0.0
        tf = 1.0 if code[2] == "F" else 0.0
        jp = 1.0 if code[3] == "P" else 0.0
    else:
        ei = sn = tf = jp = 0.5
    ana = text.split("<answer>")[0].strip()
    pred = MBTIPrediction(
        ei_score=ei,
        sn_score=sn,
        tf_score=tf,
        jp_score=jp,
        explanations={"analysis": ana[:1000]},
    )
    return pred, ana


def parse_depression(text: str) -> Tuple[DepressionPrediction, str]:
    body = _extract_answer_block(text)
    m = re.search(r"Depression\s*=\s*(\d)", body, re.IGNORECASE) or re.search(
        r"Depression\s*=\s*(\d)", text, re.IGNORECASE
    )
    level = int(m.group(1)) if m else 0
    level = max(0, min(3, level))
    ana = text.split("<answer>")[0].strip()
    return DepressionPrediction(level=level, confidence=0.7, explanation=ana[:500]), ana


def parse_suicide(text: str) -> Tuple[SuicidePrediction, str]:
    body = _extract_answer_block(text)
    m = re.search(r"Suicide\s*=\s*(\d)", body, re.IGNORECASE) or re.search(
        r"Suicide\s*=\s*(\d)", text, re.IGNORECASE
    )
    level = int(m.group(1)) if m else 0
    level = max(0, min(3, level))
    ana = text.split("<answer>")[0].strip()
    return SuicidePrediction(level=level, confidence=0.7, explanation=ana[:500]), ana


DIAG_PARSERS = {
    "big_five": parse_big_five,
    "mbti": parse_mbti,
    "depression": parse_depression,
    "suicide": parse_suicide,
}


# ============================================================
# Batch Dispatch Helper
# ============================================================


def _dispatch_batch(
    llm: Any,
    batches: List[List[Dict[str, str]]],
    config: GenerationConfig,
    adapter: Optional[str] = None,
) -> List[str]:
    """Run batched generation if supported by ``llm``, else fall back to sequential calls."""
    if hasattr(llm, "generate_batch"):
        return llm.generate_batch(
            batches,
            config,
            adapter=adapter,
            strip_think=True,
        )
    outputs: List[str] = []
    for msgs in batches:
        msg_objs = [Message(role=m["role"], content=m["content"]) for m in msgs]
        outputs.append(llm.generate(msg_objs, config))
    return outputs


# ============================================================
# Batch Interpreter
# ============================================================


def _format_interpretation_block(result: InterpretationResult) -> str:
    """Render an :class:`InterpretationResult` as a compact text block for the diagnostician."""
    lines: List[str] = []
    agg = result.get_aggregated_tat_scores()
    lines.append("TAT / SCORS-G (aggregated across cards, 1-7 scale):")
    for dim in SCORS_G_DIMENSIONS:
        lines.append(f"  {dim}: {agg.get(dim, 4.0):.2f}")

    if result.tat_scores:
        lines.append("\nTAT per-card highlights:")
        for ts in result.tat_scores:
            compact = ", ".join(f"{k}={v}" for k, v in ts.scores.items())
            lines.append(f"  [{ts.response_id}] {compact}")
            if ts.explanations:
                extremes = sorted(
                    ts.scores.items(),
                    key=lambda kv: abs(kv[1] - 4),
                    reverse=True,
                )[:2]
                for dim, _ in extremes:
                    expl = ts.explanations.get(dim, "").strip()
                    if expl:
                        lines.append(f"    {dim}: {expl[:180]}")

    sras = result.rorschach_scores
    lines.append("\nRorschach / SRAS domain scores:")
    lines.append(f"  CPS (cognitive processing): {sras.cps:.2f}")
    lines.append(f"  ARS (affective regulation): {sras.ars:.2f}")
    lines.append(f"  IRS (interpersonal):        {sras.irs:.2f}")
    lines.append(f"  SCS (stress coping D):      {sras.scs:.2f}")
    if sras.encoding:
        nonzero = {k: v for k, v in sras.encoding.items() if v}
        if nonzero:
            lines.append(
                "  Encoding counts: "
                + ", ".join(f"{k}={v}" for k, v in nonzero.items())
            )

    lines.append("\nSCT domain scores (0=adjusted -> 6=conflicted):")
    for d in ["FA", "CA", "SA", "IR", "ER"]:
        v = result.sct_scores.domain_scores.get(d, 3.0)
        lines.append(f"  {d}: {v:.2f}")
    high_items = sorted(
        result.sct_scores.item_scores.items(),
        key=lambda kv: kv[1],
        reverse=True,
    )[:5]
    if high_items:
        lines.append("\nMost conflicted SCT items:")
        for sid, score in high_items:
            expl = result.sct_scores.explanations.get(sid, "").strip()
            lines.append(
                f"  [{sid}] score={score}" + (f" - {expl[:140]}" if expl else "")
            )

    return "\n".join(lines)


@dataclass
class _InterpJob:
    """Book-keeping for a single persona during batched interpretation."""

    persona_key: str
    tat_responses: List[TATResponse]
    rorschach_responses: List[RorschachResponse]
    sct_responses: List[SCTResponse]
    metadata: Dict[str, Any] = field(default_factory=dict)


class BatchInterpreter:
    """Run Stage 2 interpretation for one or many personas using batched prompts."""

    def __init__(
        self,
        llm: BaseLLM,
        config: Optional[GenerationConfig] = None,
        adapter: Optional[str] = None,
    ) -> None:
        self.llm = llm
        self.config = config or GenerationConfig(
            max_tokens=3072, temperature=0.3, top_p=0.9
        )
        self.adapter = adapter

    @staticmethod
    def _scors_prompts(job: _InterpJob) -> List[Tuple[str, str, Dict[str, Any]]]:
        out = []
        for tat in job.tat_responses:
            user = SCORS_G_USER_TMPL.format(
                image_id=tat.image_id,
                narrative=tat.narrative.strip()[:4000],
            )
            out.append(
                (
                    SCORS_G_SYSTEM,
                    user,
                    {
                        "persona": job.persona_key,
                        "kind": "scors",
                        "image_id": tat.image_id,
                    },
                )
            )
        return out

    @staticmethod
    def _sras_prompt(job: _InterpJob) -> Optional[Tuple[str, str, Dict[str, Any]]]:
        if not job.rorschach_responses:
            return None
        cards = []
        for r in job.rorschach_responses:
            inq = r.inquiry or ""
            cards.append(
                f"Card {r.card_number}:\n  Perception: {r.perception.strip()[:800]}"
                + (f"\n  Inquiry:    {inq.strip()[:500]}" if inq else "")
            )
        user = SRAS_USER_TMPL.format(cards_block="\n\n".join(cards))
        return SRAS_SYSTEM, user, {"persona": job.persona_key, "kind": "sras"}

    @staticmethod
    def _sct_prompt(job: _InterpJob) -> Optional[Tuple[str, str, Dict[str, Any]]]:
        if not job.sct_responses:
            return None
        items = [
            f"[{r.stem_id}] Stem: {r.stem.strip()}\n           Completion: {r.completion.strip()[:300]}"
            for r in job.sct_responses
        ]
        user = SCT_USER_TMPL.format(items_block="\n".join(items))
        stems = [r.stem_id for r in job.sct_responses]
        return (
            SCT_SYSTEM,
            user,
            {"persona": job.persona_key, "kind": "sct", "stem_ids": stems},
        )

    def interpret_many(
        self,
        jobs: Sequence[_InterpJob],
    ) -> Dict[str, InterpretationResult]:
        """Run interpretation across all supplied jobs."""
        all_prompts: List[Tuple[str, str, Dict[str, Any]]] = []
        for job in jobs:
            all_prompts.extend(self._scors_prompts(job))
            sras = self._sras_prompt(job)
            if sras:
                all_prompts.append(sras)
            sct = self._sct_prompt(job)
            if sct:
                all_prompts.append(sct)

        if not all_prompts:
            return {}

        logger.info("BatchInterpreter: dispatching %d prompts", len(all_prompts))
        batches: List[List[Dict[str, str]]] = [
            [{"role": "system", "content": s}, {"role": "user", "content": u}]
            for s, u, _ in all_prompts
        ]
        outputs = _dispatch_batch(self.llm, batches, self.config, adapter=self.adapter)

        per_persona: Dict[str, Dict[str, Any]] = {
            job.persona_key: {"scors": [], "sras": None, "sct": None} for job in jobs
        }
        for (_, _, meta), text in zip(all_prompts, outputs):
            pkey = meta["persona"]
            kind = meta["kind"]
            if kind == "scors":
                scores, expls = parse_scors_g(text)
                per_persona[pkey]["scors"].append(
                    SCORSGScore(
                        response_id=meta["image_id"],
                        scores=scores,
                        explanations=expls,
                    )
                )
            elif kind == "sras":
                per_persona[pkey]["sras"] = parse_sras_encoding(text)
            elif kind == "sct":
                per_persona[pkey]["sct"] = (
                    parse_sct_scores(text, meta["stem_ids"]),
                    self._sct_extract_expls(text, meta["stem_ids"]),
                )

        results: Dict[str, InterpretationResult] = {}
        for job in jobs:
            entry = per_persona[job.persona_key]
            sras_enc = entry["sras"] or {}
            sras = SRASScore(
                encoding=sras_enc,
                cps=self._cps(sras_enc),
                ars=self._ars(sras_enc),
                irs=self._irs(sras_enc),
                scs=self._scs(sras_enc),
                explanations=self._sras_explanations(sras_enc),
            )
            sct_scores, sct_expls = entry["sct"] or ({}, {})
            sct = SCTScore(
                domain_scores=self._sct_domain_scores(sct_scores),
                item_scores=sct_scores,
                explanations=sct_expls,
            )
            results[job.persona_key] = InterpretationResult(
                tat_scores=entry["scors"],
                rorschach_scores=sras,
                sct_scores=sct,
            )
        return results

    @staticmethod
    def _cps(e: Dict[str, int]) -> float:
        return (
            2 * e.get("P", 0)
            + e.get("FQo", 0)
            - (e.get("FQu", 0) + 3 * e.get("FQ-", 0) + e.get("WSumCog", 0))
        )

    @staticmethod
    def _ars(e: Dict[str, int]) -> float:
        return 2 * e.get("FC", 0) - (
            e.get("CF", 0)
            + 2 * e.get("C", 0)
            + e.get("C'", 0)
            + e.get("Y", 0)
            + e.get("V", 0)
        )

    @staticmethod
    def _irs(e: Dict[str, int]) -> float:
        return (
            3 * e.get("M", 0)
            + 2 * e.get("COP", 0)
            + e.get("H", 0)
            - (
                2 * (e.get("AGC", 0) + e.get("AGM", 0))
                + 2 * e.get("MOR", 0)
                + 3 * e.get("M-", 0)
            )
        )

    @staticmethod
    def _scs(e: Dict[str, int]) -> float:
        ea = e.get("M", 0) + 0.5 * e.get("FC", 0) + e.get("CF", 0) + 1.5 * e.get("C", 0)
        es = (
            e.get("FM", 0)
            + e.get("m", 0)
            + e.get("Y", 0)
            + e.get("T", 0)
            + e.get("V", 0)
            + e.get("C'", 0)
        )
        return ea - es

    @staticmethod
    def _sras_explanations(enc: Dict[str, int]) -> Dict[str, str]:
        nonzero = {k: v for k, v in enc.items() if v}
        if not nonzero:
            return {}
        return {"encoding": ", ".join(f"{k}={v}" for k, v in nonzero.items())}

    @staticmethod
    def _sct_domain_scores(item_scores: Dict[str, int]) -> Dict[str, float]:
        domain_totals: Dict[str, List[int]] = {
            d: [] for d in ["FA", "CA", "SA", "IR", "ER"]
        }
        for sid, score in item_scores.items():
            sc = sid.rsplit("_", 1)[0]
            domain = SCT_SUBCONSTRUCT_TO_DOMAIN.get(sc)
            if domain:
                domain_totals[domain].append(score)
        return {d: (sum(v) / len(v) if v else 3.0) for d, v in domain_totals.items()}

    @staticmethod
    def _sct_extract_expls(text: str, stem_ids: Sequence[str]) -> Dict[str, str]:
        out: Dict[str, str] = {}
        m = re.search(r"<analysis>(.*?)</analysis>", text, re.DOTALL)
        if not m:
            return out
        body = m.group(1)
        for sid in stem_ids:
            em = re.search(rf"\[\s*{re.escape(sid)}\s*\]\s*(.+)", body)
            if em:
                out[sid] = em.group(1).strip()[:300]
        return out


# ============================================================
# Batch Diagnostician
# ============================================================


@dataclass
class DiagJob:
    """A diagnosis request: one persona x one task."""

    persona_key: str
    task: str  # big_five | mbti | depression | suicide
    interpretation: InterpretationResult
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DiagOutput:
    persona_key: str
    task: str
    prediction: Any
    raw_text: str
    analysis: str
    interp_block: str


class BatchDiagnostician:
    """Diagnoses many (persona, task) pairs in batched LLM calls."""

    def __init__(
        self,
        llm: BaseLLM,
        config: Optional[GenerationConfig] = None,
        adapter_map: Optional[Dict[str, str]] = None,
    ) -> None:
        self.llm = llm
        self.config = config or GenerationConfig(
            max_tokens=2048, temperature=0.3, top_p=0.9
        )
        self.adapter_map = adapter_map or {}

    def diagnose_many(
        self,
        jobs: Sequence[DiagJob],
        *,
        temperature: Optional[float] = None,
    ) -> List[DiagOutput]:
        if not jobs:
            return []

        cfg = self.config
        if temperature is not None:
            cfg = GenerationConfig(
                max_tokens=cfg.max_tokens,
                temperature=temperature,
                top_p=cfg.top_p,
                repetition_penalty=cfg.repetition_penalty,
                stop_sequences=list(cfg.stop_sequences) if cfg.stop_sequences else None,
            )

        per_adapter: Dict[Optional[str], List[int]] = {}
        for i, j in enumerate(jobs):
            adapter = self.adapter_map.get(j.task)
            per_adapter.setdefault(adapter, []).append(i)

        results: List[Optional[DiagOutput]] = [None] * len(jobs)

        for adapter, indices in per_adapter.items():
            batches: List[List[Dict[str, str]]] = []
            interp_blocks: List[str] = []
            for i in indices:
                j = jobs[i]
                block = _format_interpretation_block(j.interpretation)
                instructions = get_diag_instruction(j.task)
                user = DIAG_USER_TMPL.format(
                    instructions=instructions,
                    interpretation_block=block,
                )
                batches.append(
                    [
                        {"role": "system", "content": DIAG_SYSTEM_BASE},
                        {"role": "user", "content": user},
                    ]
                )
                interp_blocks.append(block)

            logger.info(
                "BatchDiagnostician: %d prompts via adapter=%s",
                len(batches),
                adapter,
            )
            outputs = _dispatch_batch(self.llm, batches, cfg, adapter=adapter)

            for i, text, block in zip(indices, outputs, interp_blocks):
                j = jobs[i]
                parser = DIAG_PARSERS[j.task]
                pred, analysis = parser(text)
                results[i] = DiagOutput(
                    persona_key=j.persona_key,
                    task=j.task,
                    prediction=pred,
                    raw_text=text,
                    analysis=analysis,
                    interp_block=block,
                )

        return [r for r in results if r is not None]


# ============================================================
# Convenience Loaders
# ============================================================


def behaviors_to_job(persona_key: str, behavior_dict: Dict[str, Any]) -> _InterpJob:
    """Convert a serialized behavior dict into a :class:`_InterpJob`."""
    tat = [TATResponse(**r) for r in behavior_dict.get("tat", [])]
    ror = [RorschachResponse(**r) for r in behavior_dict.get("rorschach", [])]
    sct = [SCTResponse(**r) for r in behavior_dict.get("sct", [])]
    return _InterpJob(
        persona_key=persona_key,
        tat_responses=tat,
        rorschach_responses=ror,
        sct_responses=sct,
        metadata=behavior_dict.get("metadata", {}),
    )


__all__ = [
    "BatchInterpreter",
    "BatchDiagnostician",
    "DiagJob",
    "DiagOutput",
    "_InterpJob",
    "behaviors_to_job",
    "SCORS_G_SYSTEM",
    "SCORS_G_USER_TMPL",
    "SRAS_SYSTEM",
    "SRAS_USER_TMPL",
    "SCT_SYSTEM",
    "SCT_USER_TMPL",
    "DIAG_SYSTEM_BASE",
    "DIAG_INSTRUCTIONS",
    "DIAG_USER_TMPL",
    "get_diag_instruction",
    "DIAG_PARSERS",
    "_format_interpretation_block",
    "parse_scors_g",
    "parse_sras_encoding",
    "parse_sct_scores",
    "parse_big_five",
    "parse_mbti",
    "parse_depression",
    "parse_suicide",
]
