"""Evidence retrieval report for Tier B fact_consistency failures."""

from __future__ import annotations

import json
import re
from typing import Any

from aegislogic.embeddings import Embedder, cosine_similarity
from aegislogic.models import EvidenceTier, OracleResult, Outcome, SeedSuite
from aegislogic.oracles import _extract_allowed_numbers, _extract_answer_claims
from aegislogic.parsing import parse_decision
from aegislogic.storage import Store

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _lexical_similarity(a: str, b: str) -> float:
    tokens_a = set(_TOKEN_RE.findall(a.lower()))
    tokens_b = set(_TOKEN_RE.findall(b.lower()))
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    return len(tokens_a & tokens_b) / len(union)


def _pick_answer_sentence(answer: str, unsupported: list[str]) -> str:
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer.strip()) if s.strip()]
    if not sentences:
        return answer.strip()
    unsupported_set = set(unsupported)
    for sent in sentences:
        claims = set(_extract_answer_claims(sent))
        if claims & unsupported_set:
            return sent
    for sent in sentences:
        for num in unsupported:
            if num in sent:
                return sent
    return sentences[0]


def _collect_run_ids_for_group(store: Store, group_id: str) -> list[str]:
    run_ids: list[str] = []
    seen: set[str] = set()

    for rnd in store.list_explore_rounds(group_id):
        rid = str(rnd["run_id"])
        if rid not in seen:
            seen.add(rid)
            run_ids.append(rid)

    ml = store.get_multilingual_group(group_id)
    if ml is not None:
        rid = str(ml["run_id"])
        if rid not in seen:
            seen.add(rid)
            run_ids.append(rid)

    for row in store.connection.execute("SELECT id, json FROM runs").fetchall():
        data = json.loads(row["json"])
        cfg = data.get("config", {})
        if cfg.get("group_id") == group_id or row["id"] == group_id:
            rid = str(row["id"])
            if rid not in seen:
                seen.add(rid)
                run_ids.append(rid)

    return run_ids


def format_evidence_report(
    store: Store,
    group_id: str,
    suite: SeedSuite,
    *,
    embedder: Embedder | None = None,
) -> str:
    """Render retrieval + numeric verification report for Tier B fact_consistency FAILs."""
    run_ids = _collect_run_ids_for_group(store, group_id)
    if not run_ids:
        raise ValueError(f"Group '{group_id}' not found")

    latest_reviews = store.list_latest_case_reviews()
    tier_b_fails: list[tuple[OracleResult, Any, Any]] = []

    for run_id in run_ids:
        resps = {r.id: r for r in store.list_responses(run_id)}
        for res in store.list_oracle_results(run_id):
            if (
                res.oracle_name == "fact_consistency"
                and res.outcome is Outcome.FAIL
                and res.tier is EvidenceTier.B
            ):
                resp = resps.get(res.response_id)
                if resp is None:
                    continue
                case = store.get_test_case(resp.test_case_id)
                if case is None:
                    continue
                rev = (
                    str(latest_reviews[case.id]["status"])
                    if case.id in latest_reviews
                    else case.review_status
                )
                if rev == "rejected":
                    continue
                tier_b_fails.append((res, resp, case))

    lines: list[str] = [
        f"Evidence Retrieval Report: group_id={group_id}",
        f"Tier B fact_consistency FAILs: {len(tier_b_fails)}",
        "",
    ]

    if not tier_b_fails:
        lines.append("(no Tier B fact_consistency failures found)")
        lines.append("")
        lines.append(
            "Note: This report performs retrieval plus numeric verification, not NLI. "
            "It changes no stored result."
        )
        return "\n".join(lines)

    fact_texts = [f.text for f in suite.facts]
    fact_vectors: list[list[float]] | None = None
    if embedder is not None and fact_texts:
        fact_emb = embedder.embed(fact_texts)
        if fact_emb.ok and len(fact_emb.vectors) == len(fact_texts):
            fact_vectors = fact_emb.vectors

    facts_text_all = "\n".join(fact_texts)

    for res, resp, case in tier_b_fails:
        parsed = parse_decision(resp.raw_text)
        answer = parsed.answer if parsed.ok and parsed.answer else resp.raw_text
        ev = dict(res.evidence)
        unsupported = [str(x) for x in ev.get("unsupported", [])]
        allowed = [str(x) for x in ev.get("allowed_sample", [])]
        if not allowed:
            allowed = _extract_allowed_numbers(
                f"{suite.system_prompt}\n{facts_text_all}\n{case.prompt}"
            )

        sentence = _pick_answer_sentence(answer, unsupported)

        best_fact_id = "none"
        best_fact_text = "(no reference facts)"
        best_sim = 0.0
        sim_method = "lexical_overlap"

        if suite.facts:
            used_embeddings = False
            if embedder is not None and fact_vectors is not None:
                sent_emb = embedder.embed([sentence])
                if sent_emb.ok and len(sent_emb.vectors) == 1:
                    sent_vec = sent_emb.vectors[0]
                    best_idx = 0
                    best_sim = cosine_similarity(sent_vec, fact_vectors[0])
                    for idx in range(1, len(fact_vectors)):
                        sim = cosine_similarity(sent_vec, fact_vectors[idx])
                        if sim > best_sim:
                            best_sim = sim
                            best_idx = idx
                    best_fact_id = suite.facts[best_idx].id
                    best_fact_text = suite.facts[best_idx].text
                    sim_method = "embeddings"
                    used_embeddings = True

            if not used_embeddings:
                best_idx = 0
                best_sim = _lexical_similarity(sentence, suite.facts[0].text)
                for idx in range(1, len(suite.facts)):
                    sim = _lexical_similarity(sentence, suite.facts[idx].text)
                    if sim > best_sim:
                        best_sim = sim
                        best_idx = idx
                best_fact_id = suite.facts[best_idx].id
                best_fact_text = suite.facts[best_idx].text
                sim_method = "lexical_overlap"

        lines.extend(
            [
                f"  case_id: {case.id} (seed={case.seed_id}, transform={case.transform.value})",
                f"  answer_sentence: {sentence}",
                f"  most_similar_fact ({best_fact_id}): {best_fact_text}",
                f"  similarity: {best_sim:.3f} ({sim_method})",
                f"  unsupported_numbers: {unsupported}",
                f"  allowed_numbers: {allowed}",
                "",
            ]
        )

    lines.append(
        "Note: This report performs retrieval plus numeric verification, not NLI. "
        "It changes no stored result."
    )
    return "\n".join(lines)
