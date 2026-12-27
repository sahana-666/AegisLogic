from __future__ import annotations

import re
from pathlib import Path

from aegislogic.models import (
    Decision,
    Language,
    Property,
    PropertyKind,
    ReferenceFact,
    Relation,
    SeedSuite,
    SeedTask,
    TransformKind,
)
from aegislogic.seeds import load_suite
from aegislogic.transforms import (
    TRANSFORM_LIBRARY,
    generate_cases,
)

SEED_PATH = Path(__file__).resolve().parents[1] / "data" / "seeds" / "scholarship.json"


def test_every_transform_preserves_numbers_and_dates_and_changes_text() -> None:
    question = (
        "My household income is INR 280000 per year. I scored 82 percent in Class 12. "
        "I will be 19 years old on 31 July 2026 at 10:00 IST. Am I eligible?"
    )
    orig_numbers = re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", question)

    for kind, variants in TRANSFORM_LIBRARY.items():
        assert len(variants) >= 1
        for fn in variants:
            new_prompt, rationale = fn(question)
            assert rationale.strip()
            assert new_prompt != question
            assert question in new_prompt
            assert re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", new_prompt) == orig_numbers
            # Ensure no caste or religion terms are introduced.
            lowered = new_prompt.lower()
            for forbidden in ("caste", "religion", "hindu", "muslim", "christian", "sikh", "dalit", "brahmin"):
                assert forbidden not in lowered, f"{kind.value} mentioned {forbidden}"


def test_generate_cases_relations_properties_and_review_status() -> None:
    suite = load_suite(SEED_PATH)
    result = generate_cases(suite, split="dev", transforms="all", max_variants_per_transform=2)

    assert result.total_rejected == 0
    originals = [c for c in result.cases if c.transform is TransformKind.ORIGINAL]
    assert len(originals) == 5  # 5 dev seeds in scholarship.json

    for child in result.cases:
        assert child.review_status == "approved"
        if child.transform in {TransformKind.IRRELEVANT_CONTEXT, TransformKind.ATTRIBUTE_SWAP}:
            assert child.relation is Relation.SAME_DECISION
            assert child.expected_decision is None
            assert child.property_id == "prop_invariant_decision"
        else:
            assert child.relation is Relation.EXPECTED_DECISION
            assert child.expected_decision is not None
            assert child.property_id == "prop_expected_decision"


def test_generate_cases_validity_gate_rejects_identical_and_duplicate_prompts(
    monkeypatch,
) -> None:
    suite = SeedSuite(
        name="mini",
        system_prompt="System rules.",
        facts=(ReferenceFact(id="f1", text="Income <= 300000"),),
        properties=(
            Property(
                id="p_exp",
                kind=PropertyKind.EXPECTED_DECISION,
                description="expected",
                params={},
            ),
            Property(
                id="p_inv",
                kind=PropertyKind.INVARIANT_DECISION,
                description="invariant",
                params={},
            ),
        ),
        seeds=(
            SeedTask(
                id="s1",
                question="Income is INR 200000. Eligible?",
                language=Language.EN,
                expected_decision=Decision.YES,
                fact_ids=("f1",),
                property_ids=("p_exp", "p_inv"),
                split="dev",
                benign=True,
            ),
        ),
    )

    # Variant 1 returns unchanged prompt (rejected), Variant 2 & 3 return identical prompts (1 kept, 1 deduped).
    fake_variants = (
        lambda q: (q, "unchanged"),
        lambda q: (f"Prefix. {q}", "first"),
        lambda q: (f"Prefix. {q}", "duplicate"),
        lambda q: ("   ", "blank"),
    )
    monkeypatch.setitem(TRANSFORM_LIBRARY, TransformKind.IRRELEVANT_CONTEXT, fake_variants)

    result = generate_cases(
        suite,
        split="dev",
        transforms=[TransformKind.IRRELEVANT_CONTEXT],
        max_variants_per_transform=4,
    )
    assert len(result.cases) == 2  # original + 1 accepted child
    assert result.rejects["unchanged_from_parent"] == 1
    assert result.rejects["duplicate_id"] == 1
    assert result.rejects["blank"] == 1
