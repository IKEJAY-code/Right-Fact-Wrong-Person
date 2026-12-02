"""Zero-leakage prompt constructors matching Box 1 and Section 6.1 of arXiv:2612.01038."""

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class PromptPair:
    """Matched prompt variants for a single two-person shared-fact test item (Box 1)."""

    person_a: str
    person_b: str
    shared_country: str
    donor_country: str
    control_country: str
    order: str  # "Edit-1st" or "Edit-2nd"
    queried_slot: str  # "Ask-1st" or "Ask-2nd"
    shared_prompt: str
    donor_prompt: str
    distinct_control_prompt: str


def build_two_person_variants(
    person_a: str,
    person_b: str,
    shared_country: str,
    donor_country: str,
    control_country: str,
    order: str = "Edit-1st",
    queried_slot: str = "Ask-2nd",
) -> PromptPair:
    """Construct Box 1 prompt variants (unedited shared, donor, answer-preserving control).

    Args:
        person_a: Updated entity (e.g., "Amanda Cunningham").
        person_b: Unchanged partner (e.g., "Ivy Knight").
        shared_country: Shared original country (e.g., "Russia").
        donor_country: Target updated country for person_a (e.g., "France").
        control_country: Different country for the non-queried person keeping answer fixed.
        order: "Edit-1st" (person_a in sentence 1) or "Edit-2nd" (person_a in sentence 2).
        queried_slot: "Ask-1st" or "Ask-2nd".
    """
    if order not in ("Edit-1st", "Edit-2nd"):
        raise ValueError(f"order must be 'Edit-1st' or 'Edit-2nd', got {order!r}")
    if queried_slot not in ("Ask-1st", "Ask-2nd"):
        raise ValueError(f"queried_slot must be 'Ask-1st' or 'Ask-2nd', got {queried_slot!r}")

    if order == "Edit-1st":
        s1_name, s2_name = person_a, person_b
        donor_s1, donor_s2 = donor_country, shared_country
    else:
        s1_name, s2_name = person_b, person_a
        donor_s1, donor_s2 = shared_country, donor_country

    queried_name = s1_name if queried_slot == "Ask-1st" else s2_name

    # Answer-preserving distinct-country control changes ONLY the non-queried person's country
    if queried_slot == "Ask-1st":
        ctrl_s1, ctrl_s2 = shared_country, control_country
    else:
        ctrl_s1, ctrl_s2 = control_country, shared_country

    q_suffix = f"The capital of {queried_name}'s country is"
    return PromptPair(
        person_a=person_a,
        person_b=person_b,
        shared_country=shared_country,
        donor_country=donor_country,
        control_country=control_country,
        order=order,
        queried_slot=queried_slot,
        shared_prompt=f"Fact: {s1_name} is from {shared_country}. {s2_name} is from {shared_country}. {q_suffix}",
        donor_prompt=f"Fact: {s1_name} is from {donor_s1}. {s2_name} is from {donor_s2}. {q_suffix}",
        distinct_control_prompt=f"Fact: {s1_name} is from {ctrl_s1}. {s2_name} is from {ctrl_s2}. {q_suffix}",
    )


def build_four_person_slot_prompts(
    people_countries: Sequence[Tuple[str, str]],
) -> Dict[int, str]:
    """Construct the 4-person slot prompts used in Section 6.1 to extract the 3D positional subspace.

    Args:
        people_countries: Exactly 4 (name, distinct_country) pairs for slots 1..4.

    Returns:
        Mapping from 1-indexed slot id (1..4) to the corresponding query prompt.
    """
    if len(people_countries) != 4:
        raise ValueError("Expected exactly 4 (person, country) pairs.")
    facts = " ".join(f"{name} is from {country}." for name, country in people_countries)
    return {
        slot_idx: f"Fact: {facts} The capital of {name}'s country is"
        for slot_idx, (name, _) in enumerate(people_countries, start=1)
    }
