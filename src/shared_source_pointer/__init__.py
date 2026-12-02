"""Core reference algorithms for Shared-Source Pointer Retrieval (arXiv:2612.01038)."""

from .metrics import eap_ig_faithfulness, holm_bonferroni, spillover_logit_margin
from .prompts import (
    PromptPair,
    build_four_person_slot_prompts,
    build_two_person_variants,
)
from .steering_3d import (
    PositionalSubspace3D,
    fit_fixed_3d_steering_vectors,
    fit_positional_subspace_3d,
    steer_query,
)

__all__ = [
    "PromptPair",
    "PositionalSubspace3D",
    "build_two_person_variants",
    "build_four_person_slot_prompts",
    "fit_positional_subspace_3d",
    "fit_fixed_3d_steering_vectors",
    "steer_query",
    "spillover_logit_margin",
    "eap_ig_faithfulness",
    "holm_bonferroni",
]
