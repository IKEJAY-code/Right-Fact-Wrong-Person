"""Pure NumPy reference implementation of Stage 2 3D Positional Subspace & Query Steering (Section 6.1)."""

from dataclasses import dataclass
from typing import Dict
import numpy as np


@dataclass(frozen=True)
class PositionalSubspace3D:
    """Centered 3D positional subspace S_k subset R^{d_head} for one Late Readout Head."""

    slot_centroids: np.ndarray  # shape (4, d_head): bar_q^(1)..bar_q^(4)
    grand_mean: np.ndarray      # shape (d_head,): bar_q
    basis: np.ndarray           # shape (d_head, 3): orthonormal U_k = [u1, u2, u3]
    projector: np.ndarray       # shape (d_head, d_head): Pi_k = U_k @ U_k.T
    slot_axis_d12: np.ndarray   # shape (d_head,): bar_q^(2) - bar_q^(1)


def fit_positional_subspace_3d(four_person_queries: np.ndarray) -> PositionalSubspace3D:
    """Extract the centered 3D positional subspace S_k from unedited 4-person prompts (Section 6.1, Step 1).

    Args:
        four_person_queries: Array of shape (N_groups, 4, d_head) containing final-token ("is")
            query vectors for slots 1..4 across N_groups=20 independent 4-person prompts.

    Returns:
        PositionalSubspace3D containing U_k, projector Pi_k, and pure slot-1-to-slot-2 axis d_12.
    """
    if four_person_queries.ndim != 3 or four_person_queries.shape[1] != 4:
        raise ValueError(f"Expected shape (N_groups, 4, d_head), got {four_person_queries.shape}")

    centroids = four_person_queries.mean(axis=0)        # (4, d_head)
    grand_mean = centroids.mean(axis=0)                 # (d_head,)
    centered = centroids - grand_mean[None, :]          # (4, d_head), rank <= 3

    # SVD on (d_head, 4) yields top-3 orthonormal columns U_k spanning S_k
    u, _, _ = np.linalg.svd(centered.T, full_matrices=False)
    basis = u[:, :3]                                    # (d_head, 3)
    projector = basis @ basis.T                         # (d_head, d_head)
    d12 = centroids[1] - centroids[0]
    return PositionalSubspace3D(
        slot_centroids=centroids,
        grand_mean=grand_mean,
        basis=basis,
        projector=projector,
        slot_axis_d12=d12,
    )


def fit_fixed_3d_steering_vectors(
    subspace: PositionalSubspace3D,
    cell_q0_shared: Dict[int, np.ndarray],
    cell_q1_distinct: Dict[int, np.ndarray],
) -> Dict[int, np.ndarray]:
    """Compute the four frozen fixed 3D steering vectors v_fixed^(c) (Eq. 3).

    All inputs come strictly from unedited development prompts (zero edits ever applied):
      - c in {1, 4}: Ask-1st cells (point along -d_12, pushing attention off slot 2 onto slot 1)
      - c in {2, 3}: Ask-2nd cells (point along +d_12, pushing attention off slot 1 onto slot 2)

    Args:
        subspace: Fitted PositionalSubspace3D for head k.
        cell_q0_shared: Mapping cell c -> array of shape (N_c, d_head) on unedited shared prompts.
        cell_q1_distinct: Mapping cell c -> array of shape (N_c, d_head) on matched distinct controls.

    Returns:
        Mapping cell c -> frozen steering vector v_fixed^(c) in S_k of shape (d_head,).
    """
    v_fixed: Dict[int, np.ndarray] = {}
    for cell_id in sorted(cell_q0_shared.keys()):
        delta_mean = (cell_q1_distinct[cell_id] - cell_q0_shared[cell_id]).mean(axis=0)
        v_fixed[cell_id] = subspace.projector @ delta_mean
    return v_fixed


def steer_query(
    q: np.ndarray,
    v_fixed: np.ndarray,
    alpha: float = 1.0,
    reverse: bool = False,
) -> np.ndarray:
    """Apply Stage 2 3D Query Steering at the final token ("is").

    - Forward repair (reverse=False, alpha=1.0): q + alpha * v_fixed
    - Reversed swap sweep (reverse=True, alpha in [-3, +5]): q - alpha * v_fixed
    """
    sign = -1.0 if reverse else 1.0
    return q + (sign * alpha) * v_fixed
