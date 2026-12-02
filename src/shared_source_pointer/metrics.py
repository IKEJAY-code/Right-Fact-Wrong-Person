"""Evaluation metrics and statistical corrections used in arXiv:2612.01038."""

from typing import Sequence
import numpy as np


def spillover_logit_margin(logp_edited_capital: float, logp_own_capital: float) -> float:
    """Spillover logit margin M_B = log P(1st new capital) - log P(2nd own capital) (Section 3)."""
    return float(logp_edited_capital - logp_own_capital)


def eap_ig_faithfulness(m_subset: float, m_unedited: float, m_edited: float) -> float:
    """Exact forward-pass Late Readout faithfulness (Eq. 2)."""
    denom = m_edited - m_unedited
    if abs(denom) < 1e-12:
        raise ValueError("Denominator M_B(Edited) - M_B(Unedited) is zero.")
    return float((m_subset - m_unedited) / denom)


def holm_bonferroni(p_values: Sequence[float]) -> np.ndarray:
    """Step-down Holm-Bonferroni adjusted p-values (Holm, 1979)."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    order = np.argsort(p)
    adjusted_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted_sorted[rank] = running_max
    out = np.empty(m, dtype=np.float64)
    out[order] = adjusted_sorted
    return out
