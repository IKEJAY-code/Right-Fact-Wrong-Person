#!/usr/bin/env python3
"""Verify headline statistics across all 10 models directly from released data/ artifacts.

Zero external dependencies (pure Python standard library).

Usage:
    python3 scripts/verify_paper_tables.py
"""

import csv
import json
import math
from pathlib import Path
from typing import Sequence

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_csv(name: str):
    with (DATA_DIR / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den


def main() -> None:
    master = load_csv("unified_10models_master_overview.csv")
    holm = load_csv("pooled_10models_110_primary_holm_tests.csv")
    cross = load_csv("cross_paradigm_editing_10models.csv")
    hard = load_csv("stage2_hard_blocking_10models.csv")
    attn = load_csv("after_edit_btoq_and_attn_shift_10models.csv")
    geom = json.loads((DATA_DIR / "v_fixed_geometry_10models.json").read_text(encoding="utf-8"))

    print("=== 1. Table 1 / Main Spillover & Repair Audit (400-pair held-out test set) ===")
    total_spill = sum(int(r["conf400_C_strict_spill"]) for r in master)
    total_1st = sum(int(r["conf400_C_afirst_spill"]) for r in master)
    total_2nd = sum(int(r["conf400_C_bfirst_spill"]) for r in master)
    stage1_rep = sum(int(r["conf_P2_Mstar_repair"]) for r in master if int(r["conf400_C_strict_spill"]) > 0)
    print(f"  Strict spillovers: {total_spill} ({total_1st} Edit-1st vs. {total_2nd} Edit-2nd = {100*total_1st/total_spill:.1f}%)")
    print(f"  Stage 1 Pointer Blocking rescue: {stage1_rep}/{total_spill} ({100*stage1_rep/total_spill:.1f}%)")
    assert total_spill == 1153 and total_1st == 1143 and total_2nd == 10
    assert stage1_rep == 1111

    print("\n=== 2. 110 Pre-Registered Primary Holm-Bonferroni Tests (Fig S2) ===")
    active_tests = [r for r in holm if r["p_holm_pooled_99_active_exact"].strip() != ""]
    max_active_p = max(float(r["p_holm_pooled_99_active_exact"]) for r in active_tests)
    pass_all_110 = sum(1 for r in holm if r["p_holm_pooled_110_exact"].strip() != "" and float(r["p_holm_pooled_110_exact"]) < 0.05)
    print(f"  Active 9-model tests (99/99): max pooled Holm p = {max_active_p:.2e}")
    print(f"  All 10-model tests passing pooled Holm p < 0.05: {pass_all_110}/110")
    assert len(holm) == 110 and len(active_tests) == 99 and max_active_p <= 2.45e-4
    assert pass_all_110 == 103

    print("\n=== 3. 3D Steering Geometry & Swap Norm-Ratio Correlations (§6.1 & §6.3) ===")
    ratios, swaps3, swaps5 = [], [], []
    for mk, m in geom["models"].items():
        ratios.append(float(m["concat_topK"]["ratio_2nd_over_1st"]))
        curve = {float(pt["alpha"]): pt for pt in m["swap_dose_curve"]}
        swaps3.append(int(curve[3.0]["exact_swap"]))
        swaps5.append(int(curve[5.0]["exact_swap"]))
    r3 = pearson_r(ratios, swaps3)
    r5 = pearson_r(ratios, swaps5)
    print(f"  10-model norm ratio vs. alpha=+3 exact swaps: r = {r3:.3f}")
    print(f"  10-model norm ratio vs. alpha=+5 exact swaps: r = {r5:.3f}")
    assert abs(r3 - (-0.855)) < 0.005 and abs(r5 - (-0.811)) < 0.005

    print("\n=== 4. Cross-Paradigm Editing Audit (Table A3 / Fig 8) ===")
    for name, b_col, a_col in [
        ("ROME", "rome_spill_before", "rome_spill_after_stage2"),
        ("MEMIT", "memit_spill_before", "memit_spill_after_stage2"),
        ("AlphaEdit", "alphaedit_spill_before", "alphaedit_spill_after_stage2"),
    ]:
        before = sum(int(r[b_col]) for r in cross)
        after = sum(int(r[a_col]) for r in cross)
        print(f"  {name:9s}: {before} -> {after} ({100*(before-after)/before:.1f}% drop)")
    for name, s1, s2, rep, tot in [
        ("CAA", "caa_spill_1st", "caa_spill_2nd", "caa_two_stage_repaired", "caa_spill_total"),
        ("3-shot IKE", "ike3_spill_1st", "ike3_spill_2nd", "ike3_two_stage_repaired", "ike3_spill_total"),
        ("0-shot text", "zeroshot_spill_1st", "zeroshot_spill_2nd", "zeroshot_two_stage_repaired", "zeroshot_spill_total"),
    ]:
        c1 = sum(int(r[s1]) for r in cross)
        c2 = sum(int(r[s2]) for r in cross)
        cr = sum(int(r[rep]) for r in cross)
        ct = sum(int(r[tot]) for r in cross)
        print(f"  {name:11s}: {c1}:{c2} -> {cr}/{ct} repaired ({100*cr/ct:.1f}%)")

    print("\n=== 5. Stage 2 Hard Blocking & Attention Shift Audit (Table A4) ===")
    cond_rep = sum(int(r["topk_cond_repair"]) for r in hard)
    rand_rep = sum(int(r["randk_cond_repair"]) for r in hard)
    uncond_loss = sum(int(r["uncond_s1_A_first_src_loss"]) for r in hard)
    mean_dist = 100.0 * sum(float(r["w_sent1_distinct"]) for r in attn) / len(attn)
    mean_same = 100.0 * sum(float(r["w_sent1_same"]) for r in attn) / len(attn)
    mean_edit = 100.0 * sum(float(r["w_sent1_edited"]) for r in attn) / len(attn)
    mean_steer = 100.0 * sum(float(r["w_sent1_steered"]) for r in attn) / len(attn)
    uned_same = sum(int(r["uned_blk_all_same_correct"]) for r in attn)
    uned_dist = sum(int(r["uned_blk_all_distinct_correct"]) for r in attn)
    print(f"  Conditional Top-K* hard block: {cond_rep}/{total_spill} ({100*cond_rep/total_spill:.1f}%) vs. random {rand_rep}/{total_spill} ({100*rand_rep/total_spill:.2f}%)")
    print(f"  Unconditional Sent. 1 block Ask-1st source loss: {uncond_loss}/2000 ({100*uncond_loss/2000:.1f}%)")
    print(f"  Mean Top-K* w(\"is\", Sent. 1): Distinct {mean_dist:.1f}% -> Same {mean_same:.1f}% ({mean_same/mean_dist:.2f}x); Edit {mean_edit:.1f}% -> 3D {mean_steer:.1f}%")
    print(f"  Unedited direct-masking accuracy: Same {uned_same}/2000 ({100*uned_same/2000:.1f}%) vs. Distinct {uned_dist}/2000 ({100*uned_dist/2000:.1f}%)")
    assert cond_rep == 1016 and rand_rep == 9 and uncond_loss == 1644
    assert uned_same == 1993 and uned_dist == 688

    print("\nALL PAPER TABLE ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
