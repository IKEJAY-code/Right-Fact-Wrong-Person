<div align="center">

# Right Fact, Wrong Person: Tracing Shared-Source Retrieval Across Model Scales and Architectures

**YuJie Huang**<sup>1</sup>, **WenWu He**<sup>1,2,&dagger;</sup>, **Zhuo-Xu Cui**<sup>3,4,&dagger;</sup>

<sup>1</sup>School of Computing and Data Science, Fujian University of Technology &middot;
<sup>2</sup>Fujian Provincial Key Laboratory of Big Data Mining and Applications<br/>
<sup>3</sup>Shenzhen Institutes of Advanced Technology, Chinese Academy of Sciences &middot;
<sup>4</sup>Guangdong Provincial Key Laboratory of Multimodality Non-Invasive Brain-Computer Interfaces

[![arXiv](https://img.shields.io/badge/arXiv-2612.01038-b31b1b.svg)](https://arxiv.org/abs/2612.01038)
[![PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](https://arxiv.org/pdf/2612.01038)
[![Project Page & Video](https://img.shields.io/badge/🤗%20Space-Project%20Page%20%26%2072s%20Video-2563EB.svg)](https://huggingface.co/spaces/IKEJAY/Right-Fact-Wrong-Person)
[![HF Dataset](https://img.shields.io/badge/🤗%20Dataset-10--Model%20Audit-FFD21E.svg)](https://huggingface.co/datasets/IKEJAY/Right-Fact-Wrong-Person)
[![HF Daily Paper](https://img.shields.io/badge/🤗%20Papers-2612.01038-orange.svg)](https://huggingface.co/papers/2612.01038)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

> **🎬 Watch the 72-Second Animated Explainer Video** on our interactive [**Hugging Face Project Page**](https://huggingface.co/spaces/IKEJAY/Right-Fact-Wrong-Person)!

<p align="center">
  <img src="assets/fig1_teaser.png" alt="Overview of Shared-Source Pointer Retrieval" width="100%"/>
</p>

## Highlights

When an LLM answers accurately about two people sharing a fact (*"Amanda is from Russia. Ivy is from Russia."*), behavioral evaluation silently assumes it read each person independently. Across **10 open-weight models (4B–32B; Qwen3, Gemma3, Qwen2.5, and hybrid GatedDeltaNet Qwen3.5)**, updating **only Amanda** to France causes nine models to misreport **"Paris"** for the unchanged partner Ivy (*spillover*):

- **99.1% one-way order asymmetry** (`1,143` vs. `10` strict spillovers across 4,000 test pairs): spillover occurs almost exclusively when Amanda precedes Ivy in context.
- **97.8% intact local memory (`1,128/1,153`)**: zero-shot `JacobianLens` workspace probes show Ivy's own token still encodes `"Russia"` right up to layer `L-2` (`0.0%` flipped in 6/9 active models).
- **Stage 1 Pointer Blocking (`≤ L_write`)**: `<0.9%` sparse **Early Pointer Heads** write an unprompted `same/shared` vocabulary cue onto Ivy's token *before any edit*; blocking just `5–20` early heads rescues **96.4% (`1,111/1,153`)** of spillovers.
- **Stage 2 3D Query Steering (`> L_write`)**: `8–20` sparse **Late Readout Heads** (strictly softmax layers even in hybrid `Qwen3.5`) steer the final `"is"` query along a pure **3D positional subspace**. Adding four frozen, unedited 3D steering vectors repairs up to **100%** with `0` source loss; reversing the same axis swaps distinct-country answers bidirectionally in up to **99.5% (`398/400` in Qwen3.5-9B)**.
- **Zero-shot double dissociation across 6 real editors**: the frozen circuit transfers without retuning to **ROME, MEMIT, AlphaEdit, CAA, 3-shot IKE, and 0-shot updates**, with Stage 2 dominating real-entity weight edits (`0/1,755` source losses) and position-invariant Stage 1 dominating 3-shot IKE (up to `100%` in `Qwen3`).

---

## 10-Model Headline Results (400-Pair Held-Out Test Set)

| Model | Arch. (`L / d`) | `L_write` | Gini | Spill (`/400`) | `1st:2nd` | Stage 1 `M*` Repair | 3D `K=1` | 3D `K*` Repair | Two-Stage (`/400`) | Swap (`α=+5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-4B** | 36L / 2560 | L19 (53%) | .948 | 171 | 171:0 | 170 (99%, 20) | 20 (12%) | **53** (31%, 16) | **399** | 313 |
| **Qwen3-8B** | 36L / 4096 | L19 (53%) | .954 | 156 | 156:0 | 152 (97%, 5) | 87 (56%) | **139** (89%, 12) | **400** | 374 |
| **Qwen3-14B** | 40L / 5120 | L21 (52%) | .949 | 110 | 109:1 | 109 (99%, 12) | 15 (14%) | **93** (85%, 20) | **386 (400)** | **387** |
| **Qwen3-32B** | 64L / 5120 | L45 (70%) | .942 | 100 | 100:0 | 100 (100%, 20) | 6 (6%) | **93** (93%, 16) | **396 (400)** | 327 |
| **Gemma3-4B-IT** | 34L / 2560 | L11 (32%) | .901 | 0 | 0:0 | — (1) | — | — (1) | **397** | 8 |
| **Gemma3-12B-IT** | 48L / 3840 | L20 (42%) | .939 | 191 | 189:2 | 188 (98%, 12) | 83 (43%) | **151** (79%, 20) | **397 (400)** | 343 |
| **Gemma3-27B-IT** | 62L / 5376 | L25 (40%) | .961 | 48 | 48:0 | 48 (100%, 5) | 30 (62%) | **43** (90%, 12) | **400** | 96 |
| **Qwen2.5-7B** | 28L / 3584 | L17 (61%) | .908 | 63 | 56:7 | 56 (89%, 5) | 21 (33%) | **63** (100%, 20) | **372 (374)** | 340 |
| **Qwen3.5-4B** | 24Lin+8Std | L11 (34%) | .889 | 180 | 180:0 | 170 (94%, 8) | 24 (13%) | **47** (26%, 8) | **395 (399)** | 276 |
| **Qwen3.5-9B** | 24Lin+8Std | L12 (38%) | .885 | 134 | 134:0 | 118 (88%, 5) | 29 (22%) | **67** (50%, 12) | **393 (394)** | **398 (99.5%)** |

---

## Repository Structure

```text
Right-Fact-Wrong-Person/
├── data/                                    # Audited 10-model CSV & JSON artifacts (mirrored on HF Datasets)
│   ├── unified_10models_master_overview.csv # 10 models × 87 metrics (Tables 1, A1, A2)
│   ├── pooled_10models_110_primary_holm_tests.csv # All 110 pre-registered Holm-Bonferroni tests (Fig S2)
│   ├── cross_paradigm_editing_10models.csv  # 6-editor zero-shot transfer audit (Table A3, Fig 8)
│   ├── stage2_hard_blocking_10models.{csv,json}   # Stage 2 hard-blocking controls (Table A4)
│   ├── after_edit_btoq_and_attn_shift_10models.{csv,json} # Late Ivy Control & attention-shift audit (Table A4)
│   └── v_fixed_geometry_10models.json       # 3D positional geometry & α∈[-3,+5] swap dose curves (Fig 7c)
├── src/shared_source_pointer/               # Clean core reference implementation
│   ├── prompts.py                           # Box 1 two-person & 4-person slot prompt builders
│   ├── steering_3d.py                       # Eq. (3) 3D affine hull → S_k, Π_k, v_fixed, forward/reverse steering
│   └── metrics.py                           # Spillover margin M_B, Eq. (2) faithfulness, Holm-Bonferroni
├── scripts/
│   ├── verify_paper_tables.py               # Instant CPU audit verifying Tables 1, A3, A4, 110 Holm tests & correlations
│   └── plot_fig7c_swap_curves.py            # Reproduces Figure 7c directly from data/v_fixed_geometry_10models.json
└── assets/                                  # High-resolution paper figures (Fig 1–8, S1–S2)
```

> **Release Status:** All 10-model quantitative audit artifacts, core 3D positional steering & prompt-cohort modules, table verification scripts, and figure reproduction scripts are released now. The full multi-GPU NNsight + ROME/MEMIT/AlphaEdit/CAA/IKE experiment runner harness is undergoing final cleanup and will be added in the upcoming code update.

---

## Quickstart (Verify All Headline Paper Numbers in <1s)

```bash
git clone https://github.com/IKEJAY-code/Right-Fact-Wrong-Person.git
cd Right-Fact-Wrong-Person
pip install -r requirements.txt

# 1. Independently verify Tables 1, A3, A4, 110 Holm tests, and 3D swap correlations
python3 scripts/verify_paper_tables.py

# 2. Reproduce Figure 7c (10-model reversed 3D query steering swap curves)
python3 scripts/plot_fig7c_swap_curves.py --out fig7c_reproduced.png
```

---

## Key Mechanism Figures

<details>
<summary><b>Click to expand Figures 6, 7, and 8 (3D Subspace, Bidirectional Swapping, Cross-Paradigm Double Dissociation)</b></summary>
<br/>
<p align="center"><img src="assets/fig6_3d_subspace_explainer.png" alt="Figure 6: 3D Subspace Construction" width="96%"/></p>
<p align="center"><img src="assets/fig7_3d_repair_decomp_swap.png" alt="Figure 7: Repair, Decomposition, and Bidirectional Swapping" width="96%"/></p>
<p align="center"><img src="assets/fig8_cross_paradigm_editing.png" alt="Figure 8: Cross-Paradigm Knowledge Editing" width="96%"/></p>
</details>

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{huang2026rightfact,
  title   = {Right Fact, Wrong Person: Tracing Shared-Source Retrieval Across Model Scales and Architectures},
  author  = {Huang, YuJie and He, WenWu and Cui, Zhuo-Xu},
  journal = {arXiv preprint arXiv:2612.01038},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.01038}
}
```
