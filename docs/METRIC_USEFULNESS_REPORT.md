# docs/METRIC_USEFULNESS_REPORT.md
# Real Input VALIDATED Tier — Metric Usefulness Audit
# Date: 2026-03-10

This document audits the usefulness and robustness of the bridge's Stage 4 real-artifact descriptor metrics. While the bridge correctly executes and distinguishes inputs deterministically, a software descriptor is only useful if its inter-candidate separation is larger than its intra-candidate noise.

---

## 1. Audit Methodology

- **Artifacts used:**
  - `candidate_01_diamond_2d_s1127` (overall rank 1)
  - `candidate_02_diamond_2d_s1045` (overall rank 2)
  - `baseline_uniform_channel_ctrl` (G5 negative control)
  - `baseline_single_obstruction_ctrl` (G6 positive control)
- **Sweep policy:** `z`-axis (transverse flow cross-section) at indices `10, 15, 20, 25, 30, 35, 40` out of 50.
- **Constraints:** Metrics derived ONLY from Bridge Stage 4 fields (vx, vy, vz). No upstream edits.

---

## 2. Summary of Slice Variation

The following statistics measure metric variance *within* a single candidate (across 7 slices) vs. difference *between* candidates (averaged across slices).

| Metric | Cand01 Range (span) | Cand02 Range (span) | Slice StdDev | Mean Diff btwn Cands | Signal-to-Noise |
|---|---|---|---|---|---|
| `solid_fraction` | 0.428 – 0.457 (0.029) | 0.418 – 0.448 (0.030) | ~0.009 | **0.008** | **< 1** |
| `theta_std` (rad) | 1.766 – 1.815 (0.049) | 1.762 – 1.819 (0.056) | ~0.017 | **0.002** | **< 0.2** |
| `grad_mean` (rad/px) | 0.918 – 0.968 (0.050) | 0.900 – 0.965 (0.065) | ~0.017 | **0.005** | **< 0.3** |

### Key Finding: Slice-Sensitivity Dominates Inter-Candidate Separation

For the two tested diamond TPMS geometry seeds:
- The variation of `theta_std` depending on *which slice is selected* (±0.049 rad span) is roughly **20 times larger** than the mean difference between the two configurations (~0.002 rad).
- The metrics do not monotonically separate the candidates across the tested z-range. For example, `theta_std` is higher for cand01 at z=20, but higher for cand02 at z=25.
- Therefore, for these specific TPMS candidates, a single 2D slice is not a reliable structural proxy for holistic 3D manifold differences. The choice of `z` index determines the relative ranking.

---

## 3. Metric Classification Table

Based on the audit of these candidates, the current bridge-local summary metrics are classified as follows:

| Metric | Classification | Justification |
|---|---|---|
| **`transverse_max_ratio`** | **KEEP** | Robust numerical validity check for undefined/zero transverse flow (G5 pass). |
| **`n_solid`, `n_active`** | **KEEP** | Structural metadata that correctly scales with porosity. Essential for data sanity. |
| **`theta_std`** | **WEAK** | Successfully separates strong controls (uniform=0.0 vs obstruction=1.79). Fails to stably separate the two TPMS variants across the slice set (SNR < 0.2). |
| **`theta_mean`** | **UNSTABLE** | Fluctuates near 0 based on slice phase relative to symmetrical flow splitting. |
| **`grad_mean`** | **WEAK** | Dominated by slice noise for these candidates (span 0.050 vs mean diff 0.005). |
| **`low_signal_fraction`**| **NOT_USEFUL_YET** | Floor threshold (1e-6) subsumes relative threshold (1%) for current artifacts. |

---

## 4. Conclusions and Demotion Policy

1. **Single-slice metrics are demoted and blocked for 3D TPMS ranking (`VALIDATED`):**
   - In the Stage 4 diamond audit above, single-slice `theta_std` (SNR < 0.2) and `grad_mean` (SNR < 0.3) are dominated by slice-to-slice phase noise rather than inter-candidate separation.
   - Across 18 equal-pumping-power candidates (`benchmark_topobridge_value.json`), standalone TopoBridge descriptors predict unseen hotspot temperature poorly (LOFO MAE = 19.372 K, Spearman rho = 0.3662), while TPMS slice-to-slice SNR remains below 1.0 (`theta_std` SNR = 0.646, `grad_mean` SNR = 0.889).
   - By contrast, simple wetted surface area (`wetted_area_cm2`) correlates strongly with hotspot temperature (Spearman rho = -0.8989) and selects the top candidate (`diamond_p3_t00`, 89.484 K) with 0.0 K gain from TopoBridge.
   - **Hard guardrail:** Single-slice `theta_std` and `grad_mean` must NEVER rank 3D TPMS candidates, and standalone TopoBridge ranking is blocked in all automated candidate selection workflows.
2. **Retain `transverse_max_ratio` as a numerical validity check (`VALIDATED`):**
   - `transverse_max_ratio` (`src/topobridge/encode/field_to_signature.py`) is retained as a numerical validity check for zero-transverse-flow inputs (`< 1e-5` indicates machine-epsilon transverse noise). It is NOT a physical performance metric or vortex-charge indicator.
3. **Primary physical baseline is mandatory (`IMPLEMENTED`):**
   - Candidate selection MUST compute and rank candidates using the 3-feature physical baseline (`wetted_area_cm2`, `porosity`, `log10_r_h`) first, with zero dependency on single-slice TopoBridge outputs.
4. **Multi-slice TopoBridge is demoted to a gated secondary ranker (`IMPLEMENTED` / `HYPOTHESIS`):**
   - Multi-slice axial stack aggregation (`tb_stack_theta_std_mean`, `tb_stack_grad_mean`, `tb_stack_trans_ratio_mean`) is supported deterministically via `encode_field_stack` and `topobridge stack`, with explicit provenance metadata.
   - Secondary multi-slice TopoBridge ranking **defaults to disabled** in all selection workflows.
   - **Navier-Stokes CHT LOFO promotion gate criteria (ALL required before enabling secondary ranking):**
     1. **Solver fidelity:** Evaluated on resolved **Navier-Stokes CHT** fields (`solver_fidelity == "navier_stokes_cht"`). Current surrogate-field benchmark gains (+1.099 K vs the 3-feature baseline; LOFO MAE 9.055 K -> 8.212 K; LOFO Spearman rho 0.8328 -> 0.9463) come from surrogate fields and **do NOT satisfy** the promotion gate.
     2. **Positive global regret gain vs both baselines:** Under matched regularized regression and strict leave-one-family-out (LOFO) splits, `W(without) - W(with) > 0.0 K` against BOTH the 3-feature baseline (`wetted_area_cm2`, `porosity`, `log10_r_h`) AND `wetted_area_cm2` alone.
     3. **Improved ranking correlation:** LOFO Spearman rho strictly improves over the 3-feature baseline.
     4. **Zero worst-family regression:** `0.0 K` worst-family regret regression relative to both the 3-feature baseline and `wetted_area_cm2` alone.
     5. **TPMS slice-to-slice SNR > 1.0:** After axial averaging, TPMS slice-to-slice SNR must exceed `1.0` for both `theta_std` and `grad_mean`; otherwise angle descriptors remain disabled for TPMS ranking.
5. **Claim-tier guardrails preserved (`NOT_PROVEN`):**
   - Bridge descriptors are geometric angle/gradient statistics only. They are NOT vortex charges, winding numbers, or TopoStream tokens, and no physical or hardware validation is claimed.

**Final Action:** Single-slice TopoBridge metrics are demoted to per-slice descriptive/validity diagnostics only. Automated candidate selection uses the 3-feature physical baseline (`wetted_area_cm2`, `porosity`, `log10_r_h`), and multi-slice TopoBridge remains disabled by default unless a Navier-Stokes CHT LOFO benchmark artifact passes every promotion gate threshold.
