# SYNTHESIS — MSSP major revision, evidence base from experiments E1–E8

**Scope.** Consolidation of eight completed experiment agents (E1–E8) plus an independent audit of
every file in `./results/`. All numbers below were read from, or recomputed from, the saved CSV/JSON
artefacts. Where an agent's prose is **not** supported by a saved file, this is flagged explicitly
in §0.3. Two findings in this document are **new at the synthesis level** (F and G, §0.2) and were
not reported by any single agent.

Total evidence base: ~1,000 trained networks across 8 scripts, 10 real units (6 PRONOSTIA
Learning_set bearings, 4 NASA cells) plus 2 synthetic physics settings × 5 noise levels.

---

## 0. Audit of the evidence base

### 0.1 What is internally consistent (good news)

The harness is deterministic and the evidence base cross-validates itself:

| Cross-check | Result |
|---|---|
| 6-bearing LSTM oracle-β numbers (linear 0.5075/0.1598, fisher 0.2063/0.2419) | reproduced **identically to 4 d.p.** by 5 independent scripts: `e2_summary.json`, `e5_group_means.csv`, `e6_arm_summary_all.csv`, `e7_bearing_runs.csv`, `e8_nn_summary.csv` |
| E1's Arm-C (EoL-truncated) refitted (α_b, b) | reproduced **exactly** by E7's independent `B_threshold @ eol_frac=0.80` fits: (1.353, 2.243)/(0.001, 1.091)/(2.602, 2.247)/(0.001, 0.994), R²=0.969/0.902/0.985/0.895, n_test=22/10/29/14 |
| E4 `lstm/submitted` B0005, B0018 | identical to E8 `B_paper` for the same cells (imp_label 56.458/71.220, imp_tau −88.628/−83.729) |
| E7 `A_record @ 0.80` B0018 LSTM | identical to E4 `lstm/fitted` B0018 (+38.7495% / −79.4528%) |
| g\* ≡ y\* under homoscedastic noise | verified **five times independently**: E2 7.5e-06, E3 1.5e-06 / 2.4e-06, E5 ≤4.0e-05, E7 7.5e-06, E8 (analytic) |
| Submitted-paper reproduction | Bearing1_1 LSTM linear rmse_label 0.6104 (paper 0.610); condition β {6.00, 1.50, 5.3216}; Δ {0.1603, 0.0119, 0.1461} — all on disk in `e0_bearing_params.csv` |

### 0.2 NEW findings at the synthesis level

#### FINDING F (new, decisive) — the submitted battery CVI is a **divergent integral**, not a mis-calibrated number

E1 (`e1_battery_params_submitted_vs_fitted.csv`) reports submitted CVI = **4.65 / 5.69 / 6.15 / 7.82**.
E8 (`e8_geometry.csv`) reports submitted CVI = **5.12 / 6.42 / 7.07 / 9.30** for the *same*
parameters. Both files are correct computations. They disagree because CVI = std(I)/mean(I) **does
not converge** for the submitted parameters, and the two agents used different τ grids (E1: 500
points = `fl.TAU`; E8: 1000 points = `fl.TAU_FINE`).

Mechanism (verified numerically and analytically): for the stretched exponential,
I(τ) ∝ τ^(2b−2), so E[I] converges iff b > 0.5 but **E[I²] ∝ τ^(4b−4) diverges iff b < 0.75**.
All four submitted b are 0.65, 0.68, 0.70, 0.72 — **every one below 0.75**. Hence
Var(I) = +∞ and the population CVI is **+∞** for all four cells.

Measured grid dependence (B0018, worst case): mean(I) is stable at 6.60–6.64 while std(I) grows
without bound.

| grid n | 200 | 500 | 1000 | 2000 | 5000 | 20000 | 50000 |
|---|---|---|---|---|---|---|---|
| CVI B0005 | 4.759 | **5.695** | 6.421 | 7.166 | 8.188 | 9.838 | — |
| CVI B0006 | 4.012 | **4.649** | 5.119 | 5.580 | 6.184 | 7.099 | — |
| CVI B0007 | 5.015 | **6.146** | 7.067 | 8.050 | 9.462 | 11.892 | — |
| CVI B0018 | 6.098 | **7.817** | 9.305 | 10.981 | 13.536 | 18.312 | 22.223 |

The **fitted** parameters (all b = 1.45–2.86 > 1) give a grid-stable CVI: B0005 1.299→1.294,
B0006 1.573→1.568, B0007 1.092→1.087, B0018 1.094→1.090 across n = 200 → 20000 (drift < 0.5 %).
Power-law bearings (β ≥ 1.5 > 0.75) are also stable (β=6: 2.1822–2.1829 across n = 200 → 20000).

**Consequence.** The manuscript's headline "CVI ∈ [4.65, 7.82] (all Regime 3)" is not merely
5× too large — it is a discretisation artefact of a quantity that has no value. The Regime-3
assignment of the batteries is void, and the CVI diagnostic itself needs an admissibility
condition (b > 0.75 for the stretched exponential; β > 0.75 for the power law) stated in the paper.
Note that the Fisher **label** g\* is unaffected — it integrates √I, which is integrable —
so g\*(0.7) is stable to 5 d.p. across grids. Only the CVI *diagnostic* is ill-posed.

#### FINDING G (new) — exactly **one** configuration in the entire evidence base beats a no-skill predictor in label-invariant space

The no-skill reference is the best constant-τ predictor on each unit's own test window
(computed here from `fl.build_dataset` τ grids; oracle-informed, so a *lower bound* on skill):

| unit | rmse_τ of best constant | best 3-seed mean **anywhere** | winning configuration | beats no-skill? |
|---|---|---|---|---|
| Bearing1_1 | 0.0860 | 0.0888 | LSTM + Fisher, oracle/LOO β=6 (E2) | no, −3.2 % |
| Bearing1_2 | 0.0849 | 0.0883 | LSTM + Fisher, per-unit NLS β=38.71 (E8 C_bestfit) | no, −4.1 % |
| Bearing2_1 | 0.0850 | 0.1409 | LSTM + linear + equivariant physics residual λ=1 (E5) | no, −65.7 % |
| Bearing2_2 | 0.0849 | 0.1210 | Transformer + Fisher, oracle β=1.5 (E4) | no, −42.5 % |
| **Bearing3_1** | 0.0837 | **0.0548 ± 0.0062** | **Transformer + Fisher, oracle β=5.32 (E4)** | **YES, +34.5 %** |
| Bearing3_2 | 0.0858 | 0.1502 | LSTM + PW-linear Rmax=0.8 (E6) | no, −75.1 % |
| B0005 | 0.0726 | 0.0749 | LSTM + linear + anchor residual λ=10 (E5 PINN) | no, −3.1 % |
| B0006 | 0.0726 | 0.0759 | LSTM + linear + anchor residual λ=10 (E5 PINN) | no, −4.6 % |
| B0007 | 0.0726 | 0.0794 | LSTM + linear + anchor residual λ=10 (E5 PINN) | no, −9.4 % |
| B0018 | 0.0683 | 0.1188 | LSTM + linear + anchor residual λ=1 (E5 PINN) | no, −73.9 % |

(Best 3-seed mean = minimum over every (unit, configuration) cell with ≥3 seeds in
`e2_runs.csv`, `e4_runs.csv`, `e5_runs_all.csv`, `e6_runs_all.csv`, `e7_bearing_runs.csv`,
`e7_battery_runs.csv`, `e8_nn_runs.csv`.)

The single winner is **Bearing3_1 + Transformer encoder + Fisher label**: rmse_τ = 0.0548 ± 0.0062
(3 seeds, `e4_runs.csv`, per-seed 0.0605/0.0556/0.0482) versus 0.0837 for the constant. The same
unit with the **linear** label and the same Transformer gives 0.1253 — worse than the constant. So
the one place where the framework demonstrably works, it works *and* requires the modern backbone.

Every other cell loses to a constant: all 18 E8 arm-unit cells (agent-reported, confirmed), all
Protocol-A cells in E3 (0.1405–0.1618 vs 0.0798), all battery cells in every experiment, all
LSTM/CNN/TCN bearing cells, and every PINN arm (best battery PINN, B0005 λ=10: 0.0749 vs 0.0726).

This is simultaneously the paper's biggest exposure and its one genuinely defensible positive result.

### 0.3 Agent claims NOT supported by the saved files

| Claim | Status |
|---|---|
| **E1 items 2/3/5** (`e1_battery_runs_all.csv`, `e1_battery_table3_replacement.csv`, `e1_battery_by_arch.csv`, `e1_battery_eoltrunc_params.csv`, `e1_battery_summary.json`, `e1_battery_oracle_*.csv`, `figures/e1_battery_*.pdf`) | **ABSENT from disk.** Only `e1_battery_params_submitted_vs_fitted.csv` and `e1_battery_saturation_diagnostic.csv` exist. No E1 trained-model RMSE exists. |
| E1 oracle bound "+80.2 % to +90.9 %" | **VERIFIED indirectly** — recomputable from `e1_battery_saturation_diagnostic.csv`: (0.14261−0.02002)/0.14261 = **+85.96 %** (B0005), **+80.15 %** (B0006), **+84.56 %** (B0007), **+90.90 %** (B0018). Agent quoted 85.98/80.16/84.57/90.92 (rounding only). Claim stands. |
| E1 Arm-C parameters and n_test | **VERIFIED** via E7's independent refits (§0.1). |
| E1 "linear label mean over τ≥0.70 = 0.1228 (0.1145 for B0018)" | **NOT in any file.** Continuum mean over τ≥0.70 is 0.1497; RMS over the actual discrete test window is 0.1426 (saved). 0.1228 is presumably the arithmetic mean over discrete test τ. Use the saved RMS values instead. |
| E1 CVI 4.65–7.82 vs E8 CVI 5.12–9.30 (same params) | **BOTH on disk and mutually contradictory.** Resolved by FINDING F — the quantity diverges. Do not quote either. |
| E8 "bearings: linear R² −8.28 to −46.18; exp −6.07 to −46.19; logistic −0.086 to +0.866" | **WRONG vs `e8_fits.csv`.** Actual: linear −46.179 … **+0.070**; exp −46.192 … **+0.070**; logistic **−2.271** … +0.866. (Bearing2_2 linear/exp R² = +0.070; Bearing2_1 logistic R² = −2.271.) Power (−2.091…+0.725) and stretched (−2.091…+0.730) as reported. Conclusions unaffected. |
| E8 "dAIC B0007 = 8.99" | File says 9.016. Trivial. |
| E4 "Wilcoxon p = 0.03125 for lstm/attn/tcn on batteries-submitted" | File shows **all four** archs at 0.03125 including cnn. Understated, not overstated. |
| E2 "paired-t p = 0.005–0.021" | File: 0.0047–0.0208. Fine. |
| FINDING C as previously stated ("Rmax ≤ 0.30 needed for PW-linear to differ inside the test window") | **Slightly wrong.** `e6_sample_overlap.csv`: frac_test_modified = 0.000 at Rmax = 0.9…**0.3**, and 0.309–0.328 only at Rmax = **0.2**. The break point is τ = 1−Rmax, so Rmax must be **strictly < 0.30**; empirically only Rmax = 0.2 modifies any test target. |
| Averaging convention | E2/E6 report the 6-bearing Fisher-vs-linear rmse_label gain as **+57.05 %** (mean of per-unit gains); E5 reports **+59.3 %** (pooled means, 0.5075→0.2063 = 59.35 %). Both on disk. The paper must pick one convention and state it. |

**Redundancy note.** E1's unfinished sweep is largely superseded: E4 covers 2 cells × 4 archs ×
{submitted, fitted}; E7 covers 4 cells × 4 thresholds × 2 anchoring conventions (LSTM); E8 covers
2 cells × {submitted, refit-same-family, best-family}. What is genuinely missing is the
submitted-parameter LSTM sweep on **B0006 and B0007** and the E1 figure.

---

## 1. Reviewer-comment coverage matrix

**Caveat.** Only nine comments (R1-1, R1-2, R1-3, R1-5, R1-6, R2-3, R2-4, R2-5, R2-6) are named in
the eight experiment briefs. The text of **R1-4, R1-7, R1-8, R2-1, R2-2, R2-7 is not present
anywhere in the evidence base**, and no experiment was assigned to them. I cannot assess their
coverage and will not guess what they say. They are listed as OPEN / UNVERIFIABLE and must be
checked against the actual reviewer letter.

| # | Topic (as inferable from the briefs) | Evidence now available | Status |
|---|---|---|---|
| **R1-1** | Can β be estimated prospectively, i.e. without the oracle full trajectory? | **E2**: 5 protocols × 6 bearings × 3 seeds, 66 trainings. Group-mean rmse_label +57.0 % (oracle) → +35.0 % (10 % of life) / +41.5 % (20 %) / **+47.2 % (LOO fleet prior, best deployable)**. 9/12 early fits return β ≡ 0 (envelope HI is a constant staircase; `e2_identifiability.csv`: n_distinct(1−hi)=1 in 9/12 windows). frac=0.05 returns None for all 6. Clamp binds 6/6 under EARLY10 and LOO. | **FULLY ADDRESSED, answer is unfavourable.** β is not identifiable prospectively; it is a fleet prior on [1.5, 6], not a fit. Residual oracle remains: τ is still built from true total life in features *and* labels under all 5 protocols. |
| **R1-2** | State the label definitions explicitly, per dataset | **E1** (§E1.0, in `e1_battery_recal.py` docstring) for batteries; **E7** (`e7_definitions.json`, `e7_summary.json:r2_5_text`) for both domains, incl. the threshold → health-scale → τ chain and the two anchoring conventions. | **FULLY ADDRESSED** — writing task, text drafted and on disk. |
| **R1-3** | Do results hold on modern architectures (Transformer/TCN)? | **E4**: 127 trainings, 4 archs. rmse_label: LSTM +42.4 %, CNN +53.7 %, **Transformer +53.9 %**, TCN +52.3 % (bearings); +63.7/+80.2/+83.7/+77.0 % (batteries). LSTM/CNN recomputed columns reproduce the published `tab:arch` to mean 0.7 / 2.9 pts. rmse_τ: only Transformer gains (+34.9 % bearings). | **PARTIALLY ADDRESSED.** Only 2 of 6 bearings and 2 of 4 cells trained; B0005/fitted has only CNN. Answer favourable in rmse_label, architecture-**dependent** in rmse_τ. |
| **R1-4** | *unknown — not in evidence base* | none | **OPEN / UNVERIFIABLE** |
| **R1-5** | Heteroscedastic noise: does the Fisher label beat the true physics curve (Corollary 3)? | **E3**: 144 nets, 2 physics × 5 noise levels × 3 seeds, 2 protocols. Mathematics verified exactly (g\*≡y\* at c=0 to 1.5e-06; ‖g\*−y\*‖₂ monotone in c; J[g\*] attains (∫√I)² to 4 s.f.). Empirically the effect **reverses sign with the physics**: power β=3 **+44.7 %** (3/3 seeds, p=0.006) vs exp α=3 **−131.9 %** (0/3, p=0.021) at c=64. Decisive control: g\* built for c=64 applied to **constant-noise** data beats y\* by **+45.6 %** — the same margin as the correct label. | **FULLY ADDRESSED, claim REFUTED.** Corollary 3's label geometry is confirmed; the predicted downstream benefit is not information-theoretic. rmse_τ across 42 cells is predicted by label geometry alone (Spearman ρ = +0.963 vs ‖g−linear‖₂, p = 2.2e-24; ρ = +0.936 vs ε·K — both re-verified here). |
| **R1-6** | Compare against a physics-informed-loss (PINN) baseline | **E5**: 243 trainings, 4 arms (A linear+MSE, B linear+physics residual λ∈{0.1,1,10}, C Fisher+MSE, D Fisher+physics residual), two residual forms (state-anchor and a consistent equivariant residual), 6 bearings + 4 cells. Tuned PINN closes **98.8 %** of the A→C rmse_label gap on bearings (0.2099 vs 0.2063) and **90.7 %** on batteries; wins outright on 3/6 bearings. In rmse_τ the PINN **beats** the Fisher label on **4/6 bearings and 4/4 cells** (5/6 and 4/4 under the generous blend inversion). Arm D is degenerate by construction (g\*≡y\* ⇒ residual = data loss); measured within 0.8–4.7 % of Arm C. | **FULLY ADDRESSED, answer unfavourable.** Also kills the orthogonality framing: the anchored PINN has closed-form fixed point (1−τ+λy\*)/(1+λ), i.e. shrinkage *toward* the Fisher label (`e5_blend_distance.csv`: RMS‖g_λ−g\*‖ = 0.400/0.364/0.200/0.036/0.004 at λ = 0/0.1/1/10/100 for β=6). |
| **R1-7** | *unknown — not in evidence base* | none | **OPEN / UNVERIFIABLE** |
| **R1-8** | *unknown — not in evidence base* | none | **OPEN / UNVERIFIABLE** |
| **R2-1** | *unknown — not in evidence base* | none | **OPEN / UNVERIFIABLE** |
| **R2-2** | *unknown — not in evidence base* | none | **OPEN / UNVERIFIABLE** |
| **R2-3** | Architecture independence (duplicate of R1-3) | **E4**, as above | **PARTIALLY ADDRESSED** (same coverage gap) |
| **R2-4** | Why does the piecewise-linear label give no benefit? | **E6**: 144 trainings + full analytic geometry, Rmax ∈ {0.9…0.2}, both definitions. Mechanism identified and quantified: |g̃′| ∈ {0, 1} is **two-valued**, so it cannot approximate |g\*′| ∝ √I = βτ^(β−1) at any Rmax (measured slope ratio |g\*′|/|g_pw′| = 0.188/1.008/2.662/6.000 at τ = 0.5/0.7/0.85/1.0 for β=6). Rmax only moves the break point; the non-flat branch always has slope exactly 1. Ranking of the three candidate mechanisms: **(iii) evaluation-window overlap ≫ (ii) clipping hits the low-information region ≫ (i) boundary condition g(0)≠1**. | **FULLY ADDRESSED, and the answer is stronger than the paper's.** But the "≤ 0.3 %" figure is falsified as an upper bound over the family: Rmax = 0.5 gives **+9.63 ± 5.11 %** and Rmax = 0.6 **+7.55 ± 1.88 %** (9/9 wins, p = 4.7e-05) in rmse_τ, where theory predicts exactly 0.00 %. |
| **R2-5** | Specify the failure-threshold criterion | **E7**: 324 trainings. Battery threshold swept over eol_frac ∈ {0.70, 0.75, 0.80, 0.85} × 2 anchoring conventions; bearing HI reconstructed 5 ways. Verbatim criterion text drafted (`e7_summary.json:r2_5_text`). | **FULLY ADDRESSED, and answering it destroys the battery block.** Claimed gain rises monotonically with threshold strictness (B0005 +21.6 → +54.6 → +75.2 → +82.1 %) and correlates with the saturated fraction of the test window at **r = +0.807 (p = 7.3e-08)**; rmse_τ correlates the other way (r = −0.768). |
| **R2-6** | Justify the chosen degradation models | **E8**: 5 families × 10 units, AIC/AICc/BIC/Akaike weights + assumption-free prospective holdout + residual autocorrelation; plus 54 trainings separating family error from parameter error. Bearings: power-law is AIC rank 1 on **5/6** and holdout rank 1 on **5/6**. Batteries: stretched exponential is AIC rank **2/5 on all four cells** (logistic knee wins, ΔAIC 5.3–17.8, w=0.93–1.00) but wins the holdout on 3/4. **Parameter error moves g\* 3×–48× further than family error** (L2 0.016–0.386 vs 0.000–0.081). Plus **E1** on the battery parameter recalibration. | **FULLY ADDRESSED, requires two concessions.** The battery family is not the AIC winner; the bearing parameters were clamped, not fitted (direct NLS gives β = 1.59–85.91, i.e. 1.06×–16.1× the paper's values). |
| **R2-7** | *unknown — not in evidence base* | none | **OPEN / UNVERIFIABLE** |

**Coverage summary.** 15 reviewer comments are numbered R1-1…R1-8 and R2-1…R2-7.
**7 fully addressed** (R1-1, R1-2, R1-5, R1-6, R2-4, R2-5, R2-6) — of which R1-2 is a pure
writing/definition task with no experiment, already drafted on disk.
**2 partially addressed** (R1-3, R2-3 — same experiment, incomplete unit coverage).
**6 unassessable** (R1-4, R1-7, R1-8, R2-1, R2-2, R2-7): no experiment was assigned and the comment
text is not present anywhere in the evidence base, so I cannot classify them as writing tasks or as
open experimental requests. **These six must be checked against the reviewer letter before
resubmission** — if any of them asks for evidence, there is currently none.
Of the addressed comments, **five produced answers that contradict the submitted manuscript**
(R1-1, R1-5, R1-6, R2-5, R2-6) and one produced an answer that is stronger than the manuscript's
but invalidates its stated number (R2-4).

---

## 2. Corrected numbers, table by table

Convention: `rmse_label` = RMSE of the prediction against the **measured** signal (what the
submitted paper reports). `rmse_tau` = RMSE after inverting the prediction through its own label
back to normalised time — label-invariant, and the only metric under which different labels are
comparable. Positive % = improvement over the linear label.

### 2.1 Table 2 replacement — cross-domain CVI / Δ diagnostic

| domain | quantity | **as submitted** | **corrected** | source |
|---|---|---|---|---|
| Bearings | β | per-condition median clamped to [1.5, 6.0] → 6.00 / 1.50 / 5.32 | clamp binds on 4/6 bearings even with full-trajectory access; per-bearing log-log fits 9.88, 25.52, 0.28, 0.67, 0.004, 10.64; **direct NLS 64.78, 38.71, 11.52, 1.59, 18.93, 85.91**; range across 5 defensible HI constructions **−0.024 … 111.04**, clamp binds **28/30** | `e0_bearing_params.csv`, `e8_beta_protocols.csv`, `e7_bearing_hi_variants.csv` |
| Bearings | CVI | 2.18 / 0.58 / 2.02 | **7.92, 6.11, 3.21, 0.65, 7.86, 9.10** per bearing under the best-fitting model (understated 1.1×–5.5×) | `e8_geometry.csv` |
| Bearings | Δ | 0.1603 / 0.0119 / 0.1461 | **0.311, 0.297, 0.227, 0.016, 0.289, 0.316** (roughly doubles) | `e8_geometry.csv` |
| Batteries | (α_b, b) | hard-coded (3.0, 0.70) (2.5, 0.72) (2.8, 0.68) (3.5, 0.65); **no goodness-of-fit reported** | fitted **(12.30, 2.857) (12.72, 1.703) (7.13, 2.452) (4.77, 1.447)**; R² 0.5138/0.8440/0.4489/0.5828 → **0.9853/0.9552/0.9907/0.9419**; SSE falls 8×–59×; shape flips **concave (b<1) → convex (b>1)** | `e1_battery_params_submitted_vs_fitted.csv` |
| Batteries | CVI | **4.65 – 7.82** | **UNDEFINED under the submitted parameters** (divergent, FINDING F: 4.01–6.10 at n=200, 4.65–7.82 at n=500, 7.10–18.31 at n=20000). Under the fitted parameters: **1.09 – 1.57**, grid-stable to <0.5 % | recomputed here; `e0_battery_params.csv`, `e8_geometry.csv` |
| Batteries | Δ | 0.1116 – 0.1487 (for α_b∈3–4, b=0.7) | submitted per-cell 0.0875–0.1431; **fitted 0.0259 – 0.1209** (up to 4.3× smaller) | `e1_battery_params_submitted_vs_fitted.csv` |
| Batteries | regime | "all Regime 3, strongest exemplar" | fitted CVI 1.09–1.57 sits **just above** the CVI>1 boundary; Theorem-2 cost ratio CVI²/4 drops from 5.4–15.3 to **0.30–0.62** (9×–25× smaller predicted effect). Under EoL-truncated τ, CVI collapses to **0.014 – 0.820** and 6/14 fits drive α_b to the lower bound (Regime 1–2, not 3) | `e7_battery_threshold_params.csv` |
| Both | admissibility | not stated | **new requirement:** CVI is finite only for b > 0.75 (stretched exponential) / β > 0.75 (power law). All four submitted battery b violate it. |

### 2.2 Table 3 replacement — cross-domain label comparison

**(a) PRONOSTIA bearings, LSTM, oracle clamped β, 6 units × 3 seeds** (`e2_per_bearing_protocol.csv`,
reproduced by E5/E6/E7/E8):

| unit | β used | rmse_label lin | rmse_label fisher | Δ% label | rmse_τ lin | rmse_τ fisher | **Δ% τ** | rmse_τ no-skill const |
|---|---|---|---|---|---|---|---|---|
| Bearing1_1 | 6.00 | 0.6104 | 0.1509 | +75.28 | 0.1606 | 0.0888 | **+44.73** | 0.0860 |
| Bearing1_2 | 6.00 | 0.5965 | 0.1859 | +68.83 | 0.1582 | 0.3423 | **−116.43** | 0.0849 |
| Bearing2_1 | 1.50 | 0.4378 | 0.3209 | +26.70 | 0.1550 | 0.1684 | **−8.67** | 0.0850 |
| Bearing2_2 | 1.50 | 0.1749 | 0.0784 | +55.18 | 0.1653 | 0.1739 | **−5.17** | 0.0849 |
| Bearing3_1 | 5.32 | 0.5873 | 0.3605 | +38.62 | 0.1657 | 0.3509 | **−111.76** | 0.0837 |
| Bearing3_2 | 5.32 | 0.6384 | 0.1414 | +77.85 | 0.1539 | 0.3271 | **−112.52** | 0.0858 |
| **mean of per-unit** | | **0.5075** | **0.2063** | **+57.05** | **0.1598** | **0.2419** | **−51.85** | 0.0850 |
| **pooled means** | | 0.5075 | 0.2063 | +59.35 | 0.1598 | 0.2419 | −51.39 | |

Fisher wins **6/6 units in rmse_label** (paired t p = 0.0088, Wilcoxon p = 0.031) and **1/6 in
rmse_τ** (p = 0.13, n.s.). *Every* cell in both columns loses to the constant predictor except
Bearing1_1's fisher arm, which loses by 3.3 %.

PW-linear (Rmax = 0.8, "paper" definition), same 6 units × 3 seeds (`e6_arm_summary_all.csv`):
rmse_label 0.5102 (**+0.12 %**, 95 % CI −1.11…+1.34, p = 0.197); rmse_τ 0.1567 (**+1.98 %**,
CI −0.69…+4.64, p = 0.173). Both indistinguishable from zero. **The published "≤ 0.3 %" must be
replaced by these intervals**, and the fair-metric point estimate is 6× the quoted figure.

Physics label: **identical** to the Fisher label on this dataset (max|g\*−y\*| = 7.5e-06). Do not
report it as a separate comparator.

**(b) NASA cells, LSTM.** No complete submitted-parameter sweep exists (E1 unfinished).
Available, per-cell:

| params | cell | rmse_label lin → fisher | Δ% label | rmse_τ lin → fisher | **Δ% τ** | no-skill const |
|---|---|---|---|---|---|---|
| **submitted** (b<1) | B0005 | 0.3590 → 0.1563 | +56.46 | 0.2487 → 0.4691 | **−88.63** | 0.0726 |
| **submitted** | B0018 | 0.3490 → 0.1004 | +71.22 | 0.2442 → 0.4487 | **−83.73** | 0.0683 |
| **submitted** | B0006, B0007 | **NOT RUN** | — | — | — | — |
| **fitted** (b>1) | B0005 | 0.3590 → 0.0888 | +75.25 | 0.2487 → 0.3191 | **−28.31** | 0.0726 |
| **fitted** | B0006 | 0.3514 → 0.1054 | +70.01 | 0.2392 → 0.5208 | **−117.73** | 0.0726 |
| **fitted** | B0007 | 0.3284 → 0.1185 | +63.92 | 0.2193 → 0.2764 | **−26.02** | 0.0726 |
| **fitted** | B0018 | 0.3490 → 0.2138 | +38.75 | 0.2442 → 0.4382 | **−79.45** | 0.0683 |
| **fitted, 4-cell mean** | | 0.3469 → 0.1316 | **+62.06** | 0.2379 → 0.3886 | **−63.39** | 0.0715 |
| **EoL-truncated τ** (self-consistent) | 4-cell mean | 0.2856 → 0.3357 | **−17.53** | 0.2891 → 0.3070 | **−6.20** | — |

Sources: `e4_runs.csv` / `e8_nn_summary.csv` (submitted); `e7_battery_improvements.csv`
(fitted = ARM A @ 0.80, and EoL-truncated = ARM B @ 0.80).

**The submitted battery rmse_label column is not a measurement.** The measured SoH is **exactly 0
across 100 % of the test window on all four cells** (`e1_battery_saturation_diagnostic.csv`:
y_obs_te max = 0, std = 0; SoH first hits 0 at τ = 0.599/0.359/0.737/0.565 while the test window
starts at τ = 0.754/0.771). Therefore rmse_label ≡ √(mean(pred²)), a constant-zero predictor
scores **exactly 0.0000**, and an oracle that merely reproduces its own label with **no training
at all** already yields **+85.96 / +80.15 / +84.56 / +90.90 %** — larger than the paper's reported
+64.0…+73.0 %. Across the wider E7 sweep, 11 of 16 (cell, threshold) combinations are 100 %
saturated.

### 2.3 Table 4 replacement — architecture independence

`e4_arch_table.csv` / `e4_extended_arch_table.csv`. **Do not mix these with the published
LSTM/CNN numbers** — the recomputed CNN column differs by up to 6.1 pts because of the seed count.

**Bearings (Bearing2_2 + Bearing3_1, oracle β, 3 seeds, n=6 runs per cell):**

| arch | rmse_label lin | rmse_label fisher | **Δ% label** | rmse_τ lin | rmse_τ fisher | **Δ% τ** | units win τ | Wilcoxon (runs) |
|---|---|---|---|---|---|---|---|---|
| LSTM | 0.3811 | 0.2194 | +42.42 | 0.1655 | 0.2624 | **−58.52** | 0/2 | 0.031 (label) |
| 1D-CNN | 0.3905 | 0.1808 | +53.70 | 0.1629 | 0.1885 | **−15.71** | 0/2 | 0.031 |
| **Transformer** | 0.4061 | 0.1871 | **+53.92** | 0.1349 | **0.0879** | **+34.86** | **2/2** | 0.031 |
| TCN | 0.3777 | 0.1800 | +52.35 | 0.1739 | 0.1640 | +5.65 | 1/2 | 0.031 |

**Batteries, submitted params (B0005 + B0018, 3 seeds):**

| arch | rmse_label lin → fisher | Δ% label | rmse_τ lin → fisher | Δ% τ |
|---|---|---|---|---|
| LSTM | 0.3540 → 0.1284 | +63.73 | 0.2465 → 0.4589 | −86.20 |
| 1D-CNN | 0.3225 → 0.0638 | +80.23 | 0.2188 → 0.2749 | −25.61 |
| **Transformer** | 0.3039 → 0.0494 | **+83.74** | 0.2005 → 0.2313 | −15.40 |
| TCN | 0.3730 → 0.0859 | +76.98 | 0.2691 → 0.3515 | −30.64 |

Batteries, **fitted** params: CNN +86.79 % label / **+0.23 % τ** (2 cells); B0018 only —
LSTM +38.75 / −79.45, Transformer +81.07 / −10.64, TCN +78.21 / +0.68.

**Reproduction of the published `tab:arch`** (4 overlapping units): LSTM computed mean +55.4 %
vs paper +56.1 % (mean |diff| 0.7 pts, max 1.9, corr +1.00); CNN computed +67.7 % vs paper +64.8 %
(mean |diff| 2.9 pts, max 6.1, corr +0.99).

**The uncomfortable row that must be added:** at fixed label, upgrading the backbone beats
upgrading the label. Bearings: Transformer + **linear** rmse_τ 0.1349 < LSTM + **Fisher** 0.2624.
Batteries: Transformer + linear 0.2005 < LSTM + Fisher 0.4589. And per-unit, the single best
tau-space result in the whole evidence base is Transformer + Fisher on Bearing3_1 (0.0548).

### 2.4 Table 5 replacement — sensitivity to physics misspecification

The submitted sensitivity argument (over-estimating β costs ≈ +4.6 %, under-estimating ≈ +55.7 %)
is computed in rmse_label and therefore measures label shape, not accuracy. Replace with:

| perturbation | rmse_label effect | rmse_τ effect | source |
|---|---|---|---|
| **Wrong family, right parameters** (best-AIC family vs paper family, both refitted) | ≤ 0.4 pts (bearings B_paper +54.21 % vs C_bestfit +54.64 %) | ≤ 0.007 absolute (Bearing3_1 C 0.1176 vs D 0.1106; B0005 C 0.3202 vs D 0.3191) | `e8_nn_improvements.csv` |
| **Right family, wrong parameters** (paper β vs per-unit NLS β) | +54.21 % vs +36.91 % — i.e. the *worse* physics scores *better* | **−77.78 % vs +33.24 %**, a 111-pt swing and a sign flip | `e8_summary.json` |
| g\* displacement, parameter error only | L2 = 0.0159 – 0.3858 (bearings), 0.1043 – 0.2817 (batteries) | — | `e8_geometry.csv` |
| g\* displacement, family error only | L2 = 0.0000 – 0.0805 (bearings), 0.0060 – 0.0081 (batteries) | — | `e8_geometry.csv` |
| β under-estimated (EARLY10/20, mostly clamped to 1.5) | +57.0 % → +35.0 / +41.5 % (retention 54.6 / 64.1 %) | −51.9 % → −27.9 / −26.7 % (i.e. **better**) | `e2_retention.csv` |
| β over-estimated by +30 % ("conservative bias") | +41.5 % → +42.8 % (+1.3 pts) | −26.7 % → −44.8 % (−18 pts; Bearing2_1 rmse_τ 0.1582 → 0.3502) | `e2_summary.json` |
| Fleet prior instead of per-unit fit (LOO) | +47.19 %, 79.1 % of the oracle gain, **no data from the test unit** | −33.35 % | `e2_retention.csv` |
| Noise-model misspecification (synthetic) | — | g\*(assume c=64) on c=0 data beats the correct y\* by **+45.6 %**; correct g\*(c=64) on c=64 data gives **+44.7 %**. Ranking invariant to the data's noise. | `e3_paired.csv` |

**Corrected sensitivity conclusion:** parameter error is **3×–48× more consequential than family
error** for the label geometry, but **rmse_label cannot detect either** (0.4 pts). The sensitivity
analysis must therefore be reported in rmse_τ, where the correct statement is: *choosing the wrong
exponent flips the sign of the benefit; choosing the wrong functional form does not matter.*

### 2.5 Additional table the paper does not currently have — PINN baseline (R1-6)

`e5_matched_bearing_T3_full.csv`, `e5_matched_battery_T3_full.csv`:

| arm | bearings rmse_label | bearings rmse_τ | batteries rmse_label | batteries rmse_τ |
|---|---|---|---|---|
| A linear + MSE | 0.5075 | **0.1598** | 0.3743 | 0.2637 |
| B linear + anchor residual, λ=0.1 | 0.4703 | 0.1966 | 0.3381 | 0.2291 |
| B λ=1 | 0.3273 | 0.3514 | 0.2193 | 0.1236 |
| **B λ=10** | **0.2099** | 0.5800 | **0.1640** | **0.0947** |
| B equivariant residual, λ=1 (3 units / 4 cells) | 0.5535 | **0.1460** | 0.4144 | 0.3024 |
| C Fisher + MSE | **0.2063** | 0.2419 | **0.1425** | 0.3978 |
| D Fisher + anchor residual, λ=1 | 0.2080 | 0.2532 | 0.1414 | 0.3969 |

Read three things off this table: (i) B λ=10 ties C on the submitted metric (98.8 % / 90.7 % of the
gap); (ii) D ≡ C, because g\*≡y\* makes the residual the data loss; (iii) the anchor residual
improves rmse_label monotonically (0.5075→0.4703→0.3273→0.2099) while monotonically **destroying**
rmse_τ (0.1598→0.1966→0.3514→0.5800), whereas the *consistent* equivariant residual does the exact
opposite (rmse_τ 0.1460 best in the table, rmse_label 0.5535 worse than baseline). That double
dissociation is the cleanest single piece of evidence that rmse_label is not a proxy for accuracy.

---

## 3. Ranked threats

Ordered by how much of the manuscript each one removes.

### T1 — CRITICAL. The battery evaluation target is identically zero on the test window; the metric is degenerate
- **Evidence.** `e1_battery_saturation_diagnostic.csv`: for all four cells y_obs_te max = 0.0,
  std = 0.0, frac_test_saturated = 1.000; SoH first reaches the clipped floor at
  τ = 0.599/0.359/0.737/0.565 (39.3 %/64.3 %/26.8 %/43.9 % of each record) while the test window is
  τ ∈ [0.754, 1.000] (n=42) or [0.771, 1.000] (n=31). `e8_baselines.csv` independently: y_obs_te
  mean = std = 0 for B0005 and B0018. `e7_battery_improvements.csv`: 11 of 16 (cell, threshold)
  combinations 100 % saturated.
- **Magnitude.** rmse_label reduces algebraically to √(mean(pred²)). Constant-zero predictor scores
  **0.0000** exactly. Oracle label reproduction with **zero training** scores **+85.96 / +80.15 /
  +84.56 / +90.90 %** — *larger* than the paper's reported +64.0…+73.0 %. So 100 % of the reported
  battery effect is explained without any model.
- **Perverse corollary.** Better physics makes the reported gain *bigger*: mean g\* over τ≥0.70 falls
  from 0.0214/0.0302/0.0236/0.0142 (submitted) to 0.0019/0.0002/0.0131/0.0180 (fitted). Verified here.
- **Handling.** **FIX or REMOVE.** Either re-anchor τ at the EoL crossing (E7 ARM B: gain becomes
  −17.5 % label / −6.2 % τ at eol_frac = 0.80; −15.1 % / −6.6 % averaged over all 14 feasible
  ARM-B configs) or delete the quantitative battery rows. Patching them with recalibrated
  RMSEs computed the same way is not an option. Disclose the constant-zero and oracle baselines.

### T2 — CRITICAL. The label-invariant metric reverses the paper's central conclusion
- **Evidence.** Bearings, 6 units × 3 seeds, replicated by 5 scripts: rmse_label +57.05 % but
  rmse_τ **−51.85 %**; Fisher beats linear on 6/6 units in label space and **1/6** in τ space
  (only Bearing1_1). Batteries: +62.1 % label / **−63.4 %** τ (fitted params, 4 cells);
  +63.7 % / **−86.2 %** (submitted, 2 cells). E7 ARM A: +48.8 % / **−55.3 %**, 1/16 configs positive.
  E8: paper physics is **−77.8 %** in τ space versus a physics-free linear label.
- **Magnitude.** The sign of the headline claim depends entirely on the metric. Two worked
  counterexamples where the two metrics order the labels **oppositely**: E3 Protocol A c=64
  (fisher +22.5 % label, −5.7 % τ); E6 pwlinear Rmax=0.4 (**+20.6 % label, −50.3 % τ** — a label
  that is constant over 85 % of the training window scores a *larger* apparent gain than anything
  the paper reports for PW-linear).
- **Handling.** **RESCOPE + DISCLOSE.** Report rmse_τ next to rmse_label everywhere; use rmse_τ for
  all cross-label claims; state explicitly that rmse_label measures agreement between the label's
  shape and the measured signal's shape, not predictive skill.

### T3 — CRITICAL (new, FINDING F). The submitted battery CVI has no value
- **Evidence.** §0.2. Analytic: E[I²] ∝ τ^(4b−4) diverges for b < 0.75; submitted b = 0.65–0.72.
  Numerical: CVI(B0018) = 6.10 / 7.82 / 9.31 / 10.98 / 13.54 / 18.31 / 22.22 at n = 200 / 500 /
  1000 / 2000 / 5000 / 20000 / 50000, with mean(I) stable at 6.60–6.64 and std(I) growing 51.6 → 147.4.
  Two saved files disagree (`e0_battery_params.csv` 4.65–7.82 at n=500; `e8_geometry.csv` 5.12–9.30
  at n=1000) purely for this reason.
- **Magnitude.** Deletes the entire high-CVI anchor of the Theorem-2 validation figure and voids the
  Regime-3 assignment. Under the fitted parameters CVI = 1.09–1.57 (grid-stable), so the battery
  points move next to the bearing cluster; the Theorem-2 cost ratio CVI²/4 falls from 5.4–15.3 to
  0.30–0.62.
- **Handling.** **FIX.** Quote only fitted-parameter CVI. Add a stated admissibility condition
  (b > 0.75 / β > 0.75) and, for the paper's own credibility, report the grid used for every
  numerical integral.

### T4 — SEVERE. No trained configuration beats a trivial constant in τ space, except one
- **Evidence.** §0.2 FINDING G, computed here over every run-level CSV (~1,000 runs). Constant-τ
  predictor: 0.0683–0.0860. Best 3-seed mean per unit: 0.0548 (Bearing3_1, Transformer+Fisher — the
  **only** winner, +34.5 %), then 0.0749 (B0005, PINN λ=10, −3.1 %), 0.0883 (Bearing1_2,
  LSTM+refit-β, −4.1 %), 0.0888 (Bearing1_1, LSTM+Fisher, −3.2 %); the remaining six units lose by
  9–75 %. Independently: E8 reports 0/18 arm-unit cells beating the constant; E3 Protocol A reports
  every model 1.76×–2.03× worse (0.1405–0.1618 vs 0.0798).
- **Magnitude.** The 70/30 in-time split leaves a test window of width 0.30 in τ on which a constant
  is very strong, so nearly all reported comparisons are between two below-no-skill methods.
- **Handling.** **DISCLOSE + FIX the protocol.** Add a no-skill row to every table. Either widen /
  relocate the evaluation window, or move to a multi-unit hold-out (E3 Protocol B), where the linear
  label reaches rmse_τ 0.0112–0.0138 against a 0.2611 constant — i.e. real learning does occur once
  the task is not pure τ-extrapolation. Lead the positive story with the one configuration that wins.

### T5 — SEVERE. β is not fitted; the clamp sets it, and it is not identifiable at all
- **Evidence.** Per-bearing raw log-log fits span 4 orders of magnitude (9.88, 25.52, 0.28, 0.67,
  0.004, 10.64); direct NLS gives 64.78, 38.71, 11.52, 1.59, 18.93, 85.91 (ratio 1.06×–16.1× the
  paper's); across 5 defensible HI constructions of the *same* records β spans **−0.024 to 111.04**
  and the [1.5, 6.0] clamp binds in **28/30** cases. Conditions 1 and 2 land *exactly* on the clamp
  bounds. Prospectively, `e2_identifiability.csv`: 9/12 early-window fits return slope **exactly 0**
  because `fl.monotone_hi` is an envelope staircase with n_distinct(1−hi) = 1 over the window;
  frac = 0.05 returns None for all 6 bearings.
- **Magnitude.** Two of five HI constructions collapse all three operating conditions to β = 1.50 and
  **erase the condition-dependent CVI ordering (2.18/0.58/2.02) that the paper's mechanism story
  rests on**. Any reviewer who re-derives β with a different Savitzky-Golay window will not
  reproduce 6.00/1.50/5.32.
- **Handling.** **RESCOPE.** State that β is a per-operating-condition **prior** on [1.5, 6.0], not a
  measurement; recommend the LOO fleet prior as the deployable procedure (79.1 % of the oracle gain,
  no test-unit data); report the HI-construction sensitivity table; justify the clamp bounds
  physically or drop the condition-wise β narrative.

### T6 — SEVERE. On the paper's datasets the "Fisher-optimal label" **is** the physics label, so Theorem 1 contributes nothing empirically
- **Evidence.** Under homoscedastic noise √I = |dy\*/dτ| and Theorem 1 integrates back to y\*
  exactly. Verified 5× independently: max|g\*−y\*| = 7.5e-06 (β = 6.00, 1.50, 5.32), 3.0e-06…4.0e-05
  (all four battery parameter sets), 1.5e-06/2.4e-06 (synthetic power/exp), and end-to-end in
  trained runs (E3: max|rmse_τ(physics) − rmse_τ(fisher_wrongnoise)| = 2.90e-04 over 36 matched runs;
  E7: agreement to 5 d.p.; here: max|rmse_label(fisher) − rmse_label(physics)| = 2.6e-06 over the
  30 E7 battery configs).
- **Magnitude.** The paper's "True Physics label within 0.3 % of Fisher, consistent with Corollary 1"
  is a **tautology, not evidence**, and the entire bearing case study demonstrates "power-law label
  beats linear label", not any benefit of the Theorem-1 construction. It also makes Arm D of the
  PINN comparison degenerate (§2.5).
- **Handling.** **RESCOPE.** Present g\* = y\* under constant σ² as an identity and a sanity check;
  merge the two label columns; move the Fisher-vs-physics comparison into the heteroscedastic regime,
  where they genuinely differ (max|g\*−y\*| = 0.065–0.238 for σ² = 0.02²(1+64τ²)).

### T7 — SEVERE. The Fisher construction's claimed heteroscedastic advantage is not information-theoretic
- **Evidence.** E3's mis-specification control: g\* built for c=64, applied to **constant-noise**
  data where Corollary 1 says y\* is optimal, beats y\* by **+45.61 ± 4.21 %** (3/3 seeds,
  p = 0.005) — essentially the **+44.74 ± 5.20 %** the *correctly specified* g\* achieves on c=64
  data. On the exponential setting the deliberately wrong label loses by −139.47 % versus the correct
  one's −131.94 %. The sign of the fisher-vs-physics effect depends on the **physics**, not the
  noise: **+44.7 %** (power β=3) vs **−131.9 %** (exp α=3) at the same c.
- **Mechanism, quantified.** rmse_τ over 42 Protocol-B cells is predicted by label geometry alone:
  Spearman ρ = **+0.963** (p = 2.2e-24) against ‖g − linear‖₂ and ρ = **+0.936** against the
  conditioning prediction ε·K (both re-verified here). The network is not noise-limited:
  `fl.build_dataset(extra='bearing')` feeds τ itself as an input feature, so in Protocol A the
  observation-noise sd rises **7.0×** (0.0203 → 0.1421) while label-space RMSE moves **1.000×**
  (0.1405 → 0.1406). Theorem 1's premise never binds.
- **Handling.** **RESCOPE C1.** Keep the mathematics (Corollary 1 to 1.5e-06; ‖g\*−y\*‖₂ monotone
  in c; J[g\*] = (∫√I)² to 4 s.f. at every c) and report the negative empirical finding. Add the
  τ-as-input-feature caveat as a limitation applying to **every** experiment in the paper, not just
  this one.

### T8 — SEVERE. A tuned conventional PINN reproduces the headline gain, and beats the proposed label on the fair metric
- **Evidence.** §2.5. Bearings: PINN λ=10 rmse_label 0.2099 vs Fisher 0.2063 (98.8 % of the gap,
  well inside the ±0.10 across-unit spread), wins outright on 3/6 units. Batteries: 0.1640 vs
  0.1425 (90.7 %). rmse_τ: PINN beats Fisher on **4/6 bearings and 4/4 cells** (5/6 and 4/4 under
  the blend inversion), and on batteries beats **both** baselines (0.0947 vs A 0.2637, C 0.3978).
- **Magnitude.** Removes the accuracy-based novelty claim entirely. Also refutes any orthogonality
  claim in one line of algebra: the anchored PINN's fixed point is (1−τ+λy\*)/(1+λ) → g\* as λ→∞.
- **Handling.** **RESCOPE the contribution** from "better accuracy" to "an exact, closed-form,
  tuning-free construction of the target a PINN only reaches asymptotically and by hyper-parameter
  search". Report the PINN wins honestly.

### T9 — MODERATE-SEVERE. The battery physics family and its physical narrative are both wrong
- **Evidence.** All four fitted b = 1.45–2.86 > 1, i.e. **convex / late-knee**, the qualitative
  opposite of the concave diffusion-limited b ∈ [0.5, 1.0] asserted in the model text and tabulated
  in the gap table (b ∈ {0.5, 0.7, 1.0} only). Proposition 2 property (i) is conditioned on b < 1
  and therefore applies to **none** of the four cells. Separately, the stretched exponential is AIC
  rank **2/5 on all four cells**; a 2-parameter logistic knee wins every time (ΔAIC 5.27/9.02/14.61/
  17.77, Akaike weight 0.933–1.000) — though the stretched exponential wins the prospective holdout
  on 3/4.
- **Handling.** **FIX the text, DISCLOSE the comparison.** Report R² and SSE for every parameter set
  used, per unit (the submitted manuscript reports **no goodness-of-fit at all**, which is exactly
  what let unfitted parameters propagate into every CVI, Δ and regime assignment). Add the explicit
  b < 1 hypothesis to Proposition 2(i) and extend or caveat the gap table. Justify the family on
  interpretability + holdout, not on fit.

### T10 — MODERATE-SEVERE. The claimed improvement is a monotone function of the failure threshold
- **Evidence.** B0005 ARM A, eol_frac 0.70/0.75/0.80/0.85 → **+21.6 / +54.6 / +75.2 / +82.1 %** in
  rmse_label and **−10.5 / −18.3 / −28.3 / −74.1 %** in rmse_τ. Across all 30 configs the label gain
  correlates with the saturated fraction of the test window at r = **+0.807** (p = 7.3e-08;
  ARM A alone r = +0.747, p = 8.9e-04) and the τ gain at r = **−0.768**.
- **Also.** eol_frac = 0.70 is **infeasible** for B0007 and B0018 (capacity never falls that far;
  min SoH 0.135 and 0.076); the record-anchored convention trains on them anyway, violating g(1)=0.
  The paper has no admissibility condition for the threshold.
- **Handling.** **DISCLOSE the sweep** (a reviewer can reproduce it in ten minutes and it reads as
  metric gaming), add the admissibility condition, and re-anchor τ.

### T11 — MODERATE. The PW-linear "≤ 0.3 %" claim is a tautology of the split, and is falsified as a bound
- **Evidence.** Geometry (exact): at Rmax = 0.8 both definitions differ from linear on 20 % of the
  lifetime, **26.1 %** of training samples, and **0.0 %** of test samples; L2 distance = 0.0516 over
  [0, 1] and **exactly 0.0000** over the test window; the risk functional predicts **exactly
  +0.00 %** at every Rmax ≥ 0.3; and rmse_own_target ≡ rmse_τ to 4 d.p. for linear and every
  pwlinear arm with Rmax ≥ 0.4 (proof the two labels pose the identical estimation problem there).
  Clipped-set information mass = (1−Rmax)^(2β−1) = **2.05e-08 / 1.82e-07 / 4.00e-02** for β = 6.00 /
  5.32 / 1.50 at Rmax = 0.8.
- **Falsification.** In rmse_τ, Rmax = 0.5 gives **+9.63 ± 5.11 %** and Rmax = 0.6 **+7.55 ± 1.88 %**
  (9/9 wins, p = 4.7e-05) where the theory predicts 0.00 % — an optimisation side-effect, not label
  adaptivity, and 4×–6× smaller than the Fisher gain where the Fisher label works.
  For Rmax ≤ 0.4 the label is constant over 84–100 % of the training window and rmse_τ degrades by
  14–50 %. Boundary-condition effect (paper vs code definition) is negligible at Rmax = 0.8
  (0.17 % label, 1.3 % τ) and only matters once the label has already degenerated.
- **Handling.** **RESCOPE.** Replace the number with the mechanism (two-valued derivative
  |g̃′| ∈ {0,1} cannot approximate |g\*′| ∝ βτ^(β−1); slope ratio 0.188/1.008/2.662/6.000 at
  τ = 0.5/0.7/0.85/1.0) plus the measured interval and CI. State plainly in the setup that any label
  coinciding with linear for τ ≥ 0.20 cannot be distinguished from it by a test window of [0.70, 1.00].

### T12 — MODERATE. The manuscript's own evaluation protocol is at odds with its own label theory
- **Evidence.** For β = 6 the Fisher label moves only from 1.000 to **0.882** across the *entire*
  training window (g\*(0.7) = 1 − 0.7⁶), so the network is trained on a near-constant target and
  cannot produce the values the test window needs: rmse_own_target 0.28–0.52 for the Fisher arm vs
  0.15–0.17 for linear. This is the same degeneracy that kills PW-linear at small Rmax.
- **Handling.** **DISCLOSE, and change the protocol.** This is why Bearing1_2/3_1/3_2 (all steep-β)
  are catastrophic in τ space (−112 to −116 %). Coordinate with T4.

### T13 — MODERATE. The bearing health indicator is a construct that pre-ordains the result
- **Evidence.** `fl.monotone_hi` applies Savitzky-Golay smoothing, a running maximum
  (`np.maximum.accumulate`) and endpoint normalisation forcing hi(0)=1, hi(1)=0. Result
  (`e8_signal_shape.csv`): 4 of 6 bearings sit above 0.9 for **>90 %** of the record
  (frac 0.901/0.948/0.950/0.974) and cross 0.5 only after τ = 0.959. The rig's actual stop criterion
  is a 20 g amplitude limit; the RMS reached at that instant is unit-dependent (1.79–7.80 g).
- **Magnitude.** "A power law with large β fits the HI" is partly a statement about the HI
  construction, not about bearing physics — and it is exactly what makes rmse_label reward the
  power-law label. Two of five reconstructions erase the CVI ordering (T5).
- **Handling.** **DISCLOSE.** Document the construction and its shape statistics; state that the
  bearing threshold is an *implicit per-unit normalisation*, not a failure criterion.

### T14 — MODERATE. Statistical power and coverage
- 3 seeds everywhere (cut from 5 for CPU budget). 6 bearings ⇒ Wilcoxon floor p = 0.031; 2 bearings
  in E4 ⇒ unit-level floor p = 0.5. E4 never trained Bearing1_1/1_2/2_1/3_2 or B0006/B0007;
  E8's trained subset excludes Bearing2_1 (the unit no family fits, best R² = −2.091);
  E5's B_equiv and heteroscedastic arms ran on 3 of 6 bearings; E7's bearings on 3 of 6 at 60 epochs.
  E7 ARM B test sets are tiny (n_test 5–40; five configs < 12).
- **Seed dispersion hidden by single-decimal reporting:** Bearing3_1 CNN fisher rmse_τ
  0.1958 ± 0.1426 (per-seed τ improvement −14.7 ± 79.5 %); B0018 CNN fisher rmse_label 0.0749 ± 0.0386.
- **Same operating condition, opposite conclusion:** at β = 6.00, Bearing1_1 gives rmse_τ
  0.1606 → 0.0888 (**+44.7 %**) while Bearing1_2 gives 0.1582 → 0.3423 (**−116.4 %**). Any
  per-condition parameterisation inherits this instability.
- **Handling.** **FIX** (5 seeds, complete the grids) and **DISCLOSE** per-seed dispersion.

### T15 — MINOR but embarrassing. Definitional and numerical bookkeeping
- The PW-linear text (min{Rmax, 1−τ}) and the v12 code (1 then 1−τ) disagree. Harmless at Rmax = 0.8
  (0.17 % / 1.3 %) but must be stated.
- CVI values in the paper depend on an undocumented integration grid (T3). Report the grid.
- Averaging convention (mean-of-ratios +57.05 % vs pooled +59.35 %) is not stated.
- No derivative/ODE-form PINN residual was tested (`fl.train_net`'s `physics_loss(pred, tau)`
  signature gives no autograd path to d(pred)/dτ). Declare as future work.

---

## 4. What the central claims should become

### 4.1 Abstract — replacement sentences

> **Delete:** "Fisher-optimal labels reduce RMSE by 64.0–73.0 % relative to linear labels across all
> four cells" · "The four battery cells span CVI ∈ [4.65, 7.82] (all Regime 3 per Theorem 2)" ·
> "consistent across both LSTM and 1D-CNN architectures" · "the label improvement is a property of
> the label itself, not an artifact of a specific model class" · any percentage quoted from
> RMSE-against-the-measured-signal alone.

> **Replace with:**
>
> "We derive the label transformation that maximises the Fisher information available to a
> regression model (Theorem 1), show that it is variationally optimal for the induced risk
> functional (Theorem 2), and verify both numerically: under homoscedastic noise the optimal label
> reduces exactly to the normalised degradation curve (max deviation 7.5 × 10⁻⁶), under growing
> noise σ²(τ) = σ₀²(1 + cτ²) it separates from that curve monotonically in c (‖g\* − y\*‖₂ from 0 to
> 0.135), and the induced risk J[g\*] attains its theoretical minimum (∫√I)² to four significant
> figures at every noise level tested.
>
> Empirically, on six PRONOSTIA bearings and four NASA cells we report **two** metrics: RMSE against
> the measured degradation signal, as in the prior literature, and a label-invariant normalised-RUL
> error obtained by inverting each prediction through its own label. The two disagree in sign. In the
> label-referenced metric the Fisher-optimal label improves on a linear label by 57.1 % (bearings,
> 6/6 units) and 62.1 % (cells); in the label-invariant metric it improves on 1 of 6 bearings and no
> cells, and the group means favour the linear label. We show that the label-referenced metric is
> degenerate on the NASA cells — the measured state of health is identically zero across the entire
> evaluation window, a constant-zero predictor scores 0.000, and an oracle that merely reproduces its
> own label with no training scores +86 % to +91 % — and that on the bearings the metric rewards
> agreement between the label's shape and the shape of a health indicator that was constructed to be
> monotone.
>
> The empirical benefit that survives a label-invariant metric is narrow and conditional: it requires
> (i) the degradation exponent to be estimated per unit rather than assumed (with the manuscript's
> assumed exponent the physics-informed label is 77.8 % *worse* than a physics-free linear label in
> normalised-RUL error; with a per-unit least-squares exponent it is 22.1–33.2 % better), and
> (ii) a sufficiently expressive backbone (a Transformer encoder gains 34.9 % on bearings where LSTM
> loses 58.5 %). A single configuration in our entire study — Transformer encoder plus Fisher-optimal
> label on Bearing3_1 — outperforms a trivial constant-time predictor in normalised-RUL error
> (0.0548 ± 0.0062 vs 0.0837); all other configurations, including every linear-label baseline, do
> not. We also show that a tuned physics-informed-loss baseline matches the proposed label on the
> label-referenced metric (98.8 % of the gap on bearings, 90.7 % on cells) and beats it on the
> label-invariant metric (4/6 bearings, 4/4 cells), because the two are not orthogonal: an
> anchored physics residual on the linear label has closed-form fixed point (1−τ+λy\*)/(1+λ), which
> converges to the Fisher-optimal label as λ → ∞. The contribution of this paper is therefore an
> exact, closed-form, hyper-parameter-free construction of a target that a physics-informed loss
> reaches only asymptotically and by tuning — together with a diagnostic (CVI) for when label choice
> matters at all, and a demonstration that the metric conventionally used to evaluate label design
> cannot support such claims."

### 4.2 Highlights — replacement bullets

1. "Closed-form Fisher-optimal label transformation for RUL regression (Theorem 1), variationally
   optimal for the induced risk functional (Theorem 2); both verified numerically to four
   significant figures."
2. "Under homoscedastic noise the optimal label is exactly the normalised degradation curve
   (deviation < 10⁻⁵); the construction adds information only when σ² depends on τ."
3. "An anchored physics-informed loss on a linear label converges to the Fisher-optimal label as its
   weight grows; the proposed label is its exact, tuning-free limit rather than an orthogonal
   alternative."
4. "Label comparison must use a label-invariant metric: RMSE against the measured signal reverses the
   ranking, is minimised by a constant-zero predictor on the NASA cells, and rates a label that is
   constant over 85 % of training as +20.6 % better while it is 50.3 % worse in normalised-RUL error."
5. "The framework's sensitivity is to the degradation *parameter*, not the functional form: parameter
   error displaces the optimal label 3×–48× further than family error, and flips the sign of the
   empirical benefit."
6. "Degradation exponents must be fitted per unit or supplied as an explicit fleet prior: on
   PRONOSTIA the exponent is not identifiable from the first 10–20 % of life (9 of 12 fits return
   zero) and spans −0.02 to 111 across five defensible health-indicator constructions."
7. "The benefit, where it exists, requires a modern backbone: a Transformer encoder plus the
   Fisher-optimal label is the only configuration tested that beats a trivial constant-time
   predictor in normalised-RUL error."

### 4.3 Sentences that must be deleted outright

- "The label improvement is therefore a property of the label itself, not an artifact of a specific
  model class." (contradicted in rmse_τ: LSTM −58.5 %, CNN −15.7 %, TCN +5.6 %, Transformer +34.9 %)
- "The four battery cells span CVI ∈ [4.65, 7.82] (all Regime 3 per Theorem 2)." (divergent quantity)
- "Fisher-optimal labels reduce RMSE by 64.0–73.0 % … across all four cells." (degenerate metric;
  the no-learning oracle bound is larger)
- "b ∈ [0.5, 1.0] captures diffusion-limited to reaction-limited regimes." (all four fitted b > 1)
- "True Physics label achieves nearly identical RMSE to the Fisher-optimal label in all cases
  (within 0.3 %), consistent with Corollary 1." (identity, not evidence)
- Any statement that β is fitted per unit, or that the piecewise-linear label's ≤ 0.3 % is an upper
  bound over the family.

---

## 5. Experiments that must still be run before resubmission

Ordered by whether the paper can be resubmitted without them.

**Blocking (a claim in the revised paper depends on it):**

1. **Complete the architecture grid (E4).** 4 bearings (Bearing1_1, 1_2, 2_1, 3_2), 2 cells
   (B0006, B0007), and B0005/fitted for lstm/attn/tcn — 4 archs × 2 labels × ≥3 seeds.
   `e4_sota_archs.py` supports resume (copy `e4_runs.csv` → `e4_runs_prior.csv`, raise
   `E4_DEADLINE_MIN`). **Critical:** the single positive result in the whole study (FINDING G,
   Transformer + Fisher on Bearing3_1, the only config beating no-skill) rests on one unit and three
   seeds. If it does not replicate on the other five bearings, the paper has no surviving positive
   empirical claim. Budget ≈ 5–6 CPU-hours (bearing attn 101.5 s per training under contention).
2. **Per-unit refitted-parameter arms (E8 C_bestfit / D_refit) on all 10 units × ≥2 archs × 5 seeds.**
   This is the strongest positive finding (+22.1 % to +33.2 % in rmse_τ on bearings) and currently
   rests on 3 bearings, 1 architecture, 3 seeds — and it contains a mixed sign (Bearing2_2 −1.6 %).
   Must include **Bearing2_1**, currently absent from every trained subset that uses refitted
   parameters, and whose best-fitting model has R² = −2.09.
3. **Battery protocol replacement.** Re-anchor τ at the EoL crossing (E7 ARM B) for all 4 cells ×
   ≥3 archs × 5 seeds, or delete the quantitative battery rows. If retained, note that B0006 and
   B0018 refit to α_b at the optimiser lower bound with b ≈ 1.0, so the Fisher label collapses onto
   the linear label there and no improvement can exist — and n_test = 22/10/29/14 gives wide bars.
4. **Seeds to 5 everywhere** (currently 3), at minimum for every number quoted in the abstract, and
   report per-seed dispersion for the CNN cells (Bearing3_1 CNN rmse_τ improvement −14.7 ± 79.5 %).

**Strongly recommended (a reviewer will ask):**

5. **Leakage-free feature set.** Drop τ from the input window and re-run one bearing and one cell.
   Until this is done, no information-theoretic claim can be tested at all: E3 measured the
   observation noise rising 7.0× while label-space RMSE moved 1.000×, because the network reads τ
   off the input. This caveat currently applies to **every** experiment in the paper.
6. **A protocol that is not τ-extrapolation.** Multi-unit hold-out on the real bearings (train on
   complete lives of some units, test on complete lives of others — E3 Protocol B). On synthetic data
   this changes the linear label's rmse_τ from 0.1405 (worse than a 0.0798 constant) to 0.0116
   (against a 0.2611 constant). Without it, T4 stands and every table compares below-no-skill methods.
7. **E5 B_equiv (the consistent, non-biasing physics residual) on all 6 bearings.** It is the only
   arm that improves the fair metric on bearings (+8.5 %, 3 units only) while making the submitted
   metric worse — the cleanest metric-validity evidence in the revision, and it needs 6/6 coverage
   before it can be printed.
8. **Re-run `e1_battery_recal.py` to completion** (its 240-training sweep, table-3 rows, figure and
   `--oracle-only` CSVs are absent from disk). Largely superseded by E4/E7/E8 except for
   submitted-parameter LSTM on **B0006 and B0007** and the SoH-fit figure.

**Optional / declare as future work:**

9. Derivative/ODE-form PINN residual (needs a network parameterised directly in τ).
10. Variance-matched heteroscedastic sweep (the current σ² = σ₀²(1 + cτ^p) raises total noise as well
    as its gradient; the within-cell comparisons and the mis-specification control are immune, so
    this changes no conclusion, but it should be named as a limitation if the c-trend is plotted).
11. Additional physics settings for E3 — two settings already disagree in sign, so any general
    statement about the heteroscedastic case is currently unsupported in both directions.

---

## 6. One-paragraph bottom line

The mathematics of the paper is correct and reproduces exactly. The empirical case does not survive
the reviewers' questions. Three of the paper's four headline numbers are artefacts: the battery
improvement (+64…73 %) is measured on a window where the target is identically zero and is exceeded
by a no-learning oracle; the battery CVI (4.65–7.82) is a discretisation of a divergent integral;
and the "architecture independence" of the label effect inverts under a label-invariant metric. The
bearing improvement (+57 %) is real in the metric reported but becomes −52 % in normalised-RUL error,
surviving on 1 of 6 units. The exponent that drives everything is set by a clamp, not a fit, and is
not identifiable. A tuned conventional PINN matches the proposed method on the submitted metric and
beats it on the fair one. What is left is genuinely worth publishing — an exact closed-form
construction of the target a physics-informed loss only approaches, a diagnostic for when labels
matter, a demonstration that the field's conventional label-comparison metric cannot support label
claims, and one configuration (Transformer + Fisher label + per-unit fitted exponent) that beats a
trivial baseline in normalised-RUL error — but it is a different paper from the one that was
submitted, and the rebuttal should say so before it offers any new number.
