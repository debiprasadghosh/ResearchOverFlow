# B35 V1: When Is Greedy Rehearsal Optimal? — notes

Debi Prasad Ghosh, 19 December 2026. Series B, Paper 35, V1 (new theorem note). B33 and B34 are taken (B33 is cited in 2026b; B34 is the
behavioural pilot), and no file or text in the project uses B35.

## What was asked
"Write the theorem note": close the greedy-rehearsal gap B31 left open and state the noise-corrected K rule, beside the deposited PSK trilogy
(2026a ...35170.77763, 2026b ...32644.36486, 2026c ...28564.74884). The trilogy already has the block-dominance result, the curvature bound and
the 0.6x1 + x2x3 counterexample, so the note goes beyond them.

## Results
- Theorem 1 (one non-separable cue, e.g. B30's landmark): with a common prefix-optimal order among the other cues, greedy is optimal for every
  budget iff D(t) = Δ_A(t) − y0(t) never turns from positive to negative; D(t+1) − D(t) = y1(t) − y0(t+1), so y1(t) ≥ y0(t+1) suffices.
  Contains B31 Thm 9 for a one-cue block (κ = 0).
- Corollary 2: in the B30 world sign dominance depends only on summed sign precision, so it is the same with or without the landmark, for any κ.
  B30 grid: 648/810 worlds dominance-ordered (B31 covered 324); condition held in all 1,944 cells (margin 1.2e-4); direct checks in 432 of the
  486 other cells; 54 cells still unexplained (greedy exact there).
- Proposition 3: counterexample inside the B30 model (m = 2, ρ = 0.98, spread 0.5, κ = 0.9, P = 0.3, ℓ = 0, h = 1, b = 2): greedy 0.4123 vs
  0.4591, share 0.898 (0.890 at ℓ = 0.25; exact at 0.5). Random search of the wider family: 3 failures in 7,483, worst 0.992. Iff statement
  confirmed in 1,500 random dominance-ordered worlds (45 failures, all predicted).
- Lemma 4: γ_k(F) ≥ min{1, γ_k(v)} by coupling (per-cue rates allowed). My first version without the min was false (caught by the checks:
  F can be less submodular than a submodular v, 215 of 3,057).
- Theorem 5: greedy ≥ 1 − exp(−γ_b(F)) ≥ 1 − exp(−λ_min(C)) for every Gaussian cue game (Das & Kempe 2018). 3,057 random records: bound
  held; smallest actual share 0.955, smallest bound 0.443; median ratio 0.940 for v, 0.995 for F.
- Proposition 6 (K rule): delay = μ_m σ_Y √(1 − r) (P* + s_A)²/[P*(P* + 2s_A)] + O(1/n); zero for m = 1; halves per fourfold calibration;
  credit errors negatively correlated (r = −0.434 at m = 2). Two-term rule adds c2 = ½ tr(H W) from the mean-credit learner (an approximation).
  B30 intervals contain P* in 1/16, first-order in 5/16, two-term in 11/16. First order explains 74–87% of the median delay at n = 40, ≥96% at
  n ≥ 640. Two-term error vs 20,000 learners: mean 0.0054 (n = 40), 0.0005 (n ≥ 160); median 0.0044, 0.0008.

## Checks
B35_checks.py: 23 checks, all pass (build/verify/B35_checks_output.txt). Word file read back (build/verify/readback.py) and rendered to PDF.

## Choices (decided 19 December 2026: "Keep all three")
1. Keep the second-order term c2 in the main text, labelled an approximation (my lean), or move it to an appendix and state only Proposition 6.
2. Deposit B35 as its own short note (my lean), or fold Sections 3–5 into B31 V2 and Section 6 into B30 V2.
3. Leave the 54 unexplained cells as an open problem (my lean), or add a conjecture that greedy is exact in the B30 family whenever ρ ≤ 0.6.

The Word file already matched these choices, so V1 is final as built.

## Rebuild
`sh build/build_all.sh` (add `--sim` to rerun the runs, about 3 minutes). Needs numpy, scipy, matplotlib, python-docx, pandoc.
