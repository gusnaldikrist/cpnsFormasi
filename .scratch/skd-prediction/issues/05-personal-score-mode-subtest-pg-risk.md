# 05: Personal Score Mode (S_me), Subtest PG Risk & Score-Gap Calculator

**What to build:** Enable users to optionally provide a lightweight personal score configuration (previous SKD scores and/or CAT tryout history with TWK, TIU, and TKP subtest breakdowns) so the prediction pipeline computes personalized $P(\text{Lolos SKB})$ for each 2026 target formation alongside the default score grid. Personalized probabilities must account for both ranking cutoff uncertainty ($S_{\text{me}} \ge C_{j,w}$) and the probability of failing any individual subtest passing grade (TWK $< 65$, TIU $< 80$, or TKP $< 166$), and report the score gap needed to reach 80% pass probability on each formation.

**Blocked by:** 03: Hierarchical Empirical Bayes Shrinkage, Domain Features & Donor-Tier Uncertainty

**Status:** done (2026-12-13)

- [x] When no personal score config is supplied, the pipeline runs cleanly using only the default score grid (`380, 400, 420, 440, 460`) with zero errors or required prompts.
- [x] A documented template config accepts either a single historical SKD entry, multiple CAT tryout entries (with optional recency weighting), or explicit mean/std overrides per subtest (`TWK`, `TIU`, `TKP`), validated strictly against subtest bounds (`TWK <= 150`, `TIU <= 175`, `TKP <= 225`).
- [x] In personal mode, Monte Carlo draws personal subtest scores $(S_{\text{TWK}}^{(b)}, S_{\text{TIU}}^{(b)}, S_{\text{TKP}}^{(b)})$ and computes $P(\text{Lolos SKB})$ requiring **both** passing all three subtest passing grades and beating the simulated cutoff $C_{j,w}^{(b)}$, while also reporting marginal subtest PG pass risk so weak-subtest bottlenecks are visible.
- [x] Each target formation reports the estimated total-score gap required from the user's current expected score to achieve at least 80% pass probability under both `Base` and `Stress` scenarios.
- [x] Automated tests verify that a borderline subtest score (e.g., high total score 430 but TIU mean near 80) visibly reduces personalized $P(\text{Lolos SKB})$ due to subtest PG failure risk, and that higher personal means strictly improve pass probability and shrink score gaps.
