# Protocol deviations (recorded before any held-out evaluation)

Part 1 pre-registered a 500-example diagnostic (seed 42, 3 epochs, lr 2e-4, r 8, alpha 16,
adapter dropout 0, lambda 0.1) and stated that *negligible standard-DoRA drift (eq. 3 below 1e-4)
or inactive penalties will pause the full search*, and that revised settings must be documented
before held-out evaluation. Both pause conditions were triggered (`results/diagnostic.jsonl`).

| Observation (diagnostic, development data only) | Value |
|---|---|
| Standard DoRA normalised drift R_anchor after 3 epochs (lr 2e-4) | 5.05e-6 (< 1e-4 threshold) |
| Standard DoRA drift at lr 5e-4 | 1.64e-5 (still < 1e-4) |
| Penalty-to-CE gradient-norm ratio on m, anchored, lambda = 0.1 | ~5e-5 to 8e-5 (inactive) |
| Same ratio, lambda = 1 / 10 / 100 / 1000 | ~7e-4 / ~7e-3 / ~5e-2 / ~0.15-0.34 |
| Drift with anchoring at lambda = 1000 (lr 2e-4) | 5.2e-7 (about 10x lower than DoRA) |

**Cause.** Eq. (3) divides each module's squared drift by ||m0||^2 (sum over d = 768 rows) and averages
over L = 12 modules, so the per-element gradient is about 2*lambda*(m - m0) / (L * ||m0||^2), i.e. roughly
1e-4 * lambda smaller than an un-normalised element-wise penalty. With Adam and only 160-625 optimiser
steps, magnitudes move by ~0.1-0.4 % of their initial norm.

**Revision 1 - lambda grid.** The grid {0, 0.01, 0.1, 1} was replaced with the log-spaced
{0, 10, 100, 1000} for *both* regularised conditions (anchored and zero-centred), keeping 3 x 4 = 12
configurations per method and therefore the equal development budget of Table 1. The penalty
formulas (eqs. 3-5) are unchanged.

**Revision 2 - none to the drift threshold.** Drift remains below the provisional 1e-4 threshold for
standard DoRA. Rather than altering the method (e.g. a separate magnitude learning rate) the search
proceeds as planned and the negligible-drift failure mode is reported as a finding.

**Other implementation details fixed before the search** (not specified in Part 1):
linear warm-up over 6 % of steps then linear decay; DistilBERT internal dropout left at its default (0.1);
eager attention for deterministic execution; fp32 parameters with TF32 tensor-core matrix multiplication for the search and final runs (the diagnostic used strict fp32); DoRA norm ||V|| detached in
back-propagation as recommended in Section 4.3 of the DoRA paper; data-subset seed 42 shared by all methods and seeds.

**Aborted run.** A first search launch in strict fp32 was stopped after 6 fits to enable TF32 for speed; those
6 fits are kept in `results/search_aborted_fp32.jsonl` for transparency and are not used in any analysis.
