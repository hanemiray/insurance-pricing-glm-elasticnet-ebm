\# Insurance Pricing: GLM vs. Elastic Net GLM vs. EBM (freMTPL2)



Frequency-severity pricing benchmark on OpenML `freMTPL2` (`data\_id=41214`, `41215`) comparing a baseline GLM, a regularized Elastic Net GLM, and an Explainable Boosting Machine (EBM).



\## Data \& Methodology

\- \*\*Aggregation:\*\* `freMTPL2sev` is aggregated by `IDpol` before left-joining to `freMTPL2freq` to prevent exposure duplication.

\- \*\*Validation note:\*\* `freMTPL2` has no calendar/time column, so this repository uses a stratified `80/20` train/test split rather than an out-of-time split.

\- \*\*Metrics:\*\* Exposure-weighted Poisson deviance, Normalized Gini, A/E ratio, and Double Lift charts.



\## Benchmark Results (Test Set, Pure Premium Actual Mean: 273.47)



| Model | Freq Deviance | Freq Norm. Gini | Freq A/E | Pure Norm. Gini | Mean Pure Pred |

| :--- | :---: | :---: | :---: | :---: | :---: |

| GLM (Baseline) | 0.4559 | 0.2996 | 1.0046 | 0.2996 | 157.9703 |

| Elastic Net GLM | 0.4564 | 0.2973 | 1.0050 | 0.2978 | 157.6727 |

| EBM | 0.4519 | 0.3252 | 1.0043 | 0.3395 | 158.5929 |



!\[Double Lift Chart](assets/double\_lift\_ebm\_vs\_glm.png)



\## Known Limitations \& Diagnostics

\- \*\*Pure premium level gap:\*\* Mean predicted pure premium (\~158) understates the raw test mean (273.47); severity weighting, zero-claim policy reconciliation, and tail-capping sensitivity should be audited before any tariff use.

\- \*\*Solver convergence:\*\* `lbfgs` hit `max\_iter=2000` during GLM fitting; standardization/solver tolerances should be tightened in `src/models.py`.

\- \*\*Runtime environment:\*\* Check whether `glum` and `interpret` are installed in the active environment vs. fallback estimators.

