# Insurance Pricing: GLM vs. Elastic Net GLM vs. EBM (freMTPL2)

Frequency-severity pricing benchmark on OpenML `freMTPL2` (`data_id=41214`, `41215`) comparing a baseline GLM, a regularized Elastic Net GLM, and an Explainable Boosting Machine (EBM).

## Running it

From the project root (developed on Python 3.13):

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests
python -m scripts.run_benchmark
```

The first benchmark run downloads the data to `data/raw/`.

## Data & Methodology

- **Aggregation:** `freMTPL2sev` is aggregated by `IDpol` before left-joining to `freMTPL2freq` to prevent exposure duplication.
- **Claims without an amount:** 9,657 of 36,102 claims (26.7%) have no matching row in `freMTPL2sev`. They are treated as zero-cost and removed from the frequency target too, so modelled frequency is about 0.074 rather than 0.10.
- **Large losses:** claim cost is capped at 200,000 per policy. The cap affects 20 policies but 12.9% of total cost. Metrics use capped cost; a flat loading estimated on training data (1.1825) is reported separately.
- **Models:** all frequency models use a Poisson objective and all severity models a Gamma objective. The Elastic Net penalty and L1 ratio are chosen by 5-fold cross-validation on the training data.
- **Validation:** `freMTPL2` has no calendar/time column, so this repository uses a stratified 80/20 train/test split rather than an out-of-time split.
- **Metrics:** exposure-weighted Poisson deviance, Normalized Gini, actual/expected (A/E) ratio, and a double lift chart. Average premiums are exposure-weighted.

## Benchmark Results (Test Set)

Actual pure premium: **142.84** capped, 143.93 uncapped.

| Model | Freq Deviance | Freq Norm. Gini | Freq A/E | Pure Norm. Gini | Pure A/E | Mean Pure Pred | With Loading |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GLM (Baseline) | 0.4559 | 0.2996 | 1.0046 | 0.2997 | 0.9744 | 146.59 | 173.35 |
| Elastic Net GLM | 0.4558 | 0.3006 | 1.0046 | 0.3161 | 0.9783 | 146.00 | 172.65 |
| EBM | 0.4502 | 0.3248 | 1.0051 | 0.3388 | 1.0038 | 142.31 | 168.28 |

95% paired bootstrap intervals for the Normalized Gini difference from the baseline GLM:

| Model | Frequency | Pure premium |
| :--- | :---: | :---: |
| Elastic Net GLM | -0.0004 to 0.0023 | -0.0026 to 0.0392 |
| EBM | 0.0195 to 0.0313 | 0.0121 to 0.0648 |

EBM ranks risk better than the GLM on both targets. The Elastic Net's difference from the GLM is not distinguishable from zero, but it is simpler: it zeroes 18 of 67 frequency coefficients and 62 of 67 severity coefficients.

![Double lift chart of claim frequency, EBM vs GLM](assets/double_lift_ebm_vs_glm.png)

The chart covers claim frequency only.

## Known Limitations

- **Single split:** the bootstrap intervals resample the test set without refitting, so they do not include training or split variability.
- **Large-loss loading is unstable:** it rests on very few policies. Uncapped cost is 18% above capped cost in training but under 1% above it in test, so the loaded premiums are illustrative, not tariff-ready.
- **Claims without an amount:** dropping them assumes they cost nothing. If they are missing data instead, frequency and pure premium are understated.
