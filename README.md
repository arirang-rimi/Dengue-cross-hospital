# Does a dengue model travel?

**Testing blood-count models for dengue across four Bangladeshi hospitals**

Machine-learning models that diagnose dengue from a routine blood count often report AUC above 0.93, but almost always on data from a single hospital. This project asks whether such a model still works at a hospital it has never seen.

Four public Bangladeshi datasets (2,943 patients) are combined on the four values they share (age, sex, platelet count and white-cell count) and audited for bad data. The project then:

1. compared logistic regression, random forest and XGBoost **inside** each hospital,
2. tested every model **at every other hospital**,
3. explained the results with **SHAP**,
4. tested how to use the models **safely** (calibration, a "not sure, do the NS1 test" zone, and local recalibration).

*CSE445 Machine Learning project, North South University, Fall 2026.* The full report is in [`report/report.pdf`](report/report.pdf).

---

## Main findings

| Model | Mean AUC inside a hospital | Mean AUC at a new hospital | Drop | Worst case |
|---|---|---|---|---|
| Logistic regression | 0.925 | 0.922 | **0.003** | 0.789 |
| Random forest | 0.928 | 0.855 | 0.073 | 0.685 |
| XGBoost | 0.931 | 0.850 | 0.081 | 0.664 |

![Cross-hospital AUC grid](figures/cross_hospital_grid.png)

- **Simple models travel; tree models do not.** Inside one hospital the three models are within about 0.02 AUC of each other. At a new hospital, logistic regression loses almost nothing, while random forest and XGBoost lose 7–8 AUC points on average.
- **Why:** SHAP shows that tree models learn a hospital-specific platelet cut-off (a staircase) and go flat outside their training range. Logistic regression learns one smooth trend that keeps ranking patients correctly anywhere.

  ![SHAP platelet dependence](figures/shap_platelet_dependence.png)

- **Thresholds and probabilities do not travel.** A random-forest cut-off chosen at other hospitals to catch 90% of dengue caught only 46–54% at three of the four sites. The clinical rule "platelets < 150" caught 82–99%. Probabilities from another hospital were also badly calibrated.

  ![Calibration across sites](figures/calibration_cross_site.png)

- **About 100 local patients fix the threshold.** Resetting the cut-off with 100 labelled patients from the new hospital brings recall to 0.88–0.90 at every site, close to the 90% target.
- **On these four features, ML matches the clinical rule "platelets < 150" but does not beat it.** Extra blood values help only where platelets alone are weak (Dhaka hospitals: AUC 0.79–0.81 → 0.82–0.85).

**Recommendation for a clinic:** use logistic regression on age, sex, platelets and WBC, reset its cut-off with about 100 local patients before use, and keep the NS1 test for uncertain patients.

## Data quality: two public datasets contain copied or synthetic rows

The first cross-hospital run gave AUC ≈ 0.53 at Jamalpur, no better than chance. Checking the file row by row showed that only the first 252 of 1,523 rows behave like real patients. The rest are label-swapped copies and random-looking values. A 590-row block of copied and reused records was also found in the Dhaka hospitals dataset. All of these were removed before modelling.

![Jamalpur data audit](figures/jamalpur_data_audit.png)

The Munshiganj labels also look rule-generated: "WBC ≤ 7" alone classifies 98.6% of patients correctly. That site was kept but is treated as suspicious.

![Platelets by site](figures/platelets_by_site.png)

## Data

| Site | Patients (clean) | Dengue % | Source |
|---|---|---|---|
| Dhaka hospitals | 675 | 80.7 | [Mendeley jsbmtk8hty](https://data.mendeley.com/datasets/jsbmtk8hty/4) |
| Dhaka 36 areas | 999 | 53.4 | [Mendeley zdtc3n6xv2](https://data.mendeley.com/datasets/zdtc3n6xv2) |
| Jamalpur | 251 | 59.0 | [Mendeley 6fsrsk3mb8](https://data.mendeley.com/datasets/6fsrsk3mb8/2) |
| Munshiganj | 1,018 | 68.5 | [Mendeley 673swz9tb4](https://data.mendeley.com/datasets/673swz9tb4) |

`data/cleaned/combined_shared.csv` is the cleaned, combined file with the four shared features. The raw files are not included; see [`data/raw/README.md`](data/raw/README.md). All credit for the raw data goes to the original dataset authors.

## Repository

```
notebooks/
  1_data_cleaning.ipynb          audit, cleaning, harmonisation, EDA
  2_within_hospital.ipynb        models inside each hospital, imbalance, nested tuning
  3_cross_hospital.ipynb         train-on-one/test-on-another grid, leave-one-hospital-out,
                                 ML vs. clinical rule, local threshold reset
  4_explainability_shap.ipynb    SHAP, why trees transfer worse, suspicious features
  5_uncertainty_safety.ipynb     calibration, NS1 "not sure" zone, local recalibration
data/
  raw/                           download links (raw files not included)
  cleaned/combined_shared.csv    cleaned data, 4 sites, 4 shared features
results/                         result tables (each notebook writes its own subfolder)
figures/                         figures used in this README
report/                          final report (PDF and LaTeX source)
```

## How to run

```bash
pip install -r requirements.txt
cd notebooks
```

- **Notebooks 3 and 5** run directly on `data/cleaned/combined_shared.csv`.
- **Notebooks 1 → 2 → 4** form a chain: put the raw files in `data/raw/`, then run 1 (cleaning), then 2 (saves tuned models), then 4 (explains them).

The notebooks were first run in Google Colab, and the saved outputs come from those runs. Random-forest numbers can shift by a few hundredths with a different scikit-learn version, but the conclusions do not change.

## Tools

Python · pandas · scikit-learn · imbalanced-learn · XGBoost · SHAP · matplotlib · LaTeX
