### Dataset and preprocessing

The DDXPlus dataset was filtered to pediatric patients (age 0–12) while preserving the official splits: **127,756** training, **16,334** validation and **16,422** test rows, **42** disease classes.

The schema has **907** feature columns: 191 observed binary, 676 multi-hot (metadata), 12 ordinal + missing flags, 20 nominal one-hot, 4 binary-categorical + missing flags and 2 demographic. 485 of these columns are always zero in the training split (480 multi-hot (metadata), 5 nominal one-hot), so 907 is the schema size, not the effective dimensionality.

`DIFFERENTIAL_DIAGNOSIS` was excluded because it would leak the target; `INITIAL_EVIDENCE` was excluded because it is redundant with `EVIDENCES`. Absent ordinal and binary-categorical evidence is encoded with explicit missing flags, and evidence tokens without a feature column are counted rather than dropped silently (0 in train, 0 in validation, 0 in test).

### Model training and comparison

Logistic Regression (with standard scaling), Decision Tree and Random Forest were tuned with **5-fold stratified, profile-grouped cross-validation** (macro F1) over compact randomized grids; Logistic Regression was tuned on a 30,000-row stratified subsample for speed, then refitted on the full training split.

| Model | CV macro F1 | CV accuracy | Best parameters |
|---|---:|---:|---|
| Logistic Regression | 99.50% ± 0.13 | 99.71% | `{'clf__C': 10.0}` |
| Decision Tree | 99.30% ± 0.05 | 99.54% | `{'min_samples_leaf': 1, 'max_depth': None}` |
| Random Forest | 99.55% ± 0.04 | 99.73% | `{'min_samples_leaf': 2, 'max_depth': 25}` |

On the validation split **Random Forest** was selected by the pre-defined rule (highest macro F1 among models with high-risk recall ≥ 92%).

**Caveat:** an exact McNemar test shows the selected model is **not statistically distinguishable** from Logistic Regression, Decision Tree on validation errors (Logistic Regression: 23 vs 22 exclusive errors, p = 1.000; Decision Tree: 30 vs 47 exclusive errors, p = 0.068). The choice is therefore a practical tie-break (latency and interpretability), not evidence of a clearly better algorithm.

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 99.60% | 99.71% |
| Macro F1 | 99.34% | 99.56% |
| Weighted F1 | 99.60% | 99.71% |
| Balanced accuracy | 99.36% | 99.53% |
| High-risk recall (any of the six) | 99.95% | 100.00% |
| High-risk precision | 100.00% | 100.00% |

The dummy majority-class baseline reached 8.89% validation accuracy and 0.39% macro F1.

Preprocessing strategy selected on validation: A: sentinel + missing flag. Both strategies were compared using validation macro F1 and high-risk recall; the test set was not used for this choice.

### Where the errors are

The test split has 47 misclassified patients. The largest confusions are Acute rhinosinusitis → Chronic rhinosinusitis (34); Chronic rhinosinusitis → Acute rhinosinusitis (9); Acute laryngitis → Viral pharyngitis (3), which together account for 43 of 47 errors.

Weakest classes by recall: Acute rhinosinusitis (84.04%, n=213); Chronic rhinosinusitis (96.83%, n=284); Acute laryngitis (99.43%, n=528). When the confusions are concentrated between a few pairs of conditions, as listed above, a likely cause is overlapping evidence profiles in rule-generated data, in which case part of that error is irreducible; check this against the confusion matrix.

### High-risk group

Test group recall (any of the six high-risk diseases predicted) is **100.00%** and group precision is **100.00%**. The stricter exact-disease recall pooled over the six diseases is 100.00%. 0 of 2136 high-risk cases were predicted as a low-risk disease; 0 low-risk case(s) were flagged as high-risk.

### Client performance constraints

| Requirement | Observed result | Status |
|---|---:|---|
| Accuracy ≥ 85% | 99.71% | Met |
| High-risk recall ≥ 92% | 100.00% | Met |
| End-to-end latency ≤ 2 s per patient (single-threaded, CPU) | mean 11.2 ms, p95 17.1 ms, max 22.6 ms | Met |

Latency covers raw record → features → prediction on a single thread and is a local benchmark, not a hospital-desktop measurement.

### Model interpretability

Global importance (Built-in tree feature importance (impurity)) ranks these features highest: `OBSERVED_EVIDENCE_COUNT`, `E_166`, `EVIDENCE_CODE_COVERAGE`, `E_194`, `E_91`. Permutation importance on a validation sample ranks: `E_134__MISSING`, `E_134`, `E_57_@_V_123`, `OBSERVED_EVIDENCE_COUNT`, `E_136`. The single top-ranked feature carries 1.79% of the total importance; importance is spread over many features, and redundant evidence masks individual effects, so no single feature should be called decisive.

For test patient 0 (true: Bronchitis; predicted: Bronchitis) the model score was 0.646. Of 10 observed evidence features, removing `E_123` lowered the score most (by 0.253); 0 single removals changed the predicted disease. This score is a vote share, not a calibrated probability.

For the first misclassified patient (row 197; true: Acute rhinosinusitis; predicted: Chronic rhinosinusitis) the score was 0.375 and `E_53` was the most influential single feature.

Feature importance and ablation describe model sensitivity; they do not establish clinical causality or that a prediction is medically correct.

### Fairness and subgroup evaluation

- Sex=F: n=8446, 18 error(s), accuracy 99.79%, macro F1 99.65% over 42 classes, high-risk recall 100.00%
- Sex=M: n=7976, 29 error(s), accuracy 99.64%, macro F1 99.46% over 42 classes, high-risk recall 100.00%
- Age=0–2: n=4096, 3 error(s), accuracy 99.93%, macro F1 99.57% over 36 classes, high-risk recall 100.00%
- Age=3–5: n=3393, 16 error(s), accuracy 99.53%, macro F1 99.39% over 36 classes, high-risk recall 100.00%
- Age=6–8: n=3684, 11 error(s), accuracy 99.70%, macro F1 99.46% over 37 classes, high-risk recall 100.00%
- Age=9–12: n=5249, 17 error(s), accuracy 99.68%, macro F1 99.60% over 41 classes, high-risk recall 100.00%

Subgroup macro F1 is computed over the classes present in each subgroup and is not comparable to the overall macro F1. Gaps of a few errors reflect sample size, not demonstrated bias, and results on synthetic data cannot establish fairness in real pediatric populations.

### Limitations and ethical considerations

1. **Synthetic data:** DDXPlus is rule-generated. Its pediatric disease mix (for example Ebola, HIV or pulmonary embolism) does not reflect real hospital populations, and near-perfect scores mostly show that the generator's rules are learnable.
2. **Profile overlap and leakage control:** the original official splits had 743 train-validation, 833 train-test and 90 validation-test shared profiles. The primary analysis excludes conflicting-label profiles, keeps one row per profile, and enforces zero shared profiles across analysis splits. A matching profile is not proof of the same real patient because no patient ID is supplied.
3. **Generalization:** exceptionally high performance on synthetic data does not establish clinical validity.
4. **Interpretability limits:** importance and ablation show sensitivity, not causation.
5. **Rare classes:** the smallest test classes are Larygospasm (15 samples), Ebola (21 samples), Spontaneous rib fracture (22 samples); metrics for them (including perfect recall) carry wide uncertainty.
6. **Uncalibrated scores:** the model score is not a calibrated probability and should not be shown to users as a diagnostic confidence.
7. **Clinical responsibility:** this is an academic decision-support demonstration, not a diagnostic device, and must not replace qualified medical professionals.

### Overall conclusion

The project built an end-to-end pediatric disease-classification prototype on DDXPlus: leakage-aware preprocessing with a reusable, verified preprocessing module, 5-fold grouped cross-validation, validation-based model selection with a significance check, a single clean test evaluation, end-to-end latency measurement, global and local explanations, subgroup analysis and an input-validated interface. **Random Forest** was selected. On the test split it reached 99.71% accuracy and 100.00% high-risk recall, meeting all three client constraints. Independent, real-world clinical validation would be essential before any practical use.

**Final status:** the academic prototype meets its predefined technical performance requirements on the DDXPlus pediatric test split. Its clinical effectiveness and real-world generalizability remain unestablished.