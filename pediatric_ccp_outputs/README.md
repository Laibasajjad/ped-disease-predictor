# Pediatric Disease Risk Stratification — AIC-301

## Project scope
Academic pediatric disease classification prototype using the synthetic DDXPlus dataset. It is not a medical device and must not be used to diagnose or triage real patients.

## Dataset files
Place these files in the Colab `/content` directory:
- `release_train_patients.zip`
- `release_validate_patients.zip`
- `release_test_patients.zip`
- `release_evidences.json`

## Run order
1. Open the notebook in Google Colab.
2. Upload the four DDXPlus files to `/content`.
3. Run all cells from top to bottom.
4. Review the profile-overlap audit and profile-disjoint sample sizes before interpreting metrics.
5. Download the generated `pediatric_ccp_outputs` directory.

## Evaluation protocol
The notebook preserves the official age-filtered partitions for audit. Its primary experiment removes exact full-row duplicates within each partition, excludes same-profile records with conflicting pathology labels, keeps one record per profile, and enforces disjoint profile membership with train priority, then validation, then test. Consequently, primary metrics are for a profile-disjoint sensitivity evaluation and are not directly comparable to the earlier official-overlap metrics.

## Modules and artifacts
- `pediatric_preprocessing.py`: raw evidence parsing and feature construction.
- `pediatric_training.py`: reusable model constructors and grouped CV helper.
- `pediatric_inference.py`: artifact loading and raw-row inference helper.
- `pediatric_ccp_final_model.joblib`: selected model and schema.
- CSV/JSON/Markdown files: model comparisons, confusion matrices, subgroup analysis, latency and conclusion.

## Interactive demonstration
The notebook provides a Gradio interface accepting age, sex and DDXPlus evidence tokens. It returns the predicted disease, the assignment-defined high-risk vs other group, an uncalibrated model score, and the top observed influential features. Launching a public link is intentionally disabled by default (`share=False`).

## Safety and limitations
DDXPlus is synthetic. The model score is an uncalibrated estimator output, not a clinical probability. Evidence feature importance is model sensitivity, not causality. External validation on representative real-world pediatric data, calibration, clinician review, privacy and governance assessment would be required before any clinical use.

## Reproducibility
Random seed: 42. Models are configured for CPU execution; Random Forest uses one job. The notebook includes reload verification from raw patient rows.
