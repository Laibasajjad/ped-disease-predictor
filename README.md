# Pediatric Disease Risk Stratification

An academic project for pediatric disease classification using the synthetic
DDXPlus dataset. The repository includes a Jupyter notebook, a Streamlit demo,
the trained model, and evaluation outputs.

> **Safety:** This is a research demonstration, not a medical device. Do not use
> it to diagnose or triage patients, and do not enter identifiable or real
> patient information.

## Repository contents

- `Pediatric_Disease_Risk_CCP.ipynb` — end-to-end data analysis and model
  evaluation notebook.
- `pediatric_ccp_outputs/app.py` — Streamlit application.
- `pediatric_ccp_outputs/pediatric_ccp_final_model.joblib` — serialized model
  used by the demo.
- `pediatric_ccp_outputs/` — preprocessing and inference modules, evaluation
  results, and app setup notes.
- `data/` — dataset metadata files.

The patient dataset ZIP archives are not included. The training archive exceeds
GitHub's regular 100 MB file limit. Obtain the DDXPlus dataset separately and
provide the files required by the notebook in the location it specifies.

## Run the Streamlit demo

From the `pediatric_ccp_outputs` directory:

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies and start the app:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

See [`pediatric_ccp_outputs/README_APP.md`](pediatric_ccp_outputs/README_APP.md)
for detailed setup instructions and model compatibility notes.
