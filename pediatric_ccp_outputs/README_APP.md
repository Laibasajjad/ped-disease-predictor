# Run the Pediatric Disease Risk Stratification Streamlit app

## 1. Requirements
- Python 3.10 or 3.11 recommended.
- Install the pinned scikit-learn version because the saved model was serialized with scikit-learn 1.6.1.

## 2. Install
Open Command Prompt in this folder and run:

```bash
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Launch

```bash
streamlit run app.py
```

The app opens in your browser, normally at http://localhost:8501.

## Important
This is an academic demonstration using synthetic DDXPlus data. It is not a medical device and must not be used for diagnosis, triage, or real patient-care decisions. Do not enter identifiable or real patient information.
