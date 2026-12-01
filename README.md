# Student Stress Level Predictor Using Machine Learning

A Streamlit-based **public academic demonstration** using the supplied student lifestyle dataset. It predicts one of the dataset categories: **Low**, **Moderate**, or **High**.

> **Disclaimer:** This application is for academic demonstration only. Its output is a dataset-based estimate, not a medical or psychological diagnosis, screening, treatment, or professional assessment. Do not use it to make health decisions about any person.

## Features

- Streamlit dashboard with Overview, New Prediction, Prediction History, About Project, How It Works, and Dataset & Model pages.
- Six inputs: study hours, extracurricular hours, sleep hours, social hours, physical activity hours, and GPA.
- Dataset-observed range checks and 24-hour daily time allocation validation.
- Saved Decision Tree model and comparison of Logistic Regression, Decision Tree, and Random Forest.
- General non-medical well-being suggestions.
- Session-only prediction history and TXT/CSV downloads.
- MongoDB persistence is optional and disabled by default.

## Dataset and model

The included CSV contains 2,000 rows and 8 columns. `Student_ID` is excluded from model inputs. The six input columns and target `Stress_Level` are described in `DATASET_SOURCE.md`. Evaluation scores in `results/` describe performance on this supplied dataset only; they are not a guarantee of performance on other students or datasets.

## Run on Windows

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the same terminal and activate again.

## Run on macOS / Linux

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

The saved model was packaged with scikit-learn 1.8.0 and Joblib 1.5.3. Keep the versions pinned in `requirements.txt`; if changing them, retrain the model in the new environment and rerun tests.

## Deploy to Streamlit Community Cloud

See [`DEPLOY_NOW.md`](DEPLOY_NOW.md) for the direct GitHub and Streamlit Community Cloud steps. The repository should contain the contents of this folder so `app.py` is at its root. Select Python 3.13 and `app.py` as the main file. Do not upload `.venv/`, `.env`, `.streamlit/secrets.toml`, passwords, tokens, or credentials. MongoDB is disabled by default; session-only history requires no secrets.

## Public demo privacy

The prediction form does not ask for a name, email, phone number, or student ID. History is session-only by default. Do not enter or store personal or sensitive student information. This demo does not provide user accounts or multi-user authorization.

## Project structure

```text
Student-stress-predictor/
├── app.py
├── requirements.txt
├── .python-version
├── README.md
├── DEPLOY_NOW.md
├── DATASET_SOURCE.md
├── dataset/
├── models/
├── results/
├── src/
├── tests/
├── docs/
└── .streamlit/
```
