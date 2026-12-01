# Deploy this academic demo

## 1. Run locally on Windows

Open this folder in VS Code. In the terminal run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

If PowerShell blocks environment activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again.

## 2. Publish to GitHub

1. Create a new GitHub repository.
2. Upload the contents of this project folder (so `app.py` is at the repository root).
3. Do not upload `.venv/`, `.env`, `.streamlit/secrets.toml`, passwords, tokens, or database credentials.
4. Keep MongoDB disabled for this public academic demo. Session-only history works without secrets.

## 3. Deploy on Streamlit Community Cloud

1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Choose **Create app** and select your repository and branch.
3. Set **Main file path** to `app.py`.
4. In Advanced settings, choose Python **3.13**. This matches `.python-version` and the model's Python 3.13 compatibility check.
5. Deploy. Streamlit installs packages from `requirements.txt`.
6. Open the generated public URL and run the smoke tests below.

## 4. Public URL smoke test

- Overview page loads and charts appear.
- New Prediction page displays six inputs.
- Default values generate a prediction.
- Values outside the dataset-observed ranges are blocked.
- Daily time inputs that do not total 24 hours are blocked.
- Prediction result and general suggestions display.
- Prediction History works for the current browser session.
- TXT and CSV downloads work.
- Dataset & Model page displays model information and evaluation charts.
- The academic-use disclaimer is visible.

## 5. Important operating note

This is a public academic demonstration, not a medical or psychological assessment tool. Do not collect personal or sensitive student information. MongoDB is disabled by default; history is session-only.
