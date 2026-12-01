# Public academic demo deployment checklist

## Local run

- [ ] Use Python 3.13.
- [ ] Create and activate `.venv`.
- [ ] Install `requirements.txt`.
- [ ] Run `python -m unittest discover -s tests -v`.
- [ ] Run `python -m streamlit run app.py`.

## Browser smoke tests

- [ ] Overview and Dataset & Model pages load.
- [ ] Six input fields appear on New Prediction.
- [ ] Default values create a prediction.
- [ ] Values outside observed dataset ranges are blocked.
- [ ] Time allocation not totalling 24 hours is blocked.
- [ ] Prediction History shows the active session records.
- [ ] TXT and CSV downloads work.
- [ ] Academic disclaimer is visible.
- [ ] MongoDB remains disabled for the public demo.

## Streamlit Community Cloud

- [ ] Push the project contents to GitHub with `app.py` at repository root.
- [ ] Do not commit `.venv/`, `.env`, `.streamlit/secrets.toml`, passwords, tokens, or credentials.
- [ ] Create a Streamlit app with main file path `app.py`.
- [ ] Select Python 3.13.
- [ ] Keep MongoDB disabled; no secrets are needed for session-only history.
- [ ] Deploy and repeat the browser smoke tests using the public URL.

This is an academic demonstration, not a medical or psychological assessment tool. Do not collect personal or sensitive student information.
