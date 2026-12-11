# 🛡️ SpamGuard AI

SpamGuard AI is a Streamlit web app that classifies email text as **spam** or **ham** (legitimate) using a majority-voting ensemble of three machine-learning models:

- **Naive Bayes**
- **Random Forest**
- **XGBoost**

Each model uses its own fitted `CountVectorizer`. The final label is **spam** when at least two of the three models vote spam. All predictions run locally from your saved model file.

---

## Features

- **Email Scanner**: paste an email and see the final verdict plus each model's individual vote
- **Analysis History**: review scans from the current session, download them as CSV, and view a spam/ham chart
- **About the Model**: short explanation of the ensemble and its limitations
- Dark indigo/violet theme with white text and a black-on-white input box

---

## Project structure

```
.
├── app.py                      # Streamlit application
├── spam_voting_ensemble.pkl    # Saved model bundle (you provide this)
└── README.md
```

---

## Requirements

- Python 3.9 or newer
- Packages:
  - `streamlit`
  - `pandas`
  - `numpy`
  - `joblib`
  - `scikit-learn`
  - `xgboost`

Install everything with:

```bash
pip install streamlit pandas numpy joblib scikit-learn xgboost
```

---

## Model file format

`spam_voting_ensemble.pkl` must be saved with `joblib` as a dictionary containing exactly these six keys:

| Key | Description |
|---|---|
| `nb_model` | Trained Naive Bayes classifier |
| `rf_model` | Trained Random Forest classifier |
| `xgb_model` | Trained XGBoost classifier |
| `vectorizer_nb` | Fitted vectorizer used with Naive Bayes |
| `vectorizer_rf` | Fitted vectorizer used with Random Forest |
| `vectorizer_xgb` | Fitted vectorizer used with XGBoost |

Example of saving it from your notebook:

```python
import joblib

joblib.dump({
    "nb_model": nb_model,
    "rf_model": rf_model,
    "xgb_model": xgb_model,
    "vectorizer_nb": vectorizer_nb,
    "vectorizer_rf": vectorizer_rf,
    "vectorizer_xgb": vectorizer_xgb,
}, "spam_voting_ensemble.pkl")
```

Place the file in the same folder as `app.py`. The app shows an error if the file or any key is missing.

---

## Running the app

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

---

## How it works

1. The pasted text is transformed by each model's own vectorizer.
2. Each model predicts `1` (spam) or `0` (ham).
3. If the sum of the three votes is 2 or more, the message is labeled **SPAM**; otherwise **HAM**.

The progress bar shows the fraction of models voting spam. It is **not** a calibrated probability.

---

## Customizing the look

All colors live in the `<style>` block near the top of `app.py`. Change the hex values there to restyle the app, for example the page background (`.stApp`), the sidebar, the hero banner gradient, or the primary button color.

---

## Limitations

- The app assumes `1 = spam` and `0 = ham`. Verify this mapping in all three training datasets.
- The three models were trained on separate datasets, so ensemble quality depends on consistent label definitions and compatible data.
- Scan history lives in Streamlit session state only. It is not saved permanently and is lost when the session ends.
- This is a machine-learning classifier, not a guarantee that a message is safe. Be careful with suspicious links and attachments.
