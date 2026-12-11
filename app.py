import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

st.set_page_config(
    page_title="SpamGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styling ----------
st.markdown("""
<style>
    .stApp { background: #120f24; color: #ffffff; }
    [data-testid="stSidebar"] { background: #1b1736; }

    /* Force all text to white (main area + sidebar) */
    .stApp, .stApp p, .stApp span, .stApp label, .stApp li,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
    .stApp div, .stApp small, .stApp code,
    [data-testid="stSidebar"], [data-testid="stSidebar"] *,
    [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] *,
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *,
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] *,
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *,
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {
        color: #ffffff !important;
    }
    /* Input box: black text on a light background so it stays readable */
    textarea, [data-baseweb="textarea"], [data-baseweb="textarea"] > div,
    [data-baseweb="base-input"], input {
        background-color: #ffffff !important;
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        caret-color: #000000 !important;
    }
    textarea::placeholder, input::placeholder {
        color: #555555 !important;
        -webkit-text-fill-color: #555555 !important;
    }

    .hero {
        padding: 1.5rem 1.7rem; border-radius: 18px;
        background: linear-gradient(120deg, #2a1f5c, #4a2a7a);
        border: 1px solid #5b47a8; margin-bottom: 1rem;
    }
    .hero h1 { margin: 0; font-size: 2.15rem; }
    .hero p { margin: .45rem 0 0 0; }
    .metric-card {
        padding: 1rem; border-radius: 14px; background: #19142e;
        border: 1px solid #36296e; min-height: 115px;
    }
    .metric-label { font-size: .85rem; }
    .metric-value { font-size: 1.65rem; font-weight: 700; margin-top: .25rem; }
    .muted { font-size: .9rem; }
    .result-spam {
        padding: 1rem 1.2rem; border-radius: 14px;
        background: #3d1620; border: 1px solid #ff5c7a;
    }
    .result-ham {
        padding: 1rem 1.2rem; border-radius: 14px;
        background: #0f3a36; border: 1px solid #2dd4a7;
    }
    div.stButton > button[kind="primary"] {
        background: #7c5cff; border: 0; color: #ffffff !important; font-weight: 700;
        border-radius: 10px; min-height: 2.8rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------- Load saved model objects once ----------
@st.cache_resource
def load_artifacts(path, modified_time):
    # modified_time is included so replacing the file refreshes the cache
    bundle = joblib.load(path)
    required = {
        "nb_model", "rf_model", "xgb_model",
        "vectorizer_nb", "vectorizer_rf", "vectorizer_xgb"
    }
    missing = required.difference(bundle.keys())
    if missing:
        raise ValueError(
            "Model bundle is missing keys: " + ", ".join(sorted(missing))
        )
    return bundle

MODEL_PATH = "spam_voting_ensemble.pkl"

st.sidebar.markdown("## 🛡️ SpamGuard AI")
st.sidebar.caption("Three-model email classification")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    ["Email Scanner", "Analysis History", "About the Model"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Predictions run locally using your saved models.")

try:
    import os
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Could not find `{MODEL_PATH}`. Put it in the same folder as `app.py`."
        )
        st.stop()
    artifacts = load_artifacts(MODEL_PATH, os.path.getmtime(MODEL_PATH))
except Exception as exc:
    st.error(f"Could not load the saved model bundle: {exc}")
    st.info("Check that the file was saved from your trained notebook and contains all six model/vectorizer objects.")
    st.stop()

def predict_voting(message):
    messages = [message]
    nb_pred = int(artifacts["nb_model"].predict(
        artifacts["vectorizer_nb"].transform(messages)
    )[0])
    rf_pred = int(artifacts["rf_model"].predict(
        artifacts["vectorizer_rf"].transform(messages)
    )[0])
    xgb_pred = int(artifacts["xgb_model"].predict(
        artifacts["vectorizer_xgb"].transform(messages)
    )[0])
    votes = [nb_pred, rf_pred, xgb_pred]
    final_pred = int(sum(votes) >= 2)
    return final_pred, votes

def label_of(pred):
    return "SPAM" if int(pred) == 1 else "HAM"

# Session state stores only this session's scan history.
if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

if page == "Email Scanner":
    st.markdown("""
    <div class="hero">
      <h1>🛡️ SpamGuard AI</h1>
      <p>Analyze email text with a voting ensemble of Naive Bayes, Random Forest, and XGBoost.</p>
    </div>
    """, unsafe_allow_html=True)

    total_scans = len(st.session_state.scan_history)
    spam_scans = sum(item["final_result"] == "SPAM" for item in st.session_state.scan_history)
    ham_scans = total_scans - spam_scans

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Scans this session</div><div class="metric-value">{total_scans}</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Flagged as spam</div><div class="metric-value">{spam_scans}</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Classified as ham</div><div class="metric-value">{ham_scans}</div></div>', unsafe_allow_html=True)

    st.markdown("### Email scanner")
    default_demo = "Congratulations! You have won a free prize. Click here to claim your reward!"
    email_text = st.text_area(
        "Paste an email message",
        value=default_demo,
        height=220,
        placeholder="Paste the full email text here...",
        help="Your text is sent to the locally loaded models in this Streamlit app.",
    )
    left, right = st.columns([1, 4])
    with left:
        analyze = st.button("🔎 Analyze email", type="primary", use_container_width=True)
    with right:
        clear_text = st.button("Clear text", use_container_width=True)

    if clear_text:
        st.rerun()

    if analyze:
        if not email_text.strip():
            st.warning("Enter an email message before analyzing.")
        else:
            with st.spinner("Running all three models..."):
                final_pred, votes = predict_voting(email_text.strip())

            result = label_of(final_pred)
            st.session_state.scan_history.insert(0, {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "message": email_text.strip(),
                "nb": label_of(votes[0]),
                "rf": label_of(votes[1]),
                "xgb": label_of(votes[2]),
                "final_result": result,
                "spam_votes": int(sum(votes)),
            })

            st.markdown("### Analysis result")
            if final_pred == 1:
                st.markdown(
                    '<div class="result-spam"><h3>🚨 Spam detected</h3>'
                    '<p>The majority of the three models classified this message as spam.</p></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="result-ham"><h3>✅ Likely legitimate (ham)</h3>'
                    '<p>The majority of the three models classified this message as ham.</p></div>',
                    unsafe_allow_html=True,
                )

            st.markdown("### Individual model votes")
            model_cols = st.columns(3)
            model_info = [
                ("Naive Bayes", votes[0]),
                ("Random Forest", votes[1]),
                ("XGBoost", votes[2]),
            ]
            for col, (model_name, prediction) in zip(model_cols, model_info):
                with col:
                    st.metric(model_name, label_of(prediction))
                    st.caption("Vote: Spam" if prediction == 1 else "Vote: Ham")

            st.progress(sum(votes) / 3, text=f"Spam votes: {sum(votes)} of 3")
            st.caption("The bar represents the fraction of models voting spam; it is not a calibrated probability.")
            with st.expander("View analyzed email"):
                st.write(email_text.strip())

elif page == "Analysis History":
    st.markdown("""
    <div class="hero">
      <h1>📊 Analysis history</h1>
      <p>Review email scans made during this browser session.</p>
    </div>
    """, unsafe_allow_html=True)

    history = st.session_state.scan_history
    if not history:
        st.info("No scans yet. Go to Email Scanner and analyze an email to populate this page.")
    else:
        df_history = pd.DataFrame([
            {
                "Time": item["time"],
                "Result": item["final_result"],
                "Naive Bayes": item["nb"],
                "Random Forest": item["rf"],
                "XGBoost": item["xgb"],
                "Spam votes": f'{item["spam_votes"]}/3',
                "Email preview": item["message"][:100].replace("\n", " "),
            }
            for item in history
        ])
        st.dataframe(df_history, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download history as CSV",
            data=df_history.to_csv(index=False).encode("utf-8"),
            file_name="spamguard_analysis_history.csv",
            mime="text/csv",
        )
        if st.button("Clear analysis history"):
            st.session_state.scan_history = []
            st.rerun()

        counts = pd.Series([item["final_result"] for item in history]).value_counts()
        st.markdown("### Session summary")
        chart_df = pd.DataFrame({
            "Classification": ["SPAM", "HAM"],
            "Count": [int(counts.get("SPAM", 0)), int(counts.get("HAM", 0))],
        }).set_index("Classification")
        st.bar_chart(chart_df)

elif page == "About the Model":
    st.markdown("""
    <div class="hero">
      <h1>ℹ️ About the model</h1>
      <p>How the SpamGuard AI voting system makes a prediction.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ### Ensemble architecture

    1. **Naive Bayes** — receives text transformed by its own fitted CountVectorizer.
    2. **Random Forest** — receives text transformed by its own fitted CountVectorizer.
    3. **XGBoost** — receives text transformed by its own fitted CountVectorizer.
    4. **Majority voting** — the final label is spam when at least two models predict class `1`.

    ### Important limitations

    - This app assumes `1 = spam` and `0 = ham`; verify that mapping in all three training datasets.
    - The three models were trained on separate datasets. Voting quality depends on consistent label definitions and compatible data distributions.
    - The history is kept in Streamlit session state for the current session; it is not a permanent database.
    - This is a machine-learning classifier, not a guarantee that a message is safe.
    """)
