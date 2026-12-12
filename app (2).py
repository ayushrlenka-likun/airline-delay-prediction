import datetime as dt

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Airline Delay Predictor", page_icon="✈️", layout="wide")

CAT_COLS = ["op_unique_carrier", "origin", "dest"]
NUM_COLS = ["month", "day_of_month", "day_of_week", "dep_hour", "distance"]

# Check once with df["day_of_week"].unique() in the notebook.
# If it is 1-7 (Monday=1) keep 1. If it is 0-6 (Monday=0) change this to 0.
DOW_OFFSET = 1

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
.result-card {border-radius: 14px; padding: 1.2rem 1.5rem; color: #ffffff;}
.result-card .label {font-size: 0.95rem; opacity: 0.9; margin: 0;}
.result-card .score {font-size: 3.2rem; font-weight: 700; line-height: 1.1; margin: 0.1rem 0;}
.result-card .level {font-size: 1.2rem; font-weight: 600; margin: 0;}
.result-card .route {font-size: 0.95rem; opacity: 0.95; margin-top: 0.6rem;}
.low {background: #1E8E5A;} .med {background: #C47F00;} .high {background: #C0392B;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    return joblib.load("hgb_model.pkl"), joblib.load("hgb_prep.pkl")


@st.cache_data
def load_route_distances():
    try:
        d = pd.read_csv("route_distance.csv")
        return {(r.origin, r.dest): int(r.distance) for r in d.itertuples()}
    except FileNotFoundError:
        return {}


model, prep = load_artifacts()
carriers, origins, dests = [list(c) for c in prep.named_transformers_["cat"].categories_]
route_distance = load_route_distances()


def score(rows: pd.DataFrame):
    X = prep.transform(rows[CAT_COLS + NUM_COLS])
    return model.predict_proba(X)[:, 1]


def pick(options, preferred):
    return options.index(preferred) if preferred in options else 0


# ---------- quick examples (set the widgets through session state)
EXAMPLES = {
    "Chicago to Los Angeles, evening": ("AA", "ORD", "LAX", dt.time(17, 30)),
    "Atlanta to New York, morning": ("DL", "ATL", "LGA", dt.time(8, 0)),
    "San Francisco to Denver, afternoon": ("UA", "SFO", "DEN", dt.time(14, 0)),
}
EXAMPLES = {k: v for k, v in EXAMPLES.items()
            if v[0] in carriers and v[1] in origins and v[2] in dests}


def apply_example(name):
    c, o, d, t = EXAMPLES[name]
    st.session_state["carrier"], st.session_state["origin"] = c, o
    st.session_state["dest"], st.session_state["dep_time"] = d, t


# ---------- sidebar
with st.sidebar:
    st.header("About")
    st.write(
        "Predicts whether a flight will arrive **15 minutes or more late**, "
        "using only information known before departure."
    )
    st.metric("Best model ROC-AUC", "0.723")
    st.caption("HistGradientBoosting, tested on 1.39 million unseen flights.")
    st.divider()
    st.caption(
        "Weather and the delay of the previous flight are not available to the model, "
        "so results are indicative only."
    )

# ---------- header
st.title("✈️ Airline Delay Predictor")
st.caption("B.Tech CSE project | Python, Scikit-learn, Streamlit")

tab_predict, tab_perf, tab_about = st.tabs(["Predict", "Model performance", "About the project"])

# =====================================================================
with tab_predict:
    if EXAMPLES:
        st.write("**Try an example**")
        cols = st.columns(len(EXAMPLES))
        for col, name in zip(cols, EXAMPLES):
            col.button(name, on_click=apply_example, args=(name,))

    left, right = st.columns([1.1, 1], gap="large")

    with left:
        st.subheader("Flight details")
        carrier = st.selectbox("Airline", carriers, index=pick(carriers, "AA"), key="carrier")
        a, b = st.columns(2)
        origin = a.selectbox("From (origin)", origins, index=pick(origins, "ORD"), key="origin")
        dest = b.selectbox("To (destination)", dests, index=pick(dests, "LAX"), key="dest")

        known = route_distance.get((origin, dest)) or route_distance.get((dest, origin))
        c, d = st.columns(2)
        date = c.date_input("Flight date", value=dt.date.today() + dt.timedelta(days=7), key="date")
        dep_time = d.time_input("Scheduled departure", value=dt.time(17, 30), key="dep_time")
        distance = st.number_input("Distance (miles)", min_value=30, max_value=5000,
                                   value=known or 1000, step=10)
        if known:
            st.caption("Distance filled from the route data. You can edit it.")
        elif route_distance:
            st.caption("This route is not in the data, please enter the distance.")

        go = st.button("Predict delay risk", type="primary")

    with right:
        st.subheader("Prediction")
        if not go:
            st.info("Choose the flight details and press **Predict delay risk**.")
        elif origin == dest:
            st.warning("Origin and destination are the same. Please choose different airports.")
        else:
            base = {
                "op_unique_carrier": carrier, "origin": origin, "dest": dest,
                "month": date.month, "day_of_month": date.day,
                "day_of_week": date.weekday() + DOW_OFFSET,
                "dep_hour": dep_time.hour, "distance": distance,
            }
            s = float(score(pd.DataFrame([base]))[0])
            level, css = (("High", "high") if s >= 0.60 else ("Medium", "med") if s >= 0.40
                          else ("Low", "low"))
            st.markdown(
                f"""
<div class="result-card {css}">
  <p class="label">Delay risk score</p>
  <p class="score">{s:.0%}</p>
  <p class="level">{level} risk of arriving 15+ minutes late</p>
  <p class="route">{carrier} | {origin} → {dest} | {date:%d %b %Y} at {dep_time:%H:%M}</p>
</div>
""",
                unsafe_allow_html=True,
            )
            st.progress(min(max(s, 0.0), 1.0))
            st.caption(
                "The score is a ranking signal and not an exact probability, because the model "
                "was trained with balanced class weights."
            )

    if go and origin != dest:
        st.divider()
        st.subheader("How the risk changes with departure hour")
        sweep = pd.DataFrame([{**base, "dep_hour": h} for h in range(24)])
        chart = pd.DataFrame({"Delay risk score": score(sweep)},
                             index=pd.Index(range(24), name="Departure hour"))
        st.line_chart(chart, height=260)
        best = int(chart["Delay risk score"].idxmin())
        worst = int(chart["Delay risk score"].idxmax())
        st.caption(
            f"For this airline, route and date, the model gives the lowest score for departures "
            f"around {best:02d}:00 and the highest around {worst:02d}:00."
        )

# =====================================================================
with tab_perf:
    st.subheader("Model comparison")
    st.write("Test set: 1,393,054 unseen flights. Precision, recall and F1 are for the delayed class.")
    perf = pd.DataFrame(
        {
            "Model": ["Logistic Regression", "SGD Classifier", "HistGradientBoosting"],
            "Training rows": ["200,000", "5,572,213", "1,000,000"],
            "Accuracy": [0.62, 0.62, 0.67],
            "Precision": [0.30, 0.30, 0.34],
            "Recall": [0.62, 0.62, 0.65],
            "F1": [0.40, 0.40, 0.45],
            "ROC-AUC": [0.661, 0.664, 0.723],
        }
    )
    st.dataframe(perf, hide_index=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("ROC-AUC (best)", "0.723", "+0.06 vs linear models")
    c2.metric("Recall (delayed flights)", "0.65")
    c3.metric("Precision (delayed flights)", "0.34")

    st.write("**ROC-AUC by model**")
    st.bar_chart(perf.set_index("Model")["ROC-AUC"], height=260)

    st.write("**Confusion matrix of the best model**")
    cm = pd.DataFrame(
        [[746209, 359892], [99826, 187127]],
        index=["Actually not delayed", "Actually delayed"],
        columns=["Predicted not delayed", "Predicted delayed"],
    )
    st.dataframe(cm.style.format("{:,}"))
    st.caption(
        "The model finds 65% of the delayed flights. Precision is limited because schedule-only "
        "features cannot see weather or the previous flight's delay."
    )

# =====================================================================
with tab_about:
    st.subheader("About the project")
    st.markdown(
        """
**Problem:** predict whether a flight will arrive 15 minutes or more late, before it departs.

**Data:** about 7 million flight records (Kaggle). Cancelled flights were removed, and columns that are
only known after departure were excluded to avoid data leakage.

**Inputs:** airline, origin, destination, month, day, weekday, departure hour and distance.

**Models compared:** Logistic Regression, SGD Classifier and HistGradientBoosting
(best: ROC-AUC 0.723).

**Limitations:** no weather, air-traffic or previous-flight data, so precision is limited.

**Team:** Ayush Ranjan Lenka, Omm Prakash Behera, Satya Prakash Mallik, Anurag Parida.
Guide: Prof. Smruti Ranjan Dash, Synergy Institute of Engineering and Technology, Dhenkanal.
"""
    )
