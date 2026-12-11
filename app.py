import datetime as dt

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Airline Delay Predictor", page_icon="✈️", layout="centered")

CAT_COLS = ["op_unique_carrier", "origin", "dest"]
NUM_COLS = ["month", "day_of_month", "day_of_week", "dep_hour", "distance"]

# In the training data day_of_week must be checked once with df["day_of_week"].unique().
# If it is 1-7 (Monday=1) keep 1. If it is 0-6 (Monday=0) change this to 0.
DOW_OFFSET = 1


@st.cache_resource
def load_artifacts():
    model = joblib.load("hgb_model.pkl")
    prep = joblib.load("hgb_prep.pkl")
    return model, prep


model, prep = load_artifacts()
carriers, origins, dests = [list(c) for c in prep.named_transformers_["cat"].categories_]


def pick(options, preferred):
    return options.index(preferred) if preferred in options else 0


st.title("✈️ Airline Delay Predictor")
st.write(
    "Enter the details of a scheduled flight. The model estimates the risk that it "
    "will arrive **15 minutes or more late**, using only information known before departure."
)

with st.form("flight_form"):
    c1, c2, c3 = st.columns(3)
    carrier = c1.selectbox("Airline", carriers, index=pick(carriers, "AA"))
    origin = c2.selectbox("Origin airport", origins, index=pick(origins, "ORD"))
    dest = c3.selectbox("Destination airport", dests, index=pick(dests, "LAX"))

    c4, c5, c6 = st.columns(3)
    date = c4.date_input("Flight date", value=dt.date.today() + dt.timedelta(days=7))
    dep_time = c5.time_input("Scheduled departure", value=dt.time(17, 30))
    distance = c6.number_input("Distance (miles)", min_value=30, max_value=5000, value=1744, step=10)

    submitted = st.form_submit_button("Predict delay risk", use_container_width=True)

if submitted:
    if origin == dest:
        st.warning("Origin and destination are the same. Please choose different airports.")
    else:
        row = pd.DataFrame([{
            "op_unique_carrier": carrier,
            "origin": origin,
            "dest": dest,
            "month": date.month,
            "day_of_month": date.day,
            "day_of_week": date.weekday() + DOW_OFFSET,
            "dep_hour": dep_time.hour,
            "distance": distance,
        }])
        X = prep.transform(row[CAT_COLS + NUM_COLS])
        score = float(model.predict_proba(X)[0, 1])

        if score >= 0.60:
            level, show = "High", st.error
        elif score >= 0.40:
            level, show = "Medium", st.warning
        else:
            level, show = "Low", st.success

        st.subheader("Result")
        m1, m2 = st.columns(2)
        m1.metric("Delay risk score", f"{score:.0%}")
        m2.metric("Risk level", level)
        st.progress(min(max(score, 0.0), 1.0))
        show(f"{carrier} {origin} → {dest} on {date:%d %b %Y} at {dep_time:%H:%M}: **{level} delay risk**.")
        st.caption(
            "The score is a ranking signal and not an exact probability, because the model "
            "was trained with balanced class weights."
        )

with st.expander("About this model"):
    st.markdown(
        """
- **Model:** HistGradientBoosting classifier, trained on about 1 million of 5.57 million flights
- **Test performance (1.39 million unseen flights):** ROC-AUC 0.723, recall 0.65 and precision 0.34 for delayed flights
- **Inputs:** airline, origin, destination, month, day, weekday, departure hour and distance
- **Limitation:** weather and the delay of the previous flight are not available, so predictions are indicative only
- **Project:** Airline Delay Prediction using Machine Learning, B.Tech CSE, Synergy Institute of Engineering and Technology
"""
    )
