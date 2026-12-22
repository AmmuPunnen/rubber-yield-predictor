from datetime import date
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.title("Rubber Latex Yield Predictor")
st.write("Choose a tree, tapping date, and rest days to estimate latex yield.")

@st.cache_resource
def load_bundle():
    return joblib.load("rubber_yield_bundle.joblib")

bundle = load_bundle()
model = bundle["model"]
columns = bundle["columns"]
trees = bundle["trees"]

tree_id = st.selectbox("Select Tree ID", trees)
tap_date = st.date_input(
    "Select Tapping Date",
    value=date(2026, 1, 15),
    format="DD/MM/YYYY",
)
rest_days = st.slider("Rest Days Since Last Tapping", min_value=2, max_value=4, value=3)

if st.button("Predict Latex Weight"):
    day_num = pd.Timestamp(tap_date).dayofyear
    row = pd.DataFrame(0.0, index=[0], columns=columns)
    row["Rest Days"] = rest_days
    row["sin_day"] = np.sin(2 * np.pi * day_num / 365)
    row["cos_day"] = np.cos(2 * np.pi * day_num / 365)

    tree_col = f"Tree ID_{tree_id}"
    if tree_col in row.columns:
        row[tree_col] = 1

    prediction = model.predict(row)[0]
    st.metric(label="Estimated Latex Yield", value=f"{prediction:.1f} g")