import joblib
import numpy as np
import pandas as pd
import streamlit as st

bundle = joblib.load("rubber_yield_bundle.joblib")
model = bundle["model"]
columns = bundle["columns"]
trees = bundle["trees"]
q10 = bundle.get("interval_q10", -20.0)
q90 = bundle.get("interval_q90", 20.0)
conf_level = bundle.get("confidence_level", "80%")

st.title("Rubber Latex Yield Forecast (Prototype)")
st.caption("Simulated 50-tree data until real tapping logs are connected.")

col1, col2, col3 = st.columns(3)
selected_tree = col1.selectbox("Tree ID", trees)
start_date = col2.date_input("First planned tapping date")
horizon_days = col3.slider("Forecast window (days)", min_value=1, max_value=14, value=1)
rest_days = st.number_input("Days since previous tapping", min_value=1, max_value=14, value=2)

dates = pd.date_range(start=pd.to_datetime(start_date), periods=horizon_days, freq="D")
forecast_df = pd.DataFrame({
    "Tree ID": selected_tree,
    "Planned tapping date": dates.strftime("%Y-%m-%d"),
    "Rest Days": float(rest_days),
    "Confidence Level": conf_level,
})

day_of_year = dates.dayofyear
X_new = pd.DataFrame(0.0, index=np.arange(len(dates)), columns=columns)
if "Rest Days" in X_new.columns:
    X_new["Rest Days"] = float(rest_days)
if "sin_day" in X_new.columns:
    X_new["sin_day"] = np.sin(2 * np.pi * day_of_year / 365.25)
if "cos_day" in X_new.columns:
    X_new["cos_day"] = np.cos(2 * np.pi * day_of_year / 365.25)

tree_col = f"Tree ID_{selected_tree}"
if tree_col in X_new.columns:
    X_new[tree_col] = 1.0

preds = model.predict(X_new)
forecast_df["Predicted latex weight (g)"] = np.round(preds, 1)
forecast_df["Lower bound (g)"] = np.round(preds + q10, 1)
forecast_df["Upper bound (g)"] = np.round(preds + q90, 1)
forecast_df["Confidence level"] = conf_level

st.dataframe(
    forecast_df[[
        "Tree ID",
        "Planned tapping date",
        "Predicted latex weight (g)",
        "Lower bound (g)",
        "Upper bound (g)",
        "Confidence level",
    ]],
    use_container_width=True,
)
st.caption("80% range: about 8 out of 10 actual yields should fall between Lower bound (g) and Upper bound (g).")

metrics = bundle.get("metrics")
if metrics:
    st.subheader("Time-Based Evaluation (Last 14 Days)")
    m1, m2, m3 = st.columns(3)
    m1.metric("Baseline MAE (g)", f"{metrics['baseline_mae_g']:.1f}")
    m2.metric("Linear Reg MAE (g)", f"{metrics['model_mae_g']:.1f}")
    m3.metric("80% Coverage", f"{metrics['test_coverage_80_pct']:.1f}%")
