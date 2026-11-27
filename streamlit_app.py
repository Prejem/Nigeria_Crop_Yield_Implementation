"""
Nigeria Crop Yield Predictor -- Streamlit web app.

Loads the trained Stacking Ensemble (Decision Tree + Random Forest + XGBoost
-> Ridge meta-learner) from models/stacking_ensemble.joblib and predicts
yield (tons/hectare) for 8 Nigerian staple crops.

All input ranges and defaults below come from the real LSMS-ISA training
data, so the model is never asked about values it has not seen.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

CROPS = ["Maize", "Cassava", "Sorghum", "Beans/Cowpea", "Yam", "Millet", "Rice", "Groundnut"]
ZONES = ["North Central", "North East", "North West", "South East", "South South", "South West"]

st.set_page_config(page_title="Nigeria Crop Yield Predictor", page_icon="🌾", layout="centered")


def find_file(pattern):
    """Find a file in models/ or next to the app, however the repo was uploaded."""
    for root in (BASE_DIR, BASE_DIR.parent, BASE_DIR.parent.parent):
        for folder in (root / "models", root):
            matches = sorted(folder.glob(pattern)) if folder.is_dir() else []
            if matches:
                return matches[0]
    matches = sorted(BASE_DIR.rglob(pattern))
    return matches[0] if matches else None


def list_repo_files(max_lines=60):
    lines = []
    for p in sorted(BASE_DIR.rglob("*")):
        rel = p.relative_to(BASE_DIR)
        if p.is_file() and not any(part.startswith(".") for part in rel.parts) and len(rel.parts) <= 4:
            lines.append(str(rel))
    return "\n".join(lines[:max_lines]) or "(no files found)"


# These raise (instead of returning None) when a file is missing, so a failed
# lookup is never cached and the app recovers as soon as the file is added.
@st.cache_resource
def load_model():
    path = find_file("stacking_ensemble*.joblib")
    if path is None:
        raise FileNotFoundError("stacking_ensemble.joblib")
    return joblib.load(path)


@st.cache_data
def _load_results_cached():
    path = find_file("results.json")
    if path is None:
        raise FileNotFoundError("results.json")
    with open(path) as f:
        return json.load(f)


def load_results():
    try:
        return _load_results_cached()
    except FileNotFoundError:
        return None


def main():
    st.title("🌾 Nigeria Crop Yield Predictor")
    st.caption(
        "Ensemble machine learning (Decision Tree + Random Forest + XGBoost, stacked with a "
        "Ridge meta-learner), trained on real LSMS-ISA household survey data for Nigeria "
        "(2010/11 to 2023/24), enriched with NASA POWER weather data."
    )

    try:
        pipe = load_model()
    except FileNotFoundError:
        st.error(
            "The trained model file (stacking_ensemble.joblib) was not found in this GitHub "
            "repository. Upload it to the repo (inside a folder named 'models', or next to "
            "streamlit_app.py), then reboot the app."
        )
        st.write("Files this app can currently see in your repository:")
        st.code(list_repo_files())
        st.stop()
    results = load_results()

    if results:
        m = results["results"]["stacking_ensemble"]
        st.sidebar.subheader("Overall model accuracy (test set)")
        st.sidebar.metric("R²", f"{m['R2']:.3f}")
        st.sidebar.metric("RMSE", f"{m['RMSE']:.2f} t/ha")
        st.sidebar.metric("MAE", f"{m['MAE']:.2f} t/ha")
        st.sidebar.caption(
            "Accuracy is moderate because this is real, noisy survey data pooled across "
            "8 crops. Treat predictions as decision-support estimates, not guarantees."
        )

    st.subheader("1. Crop and location")
    c1, c2 = st.columns(2)
    crop = c1.selectbox("Crop", CROPS)
    zone = c2.selectbox("Geopolitical zone", ZONES)
    plot_area = c1.number_input("Plot area (hectares)", 0.01, 65.0, 0.30, step=0.05)
    survey_year = c2.number_input("Year", 2011, 2030, 2024)

    st.subheader("2. Climate")
    c1, c2 = st.columns(2)
    rainfall = c1.slider("Total annual rainfall (mm)", 380, 3700, 1030)
    temp = c2.slider("Average temperature (°C)", 21.0, 30.0, 26.0, step=0.1)

    st.subheader("3. Farm inputs")
    c1, c2 = st.columns(2)
    nitrogen = c1.slider("Nitrogen applied (kg)", 0, 300, 0)
    inorganic = c1.checkbox("Inorganic fertilizer used", value=False)
    organic = c1.checkbox("Organic fertilizer used", value=False)
    irrigated = c2.checkbox("Irrigated", value=False)
    tractor = c2.checkbox("Tractor / mechanised", value=False)
    intercropped = c2.checkbox("Intercropped (several crops on the plot)", value=True)

    with st.expander("4. Soil and terrain (defaults = typical values in the training data)"):
        soil_fertility = st.slider("Soil fertility index", -4.2, 1.0, 0.27, step=0.01)
        st.caption("The indicators below are 0/1 flags from the survey's soil-quality module.")
        s1, s2, s3, s4 = st.columns(4)
        nutrient_avail = s1.selectbox("Nutrient availability", [0, 1], index=0)
        nutrient_ret = s2.selectbox("Nutrient retention", [0, 1], index=0)
        rooting = s3.selectbox("Rooting conditions", [0, 1], index=1)
        oxygen = s4.selectbox("Oxygen availability", [0, 1], index=1)
        s5, s6, s7 = st.columns(3)
        salts = s5.selectbox("Excess salts", [0, 1], index=1)
        toxicity = s6.selectbox("Toxicity", [0, 1], index=1)
        workability = s7.selectbox("Workability", [0, 1], index=1)
        t1, t2 = st.columns(2)
        elevation = t1.number_input("Elevation (m)", 0, 1600, 312)
        plot_slope = t2.slider("Plot slope (degrees)", 0.0, 60.0, 2.0)
        t3, t4 = st.columns(2)
        dist_market = t3.number_input("Distance to nearest market (km)", 0.0, 230.0, 63.0)
        dist_popcenter = t4.number_input("Distance to population centre (km)", 0.0, 160.0, 19.0)

    if st.button("Predict yield", type="primary"):
        row = pd.DataFrame([{
            "plot_area_GPS": plot_area,
            "nitrogen_kg": nitrogen,
            "inorganic_fertilizer": int(inorganic),
            "organic_fertilizer": int(organic),
            "irrigated": int(irrigated),
            "tractor": int(tractor),
            "elevation": elevation,
            "dist_market": dist_market,
            "dist_popcenter": dist_popcenter,
            "plot_slope": plot_slope,
            "soil_fertility_index": soil_fertility,
            "nutrient_availability": nutrient_avail,
            "nutrient_retention": nutrient_ret,
            "rooting_conditions": rooting,
            "oxygen_availability": oxygen,
            "excess_salts": salts,
            "toxicity": toxicity,
            "workability": workability,
            "intercropped": int(intercropped),
            "avg_temp_c": temp,
            "total_rainfall_mm": rainfall,
            "survey_year": survey_year,
            "rainfall_x_soil_fertility": rainfall * soil_fertility,
            "crop_clean": crop,
            "zone": zone,
        }])
        pred = max(float(pipe.predict(row)[0]), 0.0)
        st.success(f"### Predicted yield: {pred:.2f} tons/hectare")

        if results:
            cr = results["per_crop_results"]["stacking_ensemble"].get(crop)
            if cr:
                msg = (f"Model accuracy for **{crop}** on held-out test data: "
                       f"R² = {cr['R2']:.2f}, typical error ≈ ±{cr['MAE']:.1f} t/ha "
                       f"(based on {cr['n']:,} test plots).")
                if cr["R2"] < 0.2:
                    st.warning(msg + " Accuracy for this crop is weak, so treat this estimate with extra caution.")
                else:
                    st.info(msg)

    st.divider()
    st.caption("Research prototype built for a final-year project. Not agronomic advice.")


if __name__ == "__main__":
    main()
