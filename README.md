# Nigeria Crop Yield Predictor

Streamlit web app for a final-year project: predicts yield (tons/hectare) for
8 Nigerian staple crops using a Stacking Ensemble (Decision Tree + Random
Forest + XGBoost -> Ridge), trained on LSMS-ISA GHS-Panel household survey data
enriched with NASA POWER weather data.

Run locally:
    pip install -r requirements.txt
    streamlit run streamlit_app.py

Deploy: Streamlit Community Cloud, main file `streamlit_app.py`, Python 3.12.
