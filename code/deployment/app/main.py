import logging
import os

import requests
import streamlit as st

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Configuration
API_URL = os.getenv("API_URL", "http://localhost:8000/predict")

# Streamlit UI
st.set_page_config(page_title="California Housing Price Predictor", layout="centered")

st.title("🏡 California Housing Price Predictor")
st.markdown("""
    Enter the features of a house in California to get a predicted median house value.
""")

# Input fields for features
st.header("House Features")

with st.form("prediction_form"):
    medinc = st.number_input("Median Income (tens of thousands of dollars)", min_value=0.0, max_value=15.0, value=3.8, format="%.2f")
    house_age = st.number_input("Median House Age (years)", min_value=0.0, max_value=60.0, value=29.0, format="%.1f")
    ave_rooms = st.number_input("Average Number of Rooms", min_value=0.0, max_value=15.0, value=5.4, format="%.2f")
    ave_bedrms = st.number_input("Average Number of Bedrooms", min_value=0.0, max_value=5.0, value=1.1, format="%.2f")
    population = st.number_input("Block Population", min_value=0, max_value=36000, value=1425)
    ave_occup = st.number_input("Average House Occupancy", min_value=0.0, max_value=10.0, value=3.0, format="%.2f")
    latitude = st.number_input("Latitude", min_value=32.0, max_value=42.0, value=34.05, format="%.4f")
    longitude = st.number_input("Longitude", min_value=-125.0, max_value=-114.0, value=-118.25, format="%.4f")

    submitted = st.form_submit_button("Predict House Value")

    if submitted:
        features = {
            "MedInc": medinc,
            "HouseAge": house_age,
            "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms,
            "Population": float(population),
            "AveOccup": ave_occup,
            "Latitude": latitude,
            "Longitude": longitude,
        }

        try:
            logging.info(f"Sending prediction request to API: {API_URL}")
            response = requests.post(API_URL, json=features)
            response.raise_for_status()
            prediction_in_10k = response.json().get("prediction")
            st.success(f"**Predicted Median House Value:** ${prediction_in_10k:,.2f} (in tens of thousands of dollars)")
            st.info(f"This means the predicted value is approximately ${prediction_in_10k * 10000:,.2f}")
        except requests.exceptions.ConnectionError:
            st.error("Could not connect to the prediction API. Please ensure the API is running.")
            logging.error(f"Connection error to API: {API_URL}")
        except requests.exceptions.RequestException as e:
            st.error(f"An error occurred during prediction: {e}")
            logging.error(f"Request error: {e}")
        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")
            logging.error(f"Unexpected error: {e}")
