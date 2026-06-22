import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="House Price Prediction", page_icon="🏠")

# Load model
grid = joblib.load("rf_model.joblib")
df= pd.read_csv("cleaned_df.csv")

st.title("🏠 House Price Prediction App")

col1, col2 = st.columns([1, 2])

with col1:
    st.image("OIP (1).webp", width=250)

with col2:
    locations = sorted(df["location"].unique())
    location = st.selectbox("📍 Location", locations)

    bath = st.selectbox(
        "🚿 No of Bathrooms",
        [1, 2, 3, 4, 5]
    )

    sqft = st.slider(
        "📐 Sq.ft",
        min_value=300,
        max_value=5000,
        value=1000,
        step=100
    )

    bhk = st.selectbox(
        "🏠 BHK",
        [1, 2, 3, 4, 5]
    )

    if st.button("💰 Predict Price"):
        loc = df[df["location"] == location]["encoded_loc"].iloc[0]
        input_data = pd.DataFrame({
            "total_sqft": [sqft],
            "bath": [bath],
            "bhk": [bhk],
            "encoded_loc": [loc]
        })

        prediction = grid.predict(input_data)

        st.write(f"🏠 Predicted Price: ₹ {prediction[0]:.2f} Lakhs")