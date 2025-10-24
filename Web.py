import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from tensorflow import keras
import warnings
import os # To check for file existence

# Suppress TensorFlow INFO messages and warnings
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' # Suppress TensorFlow C++ level warnings

# --- Constants ---
MODEL_FILENAME = 'csat_predictor_dl_refined.keras'
PREPROCESSOR_FILENAME = 'csat_preprocessor_refined.joblib'

# --- Load Preprocessor and Model ---
@st.cache_resource # Cache the loaded model and preprocessor
def load_resources():
    """Loads the preprocessor and Keras model."""
    try:
        preprocessor = joblib.load(PREPROCESSOR_FILENAME)
        print("Preprocessor loaded successfully.")
    except FileNotFoundError:
        st.error(f"Preprocessor file '{PREPROCESSOR_FILENAME}' not found. Please ensure it's in the correct directory and run the training script.")
        st.stop()
    except Exception as e:
        st.error(f"Error loading preprocessor: {e}")
        st.stop()

    try:
        model = keras.models.load_model(MODEL_FILENAME)
        print("Keras model loaded successfully.")
    except FileNotFoundError:
        st.error(f"Keras model file '{MODEL_FILENAME}' not found. Please ensure it's in the correct directory and run the training script.")
        st.stop()
    except Exception as e:
        st.error(f"Error loading Keras model: {e}")
        st.stop()

    return preprocessor, model

preprocessor, dl_model = load_resources()

# --- Unique Values for Selectboxes ---
# !!! IMPORTANT: Replace these example lists with the ACTUAL unique values
# You can get these by running the helper Python code block provided earlier
# based on your "Customer_Satisfaction.csv" file.
categories = ['Product Queries', 'Order Related', 'Returns', 'Cancellation', 'Feedback', 'Refund Related', 'General Enquiry', 'Escalation', 'Offers & Cashback', 'Shopzilla Related', 'Payment Related', 'Others'] # <<< REPLACE
sub_categories = ['Life Insurance', 'Product Specific Information', 'Installation/demo', 'Reverse Pickup Enquiry', 'Not Needed', 'Order status enquiry', 'Request for order cancellation', 'Refund Enquiry', 'Seller Cancelled Order', 'Return request', 'Reverse pickup confirmation', 'Request for early delivery', 'Product not working', 'Product Comparison', 'Non-receipt of Refund', 'Replacement related', 'Product Price related', 'Feedback on Product experience', 'Call drop/Disconnection', 'Account Related', 'Return policy enquiry', 'Payment Failed', 'Offers related enquiries', 'Feedback on Delivery experience', 'Request for Invoice', 'Product Usage assistance', 'Return Pickup Schedule', 'Technical issue', 'Warranty related', 'Request for Service centre details', 'UnProfessional Behaviour', 'Delay in delivery', 'Wrong Delivery Address', 'Product Damage', 'Fake order', 'Unable to place order', 'Order confirmation related', 'Non-receipt of Cashback', 'Cashback Enquiry', 'Feedback on Call experience', 'Defective product', 'Out of Stock related', 'Wrong Product Delivered', 'Fraud transaction enquiry', 'Order related informations', 'Product Availability', 'Replacement request', 'Quality Issue', 'Feedback on Logistics experience', 'Non-receipt of COD refund', 'Others', 'Payment mode related', 'Return eligibility enquiry', 'Delivery Address change', 'Delayed refund', 'Delayed Reverse pickup', 'EMI related enquiry'] # <<< REPLACE (This list might be very long!)
channel_names = ['Outcall', 'Inbound', 'Social Media'] # Assuming these are the unique values, replace if different
tenure_buckets = ['On Job Training', '0-30', '31-60', '61-90', '>90'] # Should match the order used in OrdinalEncoder
product_categories = ['Mobile', 'Others', 'Audio', 'TV', 'LifeStyle', 'Small Appliances', 'Large Appliances', 'Mobile Accessories', 'Home'] # <<< REPLACE

# --- Page Configuration ---
st.set_page_config(
    page_title="Shopzilla CSAT Score Predictor (DL)",
    page_icon="🤖",
    layout="wide"
)

# --- App Title and Description ---
st.title("🤖 Shopzilla CSAT Score Predictor (Deep Learning)")
st.markdown("""
Uses a trained Neural Network to predict the Customer Satisfaction (CSAT) score (1-5) based on interaction details.
""")
# [Image of neural network diagram]

# --- Business Use Cases Section ---
with st.expander("🚀 Business Use Cases"):
    # (Same as before, relevant for CSAT)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Identify At-Risk Interactions")
        st.write("Predict low CSAT scores to proactively address potential customer dissatisfaction before the survey.")
        st.subheader("Agent Performance Insights")
        st.write("Analyze how factors like agent tenure or response time impact predicted CSAT.")
    with col2:
        st.subheader("Prioritize Follow-ups")
        st.write("Focus customer service recovery efforts on interactions predicted to have low satisfaction.")
        st.subheader("Understand Satisfaction Drivers")
        st.write("See how different issue categories, products, or response times influence predicted CSAT.")


# --- Sidebar for User Inputs ---
st.sidebar.header("Input Interaction Details")

# Match feature names used during training (lowercase with underscores)
category = st.sidebar.selectbox("Issue Category", options=categories, index=0)
sub_category = st.sidebar.selectbox("Issue Sub-category", options=sub_categories, index=0)
channel_name = st.sidebar.selectbox("Channel Name", options=channel_names, index=0)
tenure_bucket = st.sidebar.selectbox("Agent Tenure Bucket", options=tenure_buckets, index=0)
product_category = st.sidebar.selectbox("Product Category", options=product_categories, index=0)
response_time_hours = st.sidebar.number_input("Response Time (hours)", min_value=0.0, max_value=200.0, value=1.0, step=0.1) # Increased max value
item_price = st.sidebar.number_input("Item Price", min_value=0.0, value=999.0, step=10.0) # Using default median from training

# --- Prediction Logic and Display ---
if st.sidebar.button("Predict CSAT Score", type="primary"):
    # Create a DataFrame matching the training feature names and order
    # The order MUST match the 'features' list used when creating the ColumnTransformer in training
    input_data_dict = {
        'category': [category],
        'sub-category': [sub_category],
        'channel_name': [channel_name],
        'tenure_bucket': [tenure_bucket],
        'product_category': [product_category],
        'response_time': [response_time_hours],
        'item_price': [item_price]
    }
    input_df = pd.DataFrame(input_data_dict)

    # Define the exact feature order used during preprocessor fitting
    # Make sure this matches the `features` list in csat_predictor_dl_refined.py
    ordered_features = [
        'category', 'sub-category', 'channel_name', 'tenure_bucket',
        'product_category', 'response_time', 'item_price'
    ]

    try:
        # Reorder DataFrame columns to match the training order
        input_df_ordered = input_df[ordered_features]
    except KeyError as e:
         st.error(f"Input data is missing expected feature columns: {e}. Check the 'ordered_features' list in the Streamlit script.")
         st.stop()
    except Exception as e:
         st.error(f"Error reordering input columns: {e}")
         st.stop()

    st.subheader("Prediction Result")
    st.write("Inputs Provided:")
    st.dataframe(input_df_ordered) # Show the ordered input data

    with st.spinner('Preprocessing input and predicting...'):
        try:
            # 1. Preprocess the input using the loaded preprocessor
            input_processed = preprocessor.transform(input_df_ordered)
            st.write(f"Shape after preprocessing: {input_processed.shape}") # Debug output

            # 2. Make prediction using the loaded Keras model
            prediction = dl_model.predict(input_processed)
            predicted_score_float = prediction[0][0] # Keras predict returns a 2D array

            # 3. Round to nearest integer and clamp between 1 and 5
            predicted_score_int = int(np.round(predicted_score_float))
            predicted_score_clamped = max(1, min(5, predicted_score_int)) # Ensure score is between 1 and 5

            st.metric(label="Predicted CSAT Score (1-5)", value=predicted_score_clamped)
            st.caption(f"Raw prediction value: {predicted_score_float:.2f}")

        except ValueError as e:
            st.error(f"Value Error during prediction: {e}")
            st.write("This might happen if the input data format doesn't match what the preprocessor expects (e.g., categorical values not seen during training and handle_unknown='error' was used, or incorrect data types).")
            # Optionally display more details for debugging
            # st.write("Processed Input (first 10 features):")
            # st.write(input_processed[:, :10])
        except Exception as e:
            st.error(f"An unexpected error occurred during prediction: {e}")


else:
    st.info("Adjust the interaction details in the sidebar and click 'Predict CSAT Score'.")

# --- Footer or additional info ---
st.markdown("---")
st.caption(f"Model: `{MODEL_FILENAME}`, Preprocessor: `{PREPROCESSOR_FILENAME}`")