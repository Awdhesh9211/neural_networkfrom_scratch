import streamlit as st
import numpy as np
import tensorflow as tf
import joblib
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# ---------------------------------
# Page config
# ---------------------------------
st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ---------------------------------
# Custom CSS
# ---------------------------------
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 600;
        border: none;
        padding: 0.75rem;
        font-size: 1.1rem;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------
# Load model & scalers
# ---------------------------------
@st.cache_resource
def load_all():
    try:
        model = tf.keras.models.load_model("house_price_model.keras")
        scaler = joblib.load("scaler.pkl")
        try:
            y_scaler = joblib.load("y_scaler.pkl")
        except:
            y_scaler = None
        return model, scaler, y_scaler, None
    except Exception as e:
        return None, None, None, str(e)

model, scaler, y_scaler, error = load_all()

# ---------------------------------
# Header
# ---------------------------------
st.markdown('<h1 class="main-header">🏠 California House Price Predictor</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Predict housing prices using machine learning based on California housing data</p>', unsafe_allow_html=True)

if error:
    st.error(f"⚠️ Error loading model: {error}")
    st.info("This is a demo interface. Please ensure model files are available.")
    st.stop()

# ---------------------------------
# Sidebar for inputs
# ---------------------------------
with st.sidebar:
    st.header("📊 Input Features")
    st.markdown("---")
    
    st.subheader("📍 Location")
    longitude = st.slider("Longitude", -125.0, -113.0, -118.0, 0.1, 
                         help="West-East position in California")
    latitude = st.slider("Latitude", 32.0, 42.0, 34.0, 0.1,
                        help="South-North position in California")
    
    st.markdown("---")
    st.subheader("🏘️ Property Details")
    housingMedianAge = st.slider("Housing Median Age (years)", 1.0, 52.0, 20.0, 1.0)
    totalRooms = st.slider("Total Rooms", 2.0, 40000.0, 2000.0, 100.0)
    totalBedrooms = st.slider("Total Bedrooms", 1.0, 6500.0, 400.0, 50.0)
    
    st.markdown("---")
    st.subheader("👥 Demographics")
    population = st.slider("Population", 3.0, 35000.0, 1000.0, 100.0)
    households = st.slider("Households", 1.0, 6000.0, 400.0, 50.0)
    medianIncome = st.slider("Median Income (×$10k)", 0.5, 15.0, 3.0, 0.1,
                            help="Median income in tens of thousands of dollars")

# ---------------------------------
# Main content area
# ---------------------------------
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📈 Calculated Metrics")
    
    # Feature engineering
    rooms_per_household = totalRooms / households if households > 0 else 0
    bedrooms_per_household = totalBedrooms / households if households > 0 else 0
    population_per_household = population / households if households > 0 else 0
    bedroom_ratio = totalBedrooms / totalRooms if totalRooms > 0 else 0
    
    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    
    with metric_col1:
        st.metric("Rooms per Household", f"{rooms_per_household:.1f}")
    with metric_col2:
        st.metric("Bedrooms per Household", f"{bedrooms_per_household:.1f}")
    with metric_col3:
        st.metric("People per Household", f"{population_per_household:.1f}")
    with metric_col4:
        st.metric("Bedroom Ratio", f"{bedroom_ratio:.2%}")

with col2:
    st.subheader("🗺️ Location Preview")
    location_df = pd.DataFrame({
        'lat': [latitude],
        'lon': [longitude]
    })
    st.map(location_df, zoom=5)

# ---------------------------------
# Prepare input for prediction
# ---------------------------------
X_input = np.array([[
    longitude,
    latitude,
    housingMedianAge,
    totalRooms,
    totalBedrooms,
    population,
    households,
    medianIncome,
    rooms_per_household,
    population_per_household
]])

# ---------------------------------
# Prediction section
# ---------------------------------
st.markdown("---")
st.subheader("🔮 Price Prediction")

col_pred1, col_pred2, col_pred3 = st.columns([1, 2, 1])

with col_pred2:
    if st.button("🎯 PREDICT HOUSE PRICE", use_container_width=True):
        with st.spinner("Analyzing features and predicting..."):
            try:
                # Scale input
                X_scaled = scaler.transform(X_input)
                
                # Predict
                prediction = model.predict(X_scaled, verbose=0)
                
                # Inverse transform if y_scaler exists
                if y_scaler is not None:
                    prediction = y_scaler.inverse_transform(prediction)
                
                price = prediction[0][0]
                
                # Display result with animation
                st.success("✅ Prediction Complete!")
                
                # Large price display
                st.markdown(f"""
                    <div style='text-align: center; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                         border-radius: 15px; margin: 1rem 0;'>
                        <h1 style='color: white; font-size: 3rem; margin: 0;'>
                            ${price:,.0f}
                        </h1>
                        <p style='color: rgba(255,255,255,0.9); margin-top: 0.5rem;'>
                            Estimated Median House Value
                        </p>
                    </div>
                """, unsafe_allow_html=True)
                
                # Price breakdown
                st.subheader("💡 Price Insights")
                
                insight_col1, insight_col2, insight_col3 = st.columns(3)
                
                with insight_col1:
                    price_per_room = price / totalRooms if totalRooms > 0 else 0
                    st.metric("Price per Room", f"${price_per_room:,.0f}")
                
                with insight_col2:
                    price_per_household = price / households if households > 0 else 0
                    st.metric("Price per Household", f"${price_per_household:,.0f}")
                
                with insight_col3:
                    income_multiplier = price / (medianIncome * 10000) if medianIncome > 0 else 0
                    st.metric("Price-to-Income Ratio", f"{income_multiplier:.1f}x")
                
                # Comparison chart
                st.subheader("📊 Price Distribution Context")
                
                # Simulated price ranges for context
                ranges = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
                values = [100000, 200000, 300000, 450000, 500000]
                colors = ['#FF6B6B', '#FFA500', '#FFD93D', '#6BCF7F', '#4ECDC4']
                
                # Find where prediction falls
                prediction_range = 'Medium'
                if price < 150000:
                    prediction_range = 'Very Low'
                elif price < 250000:
                    prediction_range = 'Low'
                elif price < 350000:
                    prediction_range = 'Medium'
                elif price < 450000:
                    prediction_range = 'High'
                else:
                    prediction_range = 'Very High'
                
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=ranges,
                    y=values,
                    marker_color=colors,
                    text=[f'${v:,.0f}' for v in values],
                    textposition='auto',
                ))
                
                fig.add_hline(y=price, line_dash="dash", line_color="red",
                             annotation_text=f"Your Prediction: ${price:,.0f}",
                             annotation_position="right")
                
                fig.update_layout(
                    title="California Housing Price Ranges (Reference)",
                    xaxis_title="Price Category",
                    yaxis_title="Median Price ($)",
                    showlegend=False,
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                st.info(f"🎯 Your predicted price falls in the **{prediction_range}** range for California housing.")
                
            except Exception as e:
                st.error(f"❌ Prediction error: {str(e)}")

# ---------------------------------
# Feature importance display
# ---------------------------------
st.markdown("---")
with st.expander("ℹ️ About This Model"):
    st.markdown("""
    ### How It Works
    This predictor uses a neural network trained on California housing data to estimate median house values.
    
    **Key Features Used:**
    - **Location**: Geographic coordinates (longitude, latitude)
    - **Property Age**: Median age of houses in the block
    - **Size**: Total rooms and bedrooms
    - **Demographics**: Population, households, and median income
    - **Derived Features**: Rooms per household, population density
    
    **Model Details:**
    - Algorithm: Deep Neural Network
    - Training Data: California Housing Dataset
    - Features: 10 input features with engineered variables
    
    **Note**: Predictions are estimates based on historical data and may not reflect current market conditions.
    """)

# ---------------------------------
# Footer
# ---------------------------------
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>Built with Streamlit • Powered by TensorFlow</p>
        <p style='font-size: 0.9rem;'>Data source: California Housing Dataset</p>
    </div>
""", unsafe_allow_html=True)