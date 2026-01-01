import streamlit as st
import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf
import plotly.graph_objects as go
import plotly.express as px

# Page config
st.set_page_config(
    page_title="Fashion MNIST Classifier",
    page_icon="👕",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    try:
        return tf.keras.models.load_model("my_model.keras")
    except:
        st.error("⚠️ Model file 'my_model.keras' not found. Please ensure it's in the same directory.")
        return None

model = load_model()

# Header
st.markdown('<div class="main-header"><h1>👕 Fashion MNIST Classifier</h1><p>AI-powered clothing recognition from grayscale images</p></div>', unsafe_allow_html=True)

# Class names and emojis
class_info = {
    "T-shirt/top": "👕",
    "Trouser": "👖",
    "Pullover": "🧥",
    "Dress": "👗",
    "Coat": "🧥",
    "Sandal": "👡",
    "Shirt": "👔",
    "Sneaker": "👟",
    "Bag": "👜",
    "Ankle boot": "🥾"
}
class_names = list(class_info.keys())

# Sidebar
with st.sidebar:
    st.header("ℹ️ About")
    st.write("""
    This classifier uses a neural network trained on the Fashion MNIST dataset 
    to identify clothing items from 28×28 grayscale images.
    """)
    
    st.header("📊 Model Info")
    if model:
        st.write(f"**Total Parameters:** {model.count_params():,}")
        st.write(f"**Input Shape:** 28×28×1")
        st.write(f"**Classes:** {len(class_names)}")
    
    st.header("🎨 Draw Mode")
    enable_draw = st.checkbox("Enable drawing canvas", value=False)
    
    st.header("📈 Visualization")
    show_top_n = st.slider("Show top N predictions", 3, 10, 5)

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 Upload or Draw Image")
    
    if not enable_draw:
        uploaded_file = st.file_uploader(
            "Choose an image (preferably 28×28 grayscale)",
            type=["png", "jpg", "jpeg"],
            help="Upload a clear image of a clothing item on white background"
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file).convert("L")
            original_size = image.size
            image = image.resize((28, 28), Image.Resampling.LANCZOS)
            
            # Display both original and resized
            img_col1, img_col2 = st.columns(2)
            with img_col1:
                st.write("**Original**")
                st.image(uploaded_file, width=150)
            with img_col2:
                st.write("**Processed (28×28)**")
                # Upscale for display
                display_img = image.resize((150, 150), Image.Resampling.NEAREST)
                st.image(display_img, width=150)
            
            img_array = np.array(image) / 255.0
    else:
        st.info("👆 Draw a clothing item in the canvas below (works best with simple shapes)")
        
        # Simple drawing canvas using text area workaround
        st.write("Use an external drawing tool to create a 28×28 image, then upload it above.")
        st.write("Or use the file uploader with drawing mode disabled.")
        img_array = None

with col2:
    st.subheader("🎯 Prediction Results")
    
    if model and (not enable_draw and uploaded_file) or (enable_draw and 'img_array' in locals() and img_array is not None):
        if 'img_array' in locals() and img_array is not None:
            # Reshape for model
            img_input = img_array.reshape(1, 28, 28)
            
            # Predict with progress
            with st.spinner("🤔 Analyzing image..."):
                predictions = model.predict(img_input, verbose=0)
            
            predicted_class = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class]
            
            # Display prediction with emoji
            st.success(f"## {class_info[class_names[predicted_class]]} {class_names[predicted_class]}")
            
            # Confidence meter
            st.metric("Confidence", f"{confidence*100:.1f}%")
            
            # Confidence interpretation
            if confidence > 0.9:
                st.info("🎯 Very confident prediction!")
            elif confidence > 0.7:
                st.info("✅ Good confidence level")
            elif confidence > 0.5:
                st.warning("⚠️ Moderate confidence - image may be ambiguous")
            else:
                st.warning("❌ Low confidence - try a clearer image")

# Full width visualizations
if model and (not enable_draw and uploaded_file):
    if 'predictions' in locals():
        st.markdown("---")
        
        # Top predictions
        top_indices = np.argsort(predictions[0])[::-1][:show_top_n]
        top_probs = predictions[0][top_indices]
        top_classes = [class_names[i] for i in top_indices]
        top_emojis = [class_info[c] for c in top_classes]
        
        viz_col1, viz_col2 = st.columns([1, 1])
        
        with viz_col1:
            st.subheader(f"📊 Top {show_top_n} Predictions")
            
            # Create horizontal bar chart with Plotly
            fig = go.Figure(go.Bar(
                x=top_probs * 100,
                y=[f"{emoji} {name}" for emoji, name in zip(top_emojis, top_classes)],
                orientation='h',
                marker=dict(
                    color=top_probs * 100,
                    colorscale='Viridis',
                    showscale=False
                ),
                text=[f"{p*100:.1f}%" for p in top_probs],
                textposition='auto',
            ))
            
            fig.update_layout(
                xaxis_title="Confidence (%)",
                yaxis_title="",
                height=300,
                margin=dict(l=0, r=0, t=20, b=0),
                yaxis=dict(autorange="reversed")
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with viz_col2:
            st.subheader("🔍 All Class Probabilities")
            
            # Create a polar chart for all classes
            all_probs = predictions[0] * 100
            
            fig2 = go.Figure()
            
            fig2.add_trace(go.Scatterpolar(
                r=all_probs,
                theta=[f"{class_info[c]} {c}" for c in class_names],
                fill='toself',
                marker=dict(color='rgb(102, 126, 234)'),
                line=dict(color='rgb(118, 75, 162)', width=2)
            ))
            
            fig2.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 100]
                    )
                ),
                showlegend=False,
                height=350,
                margin=dict(l=80, r=80, t=20, b=20)
            )
            
            st.plotly_chart(fig2, use_container_width=True)
        
        # Detailed probabilities table
        with st.expander("📋 View All Class Probabilities"):
            prob_data = []
            for i, (name, prob) in enumerate(zip(class_names, predictions[0])):
                prob_data.append({
                    "Rank": i + 1,
                    "Class": f"{class_info[name]} {name}",
                    "Probability": f"{prob:.4f}",
                    "Percentage": f"{prob*100:.2f}%"
                })
            
            st.table(prob_data)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>💡 <b>Tips for best results:</b> Use clear images with clothing items on light backgrounds. 
        The model works best with images similar to Fashion MNIST dataset samples.</p>
    </div>
""", unsafe_allow_html=True)