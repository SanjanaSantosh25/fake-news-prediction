import os
import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go

# Configuration
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# Setup page layout and style
st.set_page_config(
    page_title="Fake News Predictor",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling using CSS injection
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');

    /* Global Fonts & Theme */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main {
        background-color: #0f111a;
        color: #f1f3f9;
    }
    
    /* Header Styles */
    .header-container {
        padding: 2.5rem 1.5rem;
        background: linear-gradient(135deg, #1e1e30 0%, #0d0d1e 100%);
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.2);
        border: 1px solid rgba(255, 255, 255, 0.05);
        text-align: center;
    }
    .main-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #ff8a00, #e52e71, #9b51e0);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1.15rem;
        color: #a0aec0;
        font-weight: 300;
    }
    
    /* Card Glassmorphic container */
    .glass-card {
        background: rgba(30, 30, 50, 0.6);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border-radius: 16px;
        padding: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.4);
        margin-bottom: 1.5rem;
    }
    
    /* Predict Button Styling */
    div.stButton > button {
        background: linear-gradient(90deg, #e52e71 0%, #ff8a00 100%);
        color: white;
        font-weight: 600;
        font-size: 1.1rem;
        padding: 0.6rem 2.5rem;
        border-radius: 30px;
        border: none;
        box-shadow: 0 4px 15px rgba(229, 46, 113, 0.4);
        transition: all 0.3s ease;
        width: 100%;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(229, 46, 113, 0.6);
        background: linear-gradient(90deg, #ff8a00 0%, #e52e71 100%);
        color: white;
    }
    div.stButton > button:active {
        transform: translateY(1px);
    }
    
    /* Result Badges */
    .result-badge-real {
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid #10b981;
        padding: 0.75rem 1.5rem;
        border-radius: 12px;
        font-weight: 700;
        font-size: 2.2rem;
        text-align: center;
        text-shadow: 0 0 10px rgba(16, 185, 129, 0.3);
        box-shadow: inset 0 0 10px rgba(16, 185, 129, 0.1);
        margin-bottom: 1rem;
    }
    .result-badge-fake {
        background: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid #ef4444;
        padding: 0.75rem 1.5rem;
        border-radius: 12px;
        font-weight: 700;
        font-size: 2.2rem;
        text-align: center;
        text-shadow: 0 0 10px rgba(239, 68, 68, 0.3);
        box-shadow: inset 0 0 10px rgba(239, 68, 68, 0.1);
        margin-bottom: 1rem;
    }
    
    /* Sidebar styling tweaks */
    .css-1633qpa {
        background-color: #0b0c13 !important;
    }
    .sidebar-section {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 12px;
        padding: 1rem;
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- Helper Functions -----------------
def fetch_model_info():
    """Fetch model statistics from backend API."""
    try:
        res = requests.get(f"{BACKEND_URL}/model-info", timeout=3)
        if res.status_code == 200:
            return res.json()
    except Exception:
        pass
    return None

def check_backend_health():
    """Verify backend server connection."""
    try:
        res = requests.get(f"{BACKEND_URL}/health", timeout=2)
        return res.status_code == 200
    except Exception:
        return False

# ----------------- UI Layout -----------------

# Header Section
st.markdown("""
<div class="header-container">
    <div class="main-title">Fake News Prediction Engine</div>
    <div class="subtitle">Evaluate news authenticity instantly using NLP and Scikit-Learn Classifiers</div>
</div>
""", unsafe_allow_html=True)

# Sidebar setup
st.sidebar.markdown("### ⚙️ System Status")
backend_online = check_backend_health()

if backend_online:
    st.sidebar.success("🟢 Backend Service: Online")
else:
    st.sidebar.error("🔴 Backend Service: Offline")
    st.sidebar.warning("Make sure the FastAPI backend is running at: " + BACKEND_URL)

# Fetch Model Information
model_info = fetch_model_info() if backend_online else None

st.sidebar.markdown("### 🧠 Active Classifier Details")
if model_info:
    st.sidebar.markdown(f"""
    <div class="sidebar-section">
        <b>Model Type:</b><br>{model_info.get('model_name', 'N/A')}<br><br>
        <b>Validation metrics:</b><br>
        Accuracy: {model_info.get('metrics', {}).get('accuracy', 0.0)*100:.1f}%<br>
        F1-Score: {model_info.get('metrics', {}).get('f1_score', 0.0)*100:.1f}%<br>
        Precision: {model_info.get('metrics', {}).get('precision', 0.0)*100:.1f}%<br>
        Recall: {model_info.get('metrics', {}).get('recall', 0.0)*100:.1f}%
    </div>
    """, unsafe_allow_html=True)
else:
    st.sidebar.markdown("""
    <div class="sidebar-section" style="color: #a0aec0;">
        No active model metadata available. Please ensure your models are trained and your backend is connected.
    </div>
    """, unsafe_allow_html=True)

# Main Form and Output
col1, col2 = st.columns([3, 2], gap="large")

with col1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### ✍️ Input News Article details")
    
    news_title = st.text_input(
        "News Title / Headline", 
        placeholder="Type the headline of the article here...", 
        help="Optional, but concatenating headline adds contextual signals to the model."
    )
    
    news_text = st.text_area(
        "News Article Text Content", 
        placeholder="Copy and paste the full body text of the news article here...", 
        height=320,
        help="The primary body content for the NLP pipeline."
    )
    
    predict_clicked = st.button("Analyze Authenticity")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    if predict_clicked:
        if not news_text.strip():
            st.error("⚠️ Please enter the news article text to run the analysis.")
        elif not backend_online:
            st.error("🔌 Unable to reach the prediction backend. Please verify your connection status.")
        else:
            with st.spinner("Analyzing text patterns and vocabulary..."):
                try:
                    payload = {"title": news_title, "text": news_text}
                    res = requests.post(f"{BACKEND_URL}/predict", json=payload, timeout=5)
                    
                    if res.status_code == 200:
                        pred_data = res.json()
                        prediction = pred_data["prediction"]
                        confidence = pred_data["confidence"]
                        probs = pred_data["probabilities"]
                        cleaned_text = pred_data["cleaned_text"]
                        
                        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                        st.markdown("### 📊 Prediction Result")
                        
                        # High contrast alert box
                        if prediction == "real":
                            st.markdown(f'<div class="result-badge-real">REAL NEWS</div>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<div class="result-badge-fake">FAKE NEWS</div>', unsafe_allow_html=True)
                            
                        st.markdown(f"<p style='text-align: center; color: #a0aec0; font-size: 1.1rem;'>Confidence Score: <b>{confidence * 100:.2f}%</b></p>", unsafe_allow_html=True)
                        
                        # Plotly gauge chart for premium look
                        fig = go.Figure(go.Indicator(
                            mode = "gauge+number",
                            value = confidence * 100,
                            domain = {'x': [0, 1], 'y': [0, 1]},
                            title = {'text': "Confidence Probability (%)", 'font': {'size': 16, 'color': '#a0aec0'}},
                            number = {'font': {'color': '#f1f3f9'}},
                            gauge = {
                                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#a0aec0"},
                                'bar': {'color': "#10b981" if prediction == "real" else "#ef4444"},
                                'bgcolor': "rgba(0,0,0,0)",
                                'borderwidth': 2,
                                'bordercolor': "rgba(255,255,255,0.1)",
                                'steps': [
                                    {'range': [0, 50], 'color': 'rgba(255,255,255,0.02)'},
                                    {'range': [50, 85], 'color': 'rgba(255,255,255,0.05)'},
                                    {'range': [85, 100], 'color': 'rgba(255,255,255,0.08)'}
                                ],
                            }
                        ))
                        
                        fig.update_layout(
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)',
                            font={'color': "#f1f3f9"},
                            height=250,
                            margin=dict(l=20, r=20, t=40, b=20)
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                        st.markdown('</div>', unsafe_allow_html=True)
                        
                        # Interactive pipeline details
                        with st.expander("🛠️ Intermediate NLP Preprocessing Steps"):
                            st.write("**Original Text Length:**", len(news_title + " " + news_text), "characters")
                            st.write("**Preprocessed Token Count:**", len(cleaned_text.split()), "tokens")
                            st.markdown("##### Preprocessed String sent to Model:")
                            st.code(cleaned_text, language="text")
                            
                            st.markdown("##### Processing details:")
                            st.markdown("""
                            1. **Lowercasing**: All characters standard to lowercase.
                            2. **Number Filtering**: Removed numeric instances.
                            3. **Punctuation Stripping**: Replaced non-character punctuation marks.
                            4. **Stopwords Exclusion**: Standard English terms (e.g. 'the', 'is', 'on') omitted.
                            5. **Lemmatization**: Tokens reduced to root forms (e.g., 'analyzes' -> 'analyze').
                            """)
                    else:
                        st.error(f"❌ Backend error: {res.json().get('message', 'Failed to run prediction.')}")
                except Exception as e:
                    st.error(f"❌ Inference Request Failed: {e}")
    else:
        # Default placeholder panel when no action taken yet
        st.markdown('<div class="glass-card" style="text-align: center; padding: 4.5rem 2rem;">', unsafe_allow_html=True)
        st.markdown("### 🔍 Awaiting Input")
        st.markdown("<p style='color: #a0aec0;'>Enter article title and body content, then click <b>'Analyze Authenticity'</b> to visualize model prediction results here.</p>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
