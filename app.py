import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="hastAI - Sign Language to Speech System",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&family=Outfit:wght@400;600;800&display=swap');

/* Main Body styling */
.stApp {
    background-color: #0b0f19;
    font-family: 'Inter', sans-serif;
    color: #f8fafc;
}

/* Header Banner */
.main-header {
    background: linear-gradient(135deg, #6366f1 0%, #06b6d4 100%);
    padding: 3rem;
    border-radius: 20px;
    margin-bottom: 2.5rem;
    text-align: center;
    box-shadow: 0 15px 30px -5px rgba(0, 0, 0, 0.4), 0 10px 15px -6px rgba(0, 0, 0, 0.4);
    position: relative;
    overflow: hidden;
}

.logo-text {
    font-family: 'Outfit', sans-serif;
    font-weight: 800;
    font-size: 4.5rem;
    color: #ffffff;
    letter-spacing: -2px;
    margin: 0;
    text-shadow: 0 4px 10px rgba(0,0,0,0.15);
}

.logo-subtext {
    font-size: 1.4rem;
    color: #e2e8f0;
    margin-top: 0.5rem;
    font-weight: 300;
    letter-spacing: 1px;
}

/* Feature Grid Cards */
.feature-card {
    background: rgba(30, 41, 59, 0.65);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 2rem;
    height: 100%;
    box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.3);
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}

.feature-card:hover {
    transform: translateY(-5px);
    border-color: rgba(99, 102, 241, 0.4);
    box-shadow: 0 15px 35px -10px rgba(99, 102, 241, 0.25), 0 4px 20px -2px rgba(0, 0, 0, 0.3);
}

.feature-icon {
    font-size: 2.5rem;
    margin-bottom: 1rem;
}

.feature-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
    color: #38bdf8;
    margin-bottom: 0.75rem;
}

.feature-desc {
    font-size: 0.95rem;
    color: #94a3b8;
    line-height: 1.5;
}

/* Quick Start section */
.section-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.8rem;
    font-weight: 700;
    color: #ffffff;
    margin-top: 2.5rem;
    margin-bottom: 1.5rem;
    border-left: 4px solid #6366f1;
    padding-left: 1rem;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### 🤟 hastAI v2.0")
    st.info("Supported Signs:\n\nHello, Yes, No, Thanks, Help")
    st.markdown("---")
    st.markdown("Use the navigation sidebar to jump between pages.")

# Header Banner
st.markdown("""
<div class="main-header">
    <div class="logo-text">hastAI v2.0</div>
    <div class="logo-subtext">Interactive Sign Language to Speech Communication System</div>
</div>
""", unsafe_allow_html=True)

st.write(
    "Welcome to **hastAI v2.0**, an AI-powered assistive communication platform that translates static sign language "
    "gestures into real-time spoken audio. Built with computer vision and deep learning, it empowers people with "
    "speech or hearing impairments to communicate naturally with those who do not know sign language."
)

# ----------------- Feature Grid -----------------
st.markdown("<div class='section-title'>Explore Platform Features</div>", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🤟</div>
        <div class="feature-title">Live Recognition</div>
        <div class="feature-desc">
            Translate hand gestures from your webcam in real-time. Supports browser-native WebRTC for cloud deployments and direct OpenCV hooks for local testing.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🗣️</div>
        <div class="feature-title">Speech Synthesis</div>
        <div class="feature-desc">
            Convert accumulated sentences into natural speech using browser-native APIs. Supports manual triggering and auto-speak mode to prevent repeated audio spam.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">📊</div>
        <div class="feature-title">Model Evaluation</div>
        <div class="feature-desc">
            Explore predictive accuracy. Features Plotly charts for Confusion Matrices, Precision, Recall, and F1 metrics for deeper performance analysis.
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

col4, col5, col6 = st.columns(3)

with col4:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🧹</div>
        <div class="feature-title">Dataset Manager</div>
        <div class="feature-desc">
            Monitor and clean collected gestures. Detects class imbalances, previews dataset CSV files, and offers deletion controls to prune corrupted samples.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">💻</div>
        <div class="feature-title">Demo Mode</div>
        <div class="feature-desc">
            No webcam? No problem. Use Demo Mode to simulate landmarks for individual signs and run end-to-end model classifications instantly.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col6:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">📄</div>
        <div class="feature-title">Export Dialogue</div>
        <div class="feature-desc">
            Download your translated conversation transcript as a .txt file at any point during live recognition for record-keeping.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ----------------- Quick Start Guide -----------------
st.markdown("<div class='section-title'>Quick Start Steps</div>", unsafe_allow_html=True)

st.markdown("""
1. **Set Up Camera / Demo Mode**: Go to the **Live Recognition** page via the sidebar navigation. Choose your camera source (Cloud WebRTC or Local OpenCV) or select **Demo Mode** if you don't have a webcam.
2. **Train Model (If Required)**: If you are running locally and have no trained model, run `python train_model.py` in your terminal to train on synthetic data or your collected dataset.
3. **Start Recognizing**: Show your hand gesture in front of the camera (or select a sign in Demo Mode) and wait for the model to classify.
4. **Trigger Speech**: Press the **Speak Sentence** button to hear the output, or enable **Auto Speak** to translate sentences as they form.
5. **Manage Data / Evaluate**: Inspect model accuracy using **Model Evaluation** or refine training samples in the **Dataset Manager** page.
""")
