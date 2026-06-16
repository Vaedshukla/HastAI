import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="hastAI - About Project",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Shared with Home)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&family=Outfit:wght@400;600;800&display=swap');

.stApp {
    background-color: #0b0f19;
    font-family: 'Inter', sans-serif;
    color: #f8fafc;
}

.page-title {
    font-family: 'Outfit', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 0.5rem;
    border-bottom: 2px solid #6366f1;
    padding-bottom: 0.5rem;
}

.card {
    background: rgba(30, 41, 59, 0.65);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 2rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.3);
}

.card h3 {
    font-family: 'Outfit', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: #38bdf8;
    margin-top: 0;
    margin-bottom: 1rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    padding-bottom: 0.5rem;
}

.tech-tag {
    display: inline-block;
    background: rgba(99, 102, 241, 0.2);
    border: 1px solid rgba(99, 102, 241, 0.4);
    color: #a5b4fc;
    border-radius: 9999px;
    padding: 0.25rem 0.75rem;
    font-size: 0.85rem;
    font-weight: 600;
    margin-right: 0.5rem;
    margin-bottom: 0.5rem;
}

.roadmap-item {
    margin-bottom: 1.25rem;
    border-left: 2px solid #6366f1;
    padding-left: 1rem;
}

.roadmap-phase {
    font-weight: bold;
    color: #38bdf8;
    font-family: 'Outfit', sans-serif;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='page-title'>📖 About hastAI Project</div>", unsafe_allow_html=True)

# Tabs Navigation
tab_overview, tab_arch, tab_stack, tab_dev = st.tabs([
    "💡 Project Overview", 
    "🏗️ System Architecture", 
    "⚙️ Tech Stack & Roadmap", 
    "👥 Developer Information"
])

# ----------------- Tab 1: Overview & Accessibility Impact -----------------
with tab_overview:
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="card">
            <h3>Project Purpose</h3>
            <p><strong>hastAI</strong> (derived from the Sanskrit word <em>'Hasta'</em> meaning hand) is an assistive tool built to bridge the communication gap for individuals with speech or hearing impairments.</p>
            <p>Sign language is a highly expressive visual medium, but very few people outside the deaf and hard-of-hearing community can understand it. By leveraging low-cost webcam hardware and modern AI edge architectures, hastAI translates signs into natural speech in real-time, allowing users to converse naturally with anyone in their vicinity.</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
        <div class="card">
            <h3>Accessibility & Inclusion Impact</h3>
            <ul>
                <li><strong>Empowerment</strong>: Gives non-verbal users a digital vocal presence, improving self-reliance in public spaces like retail, transport, and hospitals.</li>
                <li><strong>Inclusion</strong>: Reduces social isolation by enabling fluid everyday social interactions without requiring the interlocutor to learn sign language.</li>
                <li><strong>Affordability</strong>: Relies entirely on client-side browser execution (no expensive hardware or high-latency backend speech servers).</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

# ----------------- Tab 2: Architecture & Data Flow -----------------
with tab_arch:
    st.markdown("""
    <div class="card">
        <h3>Gesture-to-Speech Processing Flow</h3>
        <p>The system transforms camera coordinates into spoken word audio in real-time:</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Textual diagram representation + Mermaid Flowchart
    st.markdown("""
    ```mermaid
    flowchart TD
        A[Camera Stream] -->|Extracts BGR Frame| B[MediaPipe Detection]
        B -->|Locates 21 Joints| C[21 Hand Landmarks]
        C -->|Translates to relative wrist offset| D[63 Relative Features]
        D -->|Feeds feedforward MLP model| E[Keras Neural Network]
        E -->|Categorizes sign probabilities| F[Word Prediction]
        F -->|Applies 10-frame hysteresis| G[Sentence Builder]
        G -->|Sends sentence text| H[Speech Engine]
        H -->|Speech Synthesis API| I[Audio Output]
    ```
    """)
    
    st.write(
        "Each frame is evaluated at the edge. By computing relative coordinate offsets relative to the wrist "
        "(Landmark 0), the feature vector becomes independent of where the hand is shown in the frame, making "
        "predictions highly robust to hand translations."
    )

# ----------------- Tab 3: Tech Stack & Future Roadmap -----------------
with tab_stack:
    col_st, col_rm = st.columns(2)
    
    with col_st:
        st.markdown("""
        <div class="card">
            <h3>Technology Stack</h3>
            <p><strong>Frontend Dashboard</strong></p>
            <span class="tech-tag">Streamlit</span>
            <span class="tech-tag">Streamlit WebRTC</span>
            <span class="tech-tag">Vanilla HTML5/CSS3</span>
            <p style="margin-top: 1rem;"><strong>Machine Learning & Computer Vision</strong></p>
            <span class="tech-tag">TensorFlow / Keras</span>
            <span class="tech-tag">MediaPipe Hands</span>
            <span class="tech-tag">OpenCV</span>
            <span class="tech-tag">Scikit-Learn</span>
            <p style="margin-top: 1rem;"><strong>Analytics & Visualizations</strong></p>
            <span class="tech-tag">Plotly Express</span>
            <span class="tech-tag">Pandas / NumPy</span>
            <p style="margin-top: 1rem;"><strong>Audio Synthesis</strong></p>
            <span class="tech-tag">HTML5 SpeechSynthesis API</span>
        </div>
        """, unsafe_allow_html=True)
        
    with col_rm:
        st.markdown("""
        <div class="card">
            <h3>Future Development Roadmap</h3>
            
            <div class="roadmap-item">
                <div class="roadmap-phase">Phase 1: Dynamic Gesture Sequences</div>
                <p>Integrate Recurrent Neural Networks (RNNs) or LSTMs to identify moving gestures (like 'Thanks' or 'Help') rather than static hand poses.</p>
            </div>
            
            <div class="roadmap-item">
                <div class="roadmap-phase">Phase 2: Vocabulary Expansion</div>
                <p>Record additional gesture templates to support full spelling alphabets (ASL A-Z) and numbers 0-9.</p>
            </div>
            
            <div class="roadmap-item">
                <div class="roadmap-phase">Phase 3: NLP Autocorrect Grammar</div>
                <p>Pass accumulated words into a lightweight client-side Large Language Model (LLM) or auto-correct helper to form grammatically correct sentences.</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ----------------- Tab 4: Developer Info -----------------
with tab_dev:
    st.markdown("""
    <div class="card">
        <h3>Developer & Project Metadata</h3>
        <p>This project was developed as an academic portfolio/hackathon demonstration to highlight edge machine learning applications in web systems.</p>
        <p><strong>Project Name:</strong> hastAI (v2.0 Upgrade)<br>
        <strong>Focus:</strong> Assistive AI, Client-Side ML Inference, Edge Computing, Computer Vision.<br>
        <strong>Deployment Target:</strong> Streamlit Community Cloud</p>
        <hr style="border-color: rgba(255,255,255,0.05); margin: 1.5rem 0;">
        <p style="font-size: 0.9rem; color: #64748b;">Developed for educational and social impact demonstrations. 🤟</p>
    </div>
    """, unsafe_allow_html=True)
