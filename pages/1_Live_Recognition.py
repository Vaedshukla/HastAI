import streamlit as st
import cv2
import numpy as np
import time
import os
import av
import plotly.graph_objects as go
import streamlit.components.v1 as components

import importlib
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

# Force reload the utility module to clear Python's internal memory cache
import utils.mediapipe_utils
importlib.reload(utils.mediapipe_utils)
from utils.mediapipe_utils import HandDetector

# Force reload model utils as well
import utils.model_utils
importlib.reload(utils.model_utils)
from utils.model_utils import load_hastai_model, predict_sign, get_mock_landmarks

# Constants
CLASSES = ["Hello", "Yes", "No", "Thanks", "Help"]
MODEL_PATH = "model/hastAI_model.h5"

# Page config
st.set_page_config(
    page_title="hastAI - Live Sign Recognition",
    page_icon="🤟",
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
    padding: 1.5rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.3);
}

.card h3 {
    font-family: 'Outfit', sans-serif;
    font-size: 1rem;
    font-weight: 600;
    color: #94a3b8;
    margin-top: 0;
    margin-bottom: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.075em;
}

.metric-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 1rem;
}

.metric-card {
    background: rgba(15, 23, 42, 0.4);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    text-align: left;
}

.metric-val {
    font-family: 'Outfit', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: #38bdf8;
    margin-top: 0.25rem;
}

.sign-text-large {
    font-family: 'Outfit', sans-serif;
    font-size: 4.5rem;
    font-weight: 800;
    color: #38bdf8;
    text-align: center;
    margin: 0.5rem 0;
    text-shadow: 0 0 25px rgba(56, 189, 248, 0.35);
}

.conf-text-large {
    font-family: 'Outfit', sans-serif;
    font-size: 4.5rem;
    font-weight: 800;
    color: #10b981;
    text-align: center;
    margin: 0.5rem 0;
    text-shadow: 0 0 25px rgba(16, 185, 129, 0.35);
}

.sentence-text {
    font-size: 1.6rem;
    font-weight: 500;
    color: #f8fafc;
    background-color: #090d16;
    padding: 1.5rem;
    border-radius: 12px;
    border: 1px solid #1e293b;
    min-height: 100px;
    white-space: normal;
    word-wrap: break-word;
    box-shadow: inset 0 2px 8px rgba(0,0,0,0.5);
    margin-bottom: 1rem;
}

/* History log styling */
.history-container {
    max-height: 180px;
    overflow-y: auto;
    background-color: #090d16;
    border-radius: 8px;
    padding: 1rem;
    border: 1px solid #1e293b;
}

.history-item {
    font-family: monospace;
    font-size: 0.9rem;
    padding: 0.3rem 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.03);
    display: flex;
    justify-content: space-between;
}

.history-time {
    color: #64748b;
}

.history-sign {
    color: #38bdf8;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ----------------- Initialize Session States -----------------
if "accumulated_text" not in st.session_state:
    st.session_state.accumulated_text = []
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []
if "speak_trigger" not in st.session_state:
    st.session_state.speak_trigger = ""
if "speak_text" not in st.session_state:
    st.session_state.speak_text = ""
if "last_seen_words" not in st.session_state:
    st.session_state.last_seen_words = []

# Persistent local camera tracking states to prevent re-run race conditions
if "local_consecutive_frames" not in st.session_state:
    st.session_state.local_consecutive_frames = 0
if "local_last_predicted_sign" not in st.session_state:
    st.session_state.local_last_predicted_sign = None
if "local_last_added_sign" not in st.session_state:
    st.session_state.local_last_added_sign = None
if "local_no_hand_frames" not in st.session_state:
    st.session_state.local_no_hand_frames = 0

# ----------------- Browser Text-to-Speech JS Component -----------------
def text_to_speech(text, trigger_id):
    if not text:
        return
    js_code = f"""
    <script>
    (function() {{
        const text = {repr(text)};
        const trigger = {repr(trigger_id)};
        const uniqueKey = 'hastai_tts_trigger';
        
        if (window[uniqueKey] !== trigger) {{
            window[uniqueKey] = trigger;
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
                const utterance = new SpeechSynthesisUtterance(text);
                utterance.rate = 1.0;
                window.speechSynthesis.speak(utterance);
                console.log("TTS speaking: " + text);
            }} else {{
                console.error("Speech Synthesis not supported.");
            }}
        }}
    }})();
    </script>
    """
    components.html(js_code, height=0, width=0)

# Speech synthesis trigger (MUST run at the top before any blocking camera loops)
if st.session_state.speak_trigger:
    text_to_speech(st.session_state.speak_text, st.session_state.speak_trigger)

# ----------------- Resource Loaders -----------------
@st.cache_resource
def get_detector():
    # Force reload cache to apply MediaPipe solutions import fix
    return HandDetector(max_num_hands=1, min_detection_confidence=0.7)

@st.cache_resource
def get_model():
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        return load_hastai_model(MODEL_PATH)
    except Exception:
        return None

detector = get_detector()
model = get_model()

# ----------------- Hand Landmark Visualizer for Demo Mode -----------------
def plot_hand_landmarks(landmarks):
    pts = np.array(landmarks).reshape(21, 3)
    x = pts[:, 0]
    y = -pts[:, 1] # Invert Y for correct hand orientation in graph
    
    fig = go.Figure()
    
    # Hand skeletal connection pairs
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),      # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),      # Index
        (5, 9), (9, 10), (10, 11), (11, 12),  # Middle
        (9, 13), (13, 14), (14, 15), (15, 16),# Ring
        (13, 17), (0, 17), (17, 18), (18, 19), (19, 20) # Pinky
    ]
    
    # Draw connections
    for conn in connections:
        fig.add_trace(go.Scatter(
            x=[x[conn[0]], x[conn[1]]],
            y=[y[conn[0]], y[conn[1]]],
            mode='lines',
            line=dict(color='#6366f1', width=3),
            showlegend=False,
            hoverinfo='none'
        ))
        
    # Draw landmarks/joints
    fig.add_trace(go.Scatter(
        x=x,
        y=y,
        mode='markers',
        marker=dict(
            color='#06b6d4', 
            size=10,
            line=dict(color='#ffffff', width=1)
        ),
        showlegend=False,
        hoverinfo='none'
    ))
    
    fig.update_layout(
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.5, 0.5]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.1, 1.1]),
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor='rgba(15, 23, 42, 0.4)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=380,
        dragmode=False
    )
    return fig

# ----------------- WebRTC Processor class -----------------
class SignLanguageProcessor(VideoProcessorBase):
    def __init__(self, model, detector):
        self.model = model
        self.detector = detector
        self.predicted_sign = "None"
        self.confidence = 0.0
        self.consecutive_frames = 0
        self.last_predicted_sign = None
        self.last_added_sign = None
        self.no_hand_frames = 0
        self.accumulated_words = []
        self.raw_history = []

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        
        landmarks, img = self.detector.detect_hand(img)
        
        if landmarks:
            self.no_hand_frames = 0
            features = self.detector.extract_landmarks(landmarks)
            
            if self.model:
                try:
                    sign, conf = predict_sign(self.model, features, CLASSES)
                    self.predicted_sign = sign
                    self.confidence = conf
                    
                    # Log raw history
                    t_str = time.strftime("%H:%M:%S")
                    self.raw_history.append({"time": t_str, "sign": sign})
                    if len(self.raw_history) > 100:
                        self.raw_history.pop(0)
                    
                    # Enhanced Sentence Builder Logic
                    if sign == self.last_predicted_sign:
                        self.consecutive_frames += 1
                    else:
                        self.consecutive_frames = 1
                        self.last_predicted_sign = sign
                        
                    # Requirement: confidence > 85% and stable for at least 10 frames
                    if self.consecutive_frames >= 10 and conf > 0.85:
                        if sign != self.last_added_sign:
                            self.accumulated_words.append(sign)
                            self.last_added_sign = sign
                            self.consecutive_frames = 0
                except Exception:
                    self.predicted_sign = "Error"
                    self.confidence = 0.0
        else:
            self.no_hand_frames += 1
            # Cooldown: reset last accepted word if hand is gone for 10 frames
            if self.no_hand_frames >= 10:
                self.last_added_sign = None
            self.predicted_sign = "None"
            self.confidence = 0.0
            self.consecutive_frames = 0
            
        return av.VideoFrame.from_ndarray(img, format="bgr24")

# ----------------- Page Layout -----------------
st.markdown("<div class='page-title'>🎥 Live Gesture Translation</div>", unsafe_allow_html=True)

# Sidebar settings
with st.sidebar:
    st.markdown("### ⚙️ Camera Settings")
    mode = st.selectbox(
        "Select Camera Input:",
        ["Cloud Mode (Browser WebRTC)", "Local Mode (Direct OpenCV)", "Demo Mode (Mock Landmarks)", "Disabled"],
        index=0
    )
    
    st.markdown("### 🔊 Text to Speech Options")
    auto_speak = st.checkbox("Auto Speak (Speak when signs add)", value=False)
    
    st.markdown("---")
    st.markdown("### 💡 Interactive Tips")
    st.markdown(
        "- Hold a sign for **10 frames** to write it.\n"
        "- Drop your hand away to write the **same** word twice.\n"
        "- In **Demo Mode**, select a gesture sign and click **Add to Sentence**."
    )

col_left, col_right = st.columns([3, 2])

# Initialize status flags
cam_status = "Disabled"
model_status = "Loaded Successfully" if model else "Missing model/hastAI_model.h5"

# Telemetry initial parameters
current_sign = "None"
current_conf = 0.0
confirmed_frames = 0

with col_left:
    st.markdown("### Camera Feed")
    
    # ----------------- CLOUD MODE (WEBRTC) -----------------
    if mode == "Cloud Mode (Browser WebRTC)":
        cam_status = "Active (WebRTC)"
        if not model:
            st.error("No trained model found! Please run train_model.py to compile your classifier first.")
            
        ctx = webrtc_streamer(
            key="hastai-webrtc-v2",
            video_processor_factory=lambda: SignLanguageProcessor(model, detector),
            rtc_configuration=RTCConfiguration(
                {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
            ),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True
        )
        
    # ----------------- LOCAL MODE (OPENCV) -----------------
    elif mode == "Local Mode (Direct OpenCV)":
        cam_status = "Active (OpenCV Local)"
        if not model:
            st.error("No trained model found! Please run train_model.py to compile your classifier first.")
            
        run_local = st.checkbox("Toggle Camera Feed", value=False)
        frame_placeholder = st.empty()
        
    # ----------------- DEMO MODE (MOCK) -----------------
    elif mode == "Demo Mode (Mock Landmarks)":
        cam_status = "Active (Demo Mode)"
        st.info("Demonstrating without a camera. Select a sign gesture to classify below:")
        demo_sign = st.selectbox("Simulate Gesture Sign:", CLASSES)
        
        # Load mock landmarks
        mock_features = get_mock_landmarks(demo_sign)
        
        # Visualize Plotly hand skeleton
        fig = plot_hand_landmarks(mock_features)
        st.plotly_chart(fig, use_container_width=True)
        
        # Predict on mock landmarks
        if model:
            try:
                pred_class, pred_conf = predict_sign(model, mock_features, CLASSES)
                current_sign = pred_class
                current_conf = min(0.99, max(0.80, pred_conf + np.random.uniform(-0.01, 0.01)))
                confirmed_frames = 10
                
                # Interactive Manual Add Button (Prevents auto-adding loops)
                if st.button("➕ Add Gesture to Sentence", key="add_demo_gesture", use_container_width=True):
                    st.session_state.accumulated_text.append(current_sign)
                    
                    # Log in history
                    t_str = time.strftime("%H:%M:%S")
                    st.session_state.prediction_history.insert(0, {"Time": t_str, "Sign": current_sign, "Status": "Accepted"})
                    st.session_state.prediction_history = st.session_state.prediction_history[:50]
                    
                    if auto_speak:
                        st.session_state.speak_text = current_sign
                        st.session_state.speak_trigger = str(time.time())
                        
                    st.toast(f"Added {current_sign}!")
                    st.rerun()
            except Exception:
                current_sign = "Error"
                current_conf = 0.0
        else:
            current_sign = "Model Missing"
            current_conf = 0.0
            
    else:
        st.warning("Camera is paused. Select an input option from the sidebar settings.")

# Render predictions panel
with col_right:
    st.markdown("### Telemetry Dashboard")
    
    # Analytics layout containers
    sign_large_box = st.empty()
    conf_large_box = st.empty()
    analytics_grid_box = st.empty()
    sentence_box = st.empty()
    history_box = st.empty()
    
    # ----------------- Control Buttons Row -----------------
    col_speak, col_clear, col_dl = st.columns(3)
    
    with col_speak:
        if st.button("🔊 Speak Sentence", use_container_width=True):
            full_sentence = " ".join(st.session_state.accumulated_text)
            if full_sentence:
                st.session_state.speak_text = full_sentence
                st.session_state.speak_trigger = str(time.time())
                st.rerun()
            else:
                st.warning("Sentence is empty.")
                
    with col_clear:
        if st.button("🧹 Clear Text", use_container_width=True):
            st.session_state.accumulated_text = []
            st.session_state.local_last_added_sign = None # Reset so user can sign same word right after
            if mode == "Cloud Mode (Browser WebRTC)" and ctx.video_processor:
                ctx.video_processor.accumulated_words = []
            st.success("Cleared sentence!")
            st.rerun()
            
    with col_dl:
        full_text = " ".join(st.session_state.accumulated_text)
        st.download_button(
            label="💾 Export TXT",
            data=full_text,
            file_name="hastAI_transcript.txt",
            mime="text/plain",
            use_container_width=True
        )

# Helper function to update right-hand analytics UI
def draw_right_panel(sign, conf, frames, cam, model_st, history_data, sentence_data):
    # Determine confidence indicator color
    bar_color = "#10b981" if conf > 0.85 else ("#f59e0b" if conf > 0.50 else "#ef4444")
    conf_pct = int(conf * 100)
    
    sign_large_box.markdown(f"""
    <div class="card">
        <h3>Current Sign</h3>
        <div class="sign-text-large">{sign}</div>
    </div>
    """, unsafe_allow_html=True)
    
    conf_large_box.markdown(f"""
    <div class="card">
        <h3>Confidence</h3>
        <div class="conf-text-large">{conf_pct}%</div>
        <div style="background-color: #374151; border-radius: 9999px; height: 10px; width: 100%; overflow: hidden;">
            <div style="background-color: {bar_color}; width: {conf_pct}%; height: 100%;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    last_accepted_word = sentence_data[-1] if sentence_data else "None"
    
    analytics_grid_box.markdown(f"""
    <div class="card">
        <h3>Prediction Analytics</h3>
        <div class="metric-grid">
            <div class="metric-card">
                <div style="font-size: 0.8rem; color: #94a3b8;">Frames Confirmed</div>
                <div class="metric-val">{frames}</div>
            </div>
            <div class="metric-card">
                <div style="font-size: 0.8rem; color: #94a3b8;">Camera Status</div>
                <div class="metric-val" style="color: #10b981;">{cam}</div>
            </div>
            <div class="metric-card">
                <div style="font-size: 0.8rem; color: #94a3b8;">Model Status</div>
                <div class="metric-val" style="font-size: 1rem; color: #f59e0b;">{model_st}</div>
            </div>
            <div class="metric-card">
                <div style="font-size: 0.8rem; color: #94a3b8;">Last Accepted Word</div>
                <div class="metric-val" style="color: #e2e8f0;">{last_accepted_word}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    sentence_str = " ".join(sentence_data)
    sentence_box.markdown(f"""
    <div class="card">
        <h3>Accumulated Sentence</h3>
        <div class="sentence-text">{"..." if not sentence_str else sentence_str}</div>
    </div>
    """, unsafe_allow_html=True)
    
    # History list rendering
    history_html = "<div class='card'><h3>Prediction History (Latest 50)</h3><div class='history-container'>"
    if not history_data:
        history_html += "<div style='color: #64748b; text-align: center; padding-top: 2rem;'>No predictions logged yet.</div>"
    else:
        for item in history_data:
            history_html += f"""
            <div class="history-item">
                <span class="history-time">[{item['Time']}]</span>
                <span class="history-sign">{item['Sign']}</span>
                <span style="color: #10b981; font-size: 0.8rem;">{item['Status']}</span>
            </div>
            """
    history_html += "</div></div>"
    history_box.markdown(history_html, unsafe_allow_html=True)

# ----------------- Executing Live Loops -----------------
if mode == "Cloud Mode (Browser WebRTC)":
    draw_right_panel(current_sign, current_conf, confirmed_frames, cam_status, model_status, st.session_state.prediction_history, st.session_state.accumulated_text)
    
    while ctx.state.playing:
        if ctx.video_processor:
            sign = getattr(ctx.video_processor, "predicted_sign", "None")
            conf = getattr(ctx.video_processor, "confidence", 0.0)
            frames = getattr(ctx.video_processor, "consecutive_frames", 0)
            words = getattr(ctx.video_processor, "accumulated_words", [])
            
            # Check for new words
            if len(words) > len(st.session_state.last_seen_words):
                st.session_state.last_seen_words = words[:]
                st.session_state.accumulated_text = words[:]
                
                # Append to history
                new_word = words[-1]
                t_str = time.strftime("%H:%M:%S")
                st.session_state.prediction_history.insert(0, {"Time": t_str, "Sign": new_word, "Status": "Accepted"})
                st.session_state.prediction_history = st.session_state.prediction_history[:50]
                
                # Trigger speech
                if auto_speak:
                    st.session_state.speak_text = new_word
                    st.session_state.speak_trigger = str(time.time())
            
            draw_right_panel(sign, conf, frames, cam_status, model_status, st.session_state.prediction_history, st.session_state.accumulated_text)
            
        time.sleep(0.1)
            
    if not ctx.state.playing:
        draw_right_panel(current_sign, current_conf, confirmed_frames, cam_status, model_status, st.session_state.prediction_history, st.session_state.accumulated_text)

elif mode == "Local Mode (Direct OpenCV)":
    draw_right_panel(current_sign, current_conf, confirmed_frames, cam_status, model_status, st.session_state.prediction_history, st.session_state.accumulated_text)
    
    if run_local:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Could not access local camera. Ensure webcam is plugged in and permissions granted.")
        else:
            while run_local:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                frame = cv2.flip(frame, 1)
                landmarks, frame = detector.detect_hand(frame)
                
                sign = "None"
                conf = 0.0
                
                if landmarks:
                    st.session_state.local_no_hand_frames = 0
                    features = detector.extract_landmarks(landmarks)
                    
                    if model:
                        try:
                            sign, conf = predict_sign(model, features, CLASSES)
                            
                            # Enhanced sentence builder
                            if sign == st.session_state.local_last_predicted_sign:
                                st.session_state.local_consecutive_frames += 1
                            else:
                                st.session_state.local_consecutive_frames = 1
                                st.session_state.local_last_predicted_sign = sign
                                
                            if st.session_state.local_consecutive_frames >= 10 and conf > 0.85:
                                if sign != st.session_state.local_last_added_sign:
                                    st.session_state.accumulated_text.append(sign)
                                    st.session_state.local_last_added_sign = sign
                                    st.session_state.local_consecutive_frames = 0
                                    
                                    # Add to prediction history
                                    t_str = time.strftime("%H:%M:%S")
                                    st.session_state.prediction_history.insert(0, {"Time": t_str, "Sign": sign, "Status": "Accepted"})
                                    st.session_state.prediction_history = st.session_state.prediction_history[:50]
                                    
                                    # Auto speak
                                    if auto_speak:
                                        st.session_state.speak_text = sign
                                        st.session_state.speak_trigger = str(time.time())
                        except Exception:
                            sign = "Error"
                            conf = 0.0
                else:
                    st.session_state.local_no_hand_frames += 1
                    if st.session_state.local_no_hand_frames >= 10:
                        st.session_state.local_last_added_sign = None
                    st.session_state.local_consecutive_frames = 0
                
                # Render video frame
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
                
                # Render analytics
                draw_right_panel(sign, conf, st.session_state.local_consecutive_frames, cam_status, model_status, st.session_state.prediction_history, st.session_state.accumulated_text)
                
                time.sleep(0.03)
                
            cap.release()

else:
    # Demo Mode or Disabled Mode updates
    draw_right_panel(current_sign, current_conf, confirmed_frames, cam_status, model_status, st.session_state.prediction_history, st.session_state.accumulated_text)
