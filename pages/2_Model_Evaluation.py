import streamlit as st
import numpy as np
import pandas as pd
import os
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score

from utils.model_utils import load_hastai_model

# Constants
CLASSES = ["Hello", "Yes", "No", "Thanks", "Help"]
DATASET_PATH = "data/dataset.csv"
MODEL_PATH = "model/hastAI_model.h5"

# Page Configuration
st.set_page_config(
    page_title="hastAI - Model Evaluation",
    page_icon="📊",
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
    font-size: 1.1rem;
    font-weight: 600;
    color: #94a3b8;
    margin-top: 0;
    margin-bottom: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.075em;
}

.stat-box {
    background: rgba(15, 23, 42, 0.4);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 12px;
    padding: 1.5rem;
    text-align: center;
}

.stat-label {
    font-size: 0.9rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.stat-val {
    font-family: 'Outfit', sans-serif;
    font-size: 2.5rem;
    font-weight: 800;
    color: #38bdf8;
    margin-top: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='page-title'>📊 Model Accuracy & Evaluation</div>", unsafe_allow_html=True)

# ----------------- Check dependencies -----------------
has_dataset = os.path.exists(DATASET_PATH)
has_model = os.path.exists(MODEL_PATH)

# Initialize variables
eval_mode = "Real"
accuracy = 0.0
cm = None
precision = []
recall = []
f1 = []

if not has_dataset or not has_model:
    st.markdown("""
    > [!WARNING]
    > **Model or Dataset files are missing!** We are running this page in **Simulator Demonstration Mode** using typical model results. 
    > To calculate real metrics, please run **collect_data.py** and train the model using **train_model.py** locally first.
    """)
    eval_mode = "Simulator"
    
# ----------------- Compute Metrics -----------------
if eval_mode == "Real":
    try:
        # Load dataset
        df = pd.read_csv(DATASET_PATH)
        X = df.drop(columns=["label"]).values
        y_raw = df["label"].values
        
        # Encode label strings to integer classes
        class_map = {name: idx for idx, name in enumerate(CLASSES)}
        y = np.array([class_map[lbl] for lbl in y_raw])
        
        # Test split (re-creates training split)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Load model
        model = load_hastai_model(MODEL_PATH)
        
        # Run predictions on test set
        y_pred_probs = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)
        
        # Calculate statistics
        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred, labels=range(len(CLASSES)))
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, labels=range(len(CLASSES)), zero_division=0
        )
        
    except Exception as e:
        st.error(f"Error evaluating model: {e}. Falling back to simulation.")
        eval_mode = "Simulator"

# Hardcoded simulation fallback metrics
if eval_mode == "Simulator":
    accuracy = 0.944
    # Representative confusion matrix
    cm = np.array([
        [18, 1, 0, 1, 0],  # Hello
        [0, 19, 1, 0, 0],  # Yes
        [0, 2, 17, 1, 0],  # No
        [1, 0, 0, 19, 0],  # Thanks
        [0, 0, 0, 1, 19]   # Help
    ])
    precision = [0.947, 0.864, 0.944, 0.864, 1.000]
    recall = [0.900, 0.950, 0.850, 0.950, 0.950]
    f1 = [0.923, 0.905, 0.895, 0.905, 0.974]

# ----------------- Visual Layout -----------------
col_g, col_s = st.columns([1, 2])

with col_g:
    st.markdown("### Accuracy Gauge")
    
    # Plotly Gauge Chart for Accuracy
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=accuracy * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        number={'suffix': "%", 'font': {'size': 40, 'family': 'Outfit'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#ffffff"},
            'bar': {'color': "#6366f1"},
            'bgcolor': "rgba(0,0,0,0)",
            'borderwidth': 2,
            'bordercolor': "#334155",
            'steps': [
                {'range': [0, 60], 'color': "rgba(239, 68, 68, 0.15)"},
                {'range': [60, 85], 'color': "rgba(245, 158, 11, 0.15)"},
                {'range': [85, 100], 'color': "rgba(16, 185, 129, 0.15)"}
            ]
        }
    ))
    
    fig_gauge.update_layout(
        paper_bgcolor='rgba(30, 41, 59, 0.4)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=320,
        margin=dict(l=30, r=30, t=50, b=30),
        font=dict(color='#ffffff', family='Inter')
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

with col_s:
    st.markdown("### Quick Statistics Summary")
    
    # Simple Metrics Box Grid
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Precision (Avg)</div>
            <div class="stat-val" style="color: #38bdf8;">{np.mean(precision)*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with sc2:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Recall (Avg)</div>
            <div class="stat-val" style="color: #10b981;">{np.mean(recall)*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with sc3:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">F1-Score (Avg)</div>
            <div class="stat-val" style="color: #6366f1;">{np.mean(f1)*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        f"**Evaluation Mode**: `{eval_mode} Mode` | **Test Dataset Size**: `{np.sum(cm)} samples`"
    )
    st.write(
        "Precision represents how many predicted items were actually correct. Recall measures the model's ability "
        "to find all correct gestures. The F1-Score represents the harmonic mean, balancing both metrics."
    )

st.markdown("---")

col_left, col_right = st.columns([1, 1])

# ----------------- Confusion Matrix -----------------
with col_left:
    st.markdown("### Confusion Matrix")
    
    fig_cm = px.imshow(
        cm,
        labels=dict(x="Predicted Sign", y="True Sign", color="Sample Count"),
        x=CLASSES,
        y=CLASSES,
        color_continuous_scale="Purples",
        text_auto=True
    )
    
    fig_cm.update_layout(
        paper_bgcolor='rgba(30, 41, 59, 0.4)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=400,
        margin=dict(l=40, r=40, t=20, b=40),
        font=dict(color='#ffffff', family='Inter'),
        coloraxis_showscale=False
    )
    st.plotly_chart(fig_cm, use_container_width=True)

# ----------------- Classification metrics chart -----------------
with col_right:
    st.markdown("### Performance Metrics Per Sign")
    
    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(x=CLASSES, y=precision, name='Precision', marker_color='#38bdf8'))
    fig_bar.add_trace(go.Bar(x=CLASSES, y=recall, name='Recall', marker_color='#10b981'))
    fig_bar.add_trace(go.Bar(x=CLASSES, y=f1, name='F1-Score', marker_color='#6366f1'))
    
    fig_bar.update_layout(
        paper_bgcolor='rgba(30, 41, 59, 0.4)',
        plot_bgcolor='rgba(15, 23, 42, 0.4)',
        height=400,
        margin=dict(l=40, r=40, t=30, b=40),
        font=dict(color='#ffffff', family='Inter'),
        barmode='group',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        yaxis=dict(range=[0, 1.1], tickformat=".0%")
    )
    st.plotly_chart(fig_bar, use_container_width=True)
