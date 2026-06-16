import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.express as px

# Constants
CLASSES = ["Hello", "Yes", "No", "Thanks", "Help"]
DATASET_PATH = "data/dataset.csv"

# Page Configuration
st.set_page_config(
    page_title="hastAI - Dataset Manager",
    page_icon="🧹",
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
    padding: 1.25rem;
    text-align: center;
}

.stat-label {
    font-size: 0.85rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.stat-val {
    font-family: 'Outfit', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #38bdf8;
    margin-top: 0.4rem;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='page-title'>🧹 Gesture Dataset Manager</div>", unsafe_allow_html=True)

# ----------------- Check if dataset exists -----------------
has_dataset = os.path.exists(DATASET_PATH)

# Helper function to generate dummy dataset
def generate_sample_dataset():
    os.makedirs("data", exist_ok=True)
    samples = []
    # Create slightly imbalanced sample dataset for demonstration
    counts = {"Hello": 105, "Yes": 98, "No": 90, "Thanks": 100, "Help": 100}
    for label, num in counts.items():
        for _ in range(num):
            landmarks = np.random.uniform(-0.4, 0.4, 63).tolist()
            samples.append([label] + landmarks)
            
    header = ["label"]
    for i in range(21):
        header.extend([f"x_{i}", f"y_{i}", f"z_{i}"])
        
    df = pd.DataFrame(samples, columns=header)
    df.to_csv(DATASET_PATH, index=False)
    st.success(f"Generated sample dataset at: {DATASET_PATH}!")
    st.rerun()

if not has_dataset:
    st.warning("Dataset file (data/dataset.csv) was not found.")
    st.write(
        "To explore the dataset manager, you can click the button below to generate a synthetic "
        "imbalanced demonstration dataset representing typical hand landmarks."
    )
    if st.button("🚀 Generate Demo Dataset (493 samples)"):
        generate_sample_dataset()
    st.stop()

# ----------------- Load & Analyze Dataset -----------------
df = pd.read_csv(DATASET_PATH)

# Count distribution
counts = df["label"].value_counts().to_dict()
# Fill missing classes with 0
for cls in CLASSES:
    if cls not in counts:
        counts[cls] = 0

total_samples = len(df)
num_features = len(df.columns) - 1

# Imbalance Detection
min_cls = min(counts.values())
max_cls = max(counts.values())
imbalance_detected = False
if max_cls > 0:
    disparity = (max_cls - min_cls) / max_cls
    if disparity > 0.25:
        imbalance_detected = True

# ----------------- UI Dashboard Panel -----------------
col_metrics, col_chart = st.columns([1, 2])

with col_metrics:
    st.markdown("### Dataset Statistics")
    
    # Grid of stats
    st1, st2 = st.columns(2)
    with st1:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Total Samples</div>
            <div class="stat-val">{total_samples}</div>
        </div>
        """, unsafe_allow_html=True)
    with st2:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Features / Sample</div>
            <div class="stat-val">{num_features}</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Render imbalance alerts
    if total_samples == 0:
        st.error("⚠️ Dataset is completely empty. Please run collect_data.py to record gestures.")
    elif min_cls == 0:
        st.error("🚨 Missing classes! Some sign classes have 0 samples. Model training will fail.")
    elif imbalance_detected:
        st.warning(
            f"⚠️ Class imbalance detected (disparity {disparity * 100:.1f}%)! "
            f"Largest class ({max(counts, key=counts.get)}: {max_cls} samples) is much larger than "
            f"smallest class ({min(counts, key=counts.get)}: {min_cls} samples). "
            "Consider collecting more samples for smaller classes."
        )
    else:
        st.success("✅ Dataset is well balanced (disparity within safe 25% threshold). Ready for training.")

with col_chart:
    st.markdown("### Gesture Distribution")
    
    # Plotly Bar Chart of distribution
    fig_dist = px.bar(
        x=list(counts.keys()),
        y=list(counts.values()),
        labels={'x': 'Sign Class', 'y': 'Number of Samples'},
        color=list(counts.keys()),
        color_discrete_sequence=px.colors.qualitative.Plotly
    )
    fig_dist.update_layout(
        paper_bgcolor='rgba(30, 41, 59, 0.4)',
        plot_bgcolor='rgba(15, 23, 42, 0.4)',
        height=280,
        margin=dict(l=40, r=40, t=20, b=40),
        font=dict(color='#ffffff', family='Inter'),
        showlegend=False
    )
    st.plotly_chart(fig_dist, use_container_width=True)

st.markdown("---")

col_table, col_clean = st.columns([3, 2])

# ----------------- Preview Table -----------------
with col_table:
    st.markdown("### Dataset Preview (First 100 Rows)")
    st.dataframe(
        df.head(100),
        use_container_width=True,
        height=350
    )

# ----------------- Deletion / Pruning Controls -----------------
with col_clean:
    st.markdown("### Pruning & Data Cleaning")
    
    with st.form("cleaning_form"):
        st.write("Perform operations to clean or prune specific signs from the dataset CSV:")
        
        target_sign = st.selectbox("Select Sign to Prune:", CLASSES)
        action = st.radio(
            "Select Pruning Action:",
            ["Delete All samples", "Trim latest N samples", "Remove rows with Null values"]
        )
        trim_num = st.number_input("Number of samples to trim (if selected):", min_value=1, max_value=total_samples, value=10)
        
        submit_btn = st.form_submit_button("🧹 Execute Dataset Cleaning")
        
        if submit_btn:
            if action == "Delete All samples":
                new_df = df[df["label"] != target_sign]
                deleted = len(df) - len(new_df)
                new_df.to_csv(DATASET_PATH, index=False)
                st.success(f"Successfully deleted all {deleted} samples for sign '{target_sign}'.")
                st.rerun()
                
            elif action == "Trim latest N samples":
                # Filter for target sign
                sign_mask = df["label"] == target_sign
                sign_indices = df[sign_mask].index.tolist()
                
                # Check bounds
                to_delete = min(len(sign_indices), int(trim_num))
                if to_delete > 0:
                    # Get indices of latest added (bottom of list)
                    indices_to_drop = sign_indices[-to_delete:]
                    new_df = df.drop(indices_to_drop)
                    new_df.to_csv(DATASET_PATH, index=False)
                    st.success(f"Trimmed latest {to_delete} samples of '{target_sign}'.")
                    st.rerun()
                else:
                    st.warning(f"No samples of '{target_sign}' to delete.")
                    
            elif action == "Remove rows with Null values":
                new_df = df.dropna()
                deleted = len(df) - len(new_df)
                new_df.to_csv(DATASET_PATH, index=False)
                st.success(f"Successfully dropped {deleted} corrupted rows with NaNs.")
                st.rerun()

    # Reset Dataset option
    st.markdown("#### Dangerous Settings")
    if st.button("🗑️ Reset Dataset (Empty CSV)"):
        header = ["label"]
        for i in range(21):
            header.extend([f"x_{i}", f"y_{i}", f"z_{i}"])
        with open(DATASET_PATH, mode="w", newline="") as f:
            import csv
            writer = csv.writer(f)
            writer.writerow(header)
        st.success("Successfully reset dataset to empty template.")
        st.rerun()
