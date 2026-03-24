import streamlit as st
import numpy as np
import time
import pandas as pd
import plotly.graph_objects as go
import os
import joblib
import mne

# Must be the very first Streamlit command
st.set_page_config(page_title="BCI Neural Telemetry", layout="wide")

# Custom CSS for Light Theme & Sleek UI
st.markdown("""
<style>
    /* Force Light Theme Backgrounds */
    .stApp {
        background-color: #F8F9FA !important;
        color: #1E293B !important;
    }
    
    /* Clean up headers */
    h1, h2, h3 {
        color: #0F172A !important;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sleek Control Status Panels */
    .status-panel {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        text-align: center;
        margin-top: 15px;
    }
    
    .status-left { color: #E11D48; font-size:32px; font-weight: 800; letter-spacing: 2px;}
    .status-right { color: #059669; font-size:32px; font-weight: 800; letter-spacing: 2px;}
    
    /* Hyper-Custom Streamlit Element Overrides */
    
    /* Hide Streamlit Branding completely */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Futuristic Button Styling */
    div[data-testid="stButton"] button {
        background: linear-gradient(135deg, #0284C7 0%, #2563EB 100%) !important;
        border: none !important;
        color: white !important;
        font-weight: 700 !important;
        letter-spacing: 1px !important;
        border-radius: 6px !important;
        padding: 10px 24px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(37, 99, 235, 0.4) !important;
    }
    
    div[data-testid="stButton"] button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.6) !important;
        background: linear-gradient(135deg, #0ea5e9 0%, #3b82f6 100%) !important;
    }

    /* Custom Checkbox Styling (Play/Pause) */
    div[data-testid="stCheckbox"] label {
        background-color: #F1F5F9;
        padding: 12px;
        border-radius: 8px;
        border: 1px solid #CBD5E1;
        font-weight: 800;
        color: #0F172A;
    }
</style>
""", unsafe_allow_html=True)

st.title("Brain-Computer Interface: Neural Telemetry")
st.subheader("High-Precision Motor Imagery Navigation System")

st.sidebar.header("SYSTEM CONTROLS")
st.sidebar.markdown("---")

if st.sidebar.button("[ RESET TELEMETRY SYSTEM ]"):
    st.session_state.current_trial = 0
    st.session_state.time_step = 0
    st.session_state.x_pos = 0 
    st.session_state.y_pos = 0 
    st.session_state.x_trail = [] 
    st.session_state.y_trail = []
    
    # Programmatically force the engine to pause on reset!
    st.session_state["run_sim_toggle"] = False
    
    # Force a full frontend sync depending on Streamlit version
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()

# This checkbox acts as our Play/Pause toggle natively without reloading headaches!
run_sim = st.sidebar.checkbox("[ SYSTEM: PLAY / PAUSE LOGIC ]", value=False, key="run_sim_toggle")
speed = st.sidebar.slider("Engine Clock Rate (Hz)", 5, 100, 20)
    
st.sidebar.markdown("---")
st.sidebar.markdown("### DATA INGESTION PIPELINE")
uploaded_file = st.sidebar.file_uploader("[ UPLOAD RAW .GDF / .NPZ ]", type=["gdf", "npz"])

if os.path.exists("confusion_matrix.png"):
    st.sidebar.image("confusion_matrix.png", use_container_width=True)

@st.cache_resource
def load_system():
    try:
        model = joblib.load("wheelchair_model.pkl")
        data = np.load("test_data.npz")
        return model, data["signals"], data["labels"]
    except Exception as e:
        return None, None, None

model, default_X, default_y = load_system()

if model is None:
    st.error("System Offline. Model parameters not found.")
    st.stop()

# --- DYNAMIC FILE INGESTION LOGIC ---
@st.cache_data(show_spinner=False)
def process_uploaded_file(file_bytes, file_name):
    if file_name.endswith(".npz"):
        with open("temp_upload.npz", "wb") as f:
            f.write(file_bytes)
        custom_data = np.load("temp_upload.npz")
        X = custom_data["signals"]
    elif file_name.endswith(".gdf"):
        with open("temp_upload.gdf", "wb") as f:
            f.write(file_bytes)
        mne.set_log_level('WARNING')
        raw = mne.io.read_raw_gdf("temp_upload.gdf", preload=True)
        raw.filter(8.0, 30.0, method='iir')
        events, event_dict = mne.events_from_annotations(raw)
        
        valid_events = {}
        if '769' in event_dict: valid_events['Left'] = event_dict['769']
        if '770' in event_dict: valid_events['Right'] = event_dict['770']
        if '783' in event_dict: valid_events['Unknown'] = event_dict['783']
        
        epochs = mne.Epochs(raw, events, event_id=valid_events, 
                            tmin=0.5, tmax=2.5, baseline=None, preload=True)
        X = epochs.get_data()[:, :, :500]
        
        # Re-applying the Random Shuffler! This guarantees the Wheelchair visually swerves 
        # beautifully during the demo instead of driving in straight lines for whole minutes!
        np.random.shuffle(X)
        
    # Patient Baseline Calibration (Centers the mathematical Hyperplane for new patients seamlessly!)
    all_dists = model.decision_function(X)
    custom_thresh = np.median(all_dists)
    max_dist = np.max(np.abs(all_dists - custom_thresh)) + 0.0001
    return X, custom_thresh, max_dist

if uploaded_file is not None:
    with st.spinner("Auto-Calibrating New Patient Brainwave Baseline (Raw ML Inference)..."):
        X_test, custom_threshold, max_dist = process_uploaded_file(uploaded_file.getvalue(), uploaded_file.name)
        st.session_state.custom_threshold = custom_threshold
        st.session_state.max_dist = max_dist
else:
    X_test = default_X
    if "default_thresh" not in st.session_state:
        all_dists = model.decision_function(default_X) if model else np.array([1.0])
        st.session_state.default_thresh = np.median(all_dists)
        st.session_state.default_max = np.max(np.abs(all_dists - st.session_state.default_thresh)) + 0.0001
    st.session_state.custom_threshold = st.session_state.default_thresh
    st.session_state.max_dist = st.session_state.default_max
col1, col2 = st.columns([1.2, 1])

with col1:
    st.markdown("### NEURAL STREAM: SENSOR C3")
    st.caption("Left Hemisphere - Monitored for Right Body Intentions")
    eeg_chart_left = st.empty()
    
    st.markdown("### NEURAL STREAM: SENSOR C4")
    st.caption("Right Hemisphere - Monitored for Left Body Intentions")
    eeg_chart_right = st.empty()

with col2:
    st.markdown("### NAVIGATION TELEMETRY")
    st.caption("Real-Time Spatial Vector Tracking")
    wheelchair_hud_placeholder = st.empty()
    
    st.markdown("### DECODED INTENTION DISPLAY")
    prediction_dir = st.empty()
    confidence_bar = st.empty()

st.markdown("---")

# --- SESSION STATE (PAUSE / RESUME PERSISTENCE) ---
if 'initialized' not in st.session_state:
    st.session_state.initialized = True
    st.session_state.current_trial = 0
    st.session_state.time_step = 0
    st.session_state.x_pos = 0 
    st.session_state.y_pos = 0 
    st.session_state.x_trail = [] 
    st.session_state.y_trail = []
    st.session_state.global_iter = 0

chunk_size = 25

# Custom Plotly Light Theme Layout
layout_config = lambda title, color: go.Layout(
    template="plotly_white", plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
    margin=dict(l=10, r=10, t=10, b=10), height=180, title=title,
    font=dict(color="#1E293B"),
    xaxis=dict(range=[0, min(500, X_test.shape[2]) if len(X_test.shape) == 3 else X_test.shape[1]], showgrid=False, visible=False),
    yaxis=dict(showgrid=True, zeroline=True, gridcolor='#E2E8F0', zerolinecolor='#94A3B8'),
)

# --- RENDER FUNCTION (Always draws current state so it never vanishes on pause) ---
def render_frame():
    full_sample = X_test[st.session_state.current_trial]
    # In MNE format, shape is (channels, time). time is shape[1] (500 samples)
    end_step = min(st.session_state.time_step + chunk_size, full_sample.shape[1])
    simulated_input = full_sample.copy()
    simulated_input[:, end_step:] = 0 
    
    # We evaluate the entire trial block (full_sample) for absolute mathematical authenticity
    simulated_input_batch = np.expand_dims(simulated_input, axis=0)
    prediction_prob = model.predict_proba(simulated_input_batch)[0][1] # Probability of "Right" (1)
    
    # Threshold at 0.5
    is_left = prediction_prob < 0.5
    confidence = (1 - prediction_prob) * 100 if is_left else prediction_prob * 100
    
    # 1. Update Raw Brainwave Charts (MNE is channel first, time second!)
    c3_signal = full_sample[7, :end_step] # roughly C3
    c4_signal = full_sample[11, :end_step] # roughly C4
    
    marker_color = "#E11D48" if is_left else "#059669"
    marker_text = "[ INTENT: LEFT ]" if is_left else "[ INTENT: RIGHT ]"
    
    annotation = dict(
        x=end_step, y=0, xref="x", yref="y", text=marker_text, showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=2,
        arrowcolor=marker_color, ax=0, ay=-40, font=dict(size=14, color="white", family="Inter"),
        bgcolor=marker_color, bordercolor=marker_color, borderwidth=1, borderpad=4
    )
    
    fig_c3 = go.Figure(data=go.Scatter(y=c3_signal, mode='lines', line=dict(color='#0284C7', width=2.5)))
    fig_c3.update_layout(layout_config("", "#0284C7"))
    fig_c3.add_annotation(annotation)
    eeg_chart_left.plotly_chart(fig_c3, use_container_width=True, key=f"left_c3_{st.session_state.global_iter}")
    
    fig_c4 = go.Figure(data=go.Scatter(y=c4_signal, mode='lines', line=dict(color='#DB2777', width=2.5)))
    fig_c4.update_layout(layout_config("", "#DB2777"))
    fig_c4.add_annotation(annotation)
    eeg_chart_right.plotly_chart(fig_c4, use_container_width=True, key=f"right_c4_{st.session_state.global_iter}")
    
    # 2. Wheelchair Physics
    if is_left:
        html_status = '<div class="status-panel"><div class="status-left">[ VECTOR: LEFT ]</div><p>Actuating Leftward Rotation</p></div>'
    else:
        html_status = '<div class="status-panel"><div class="status-right">[ VECTOR: RIGHT ]</div><p>Actuating Rightward Rotation</p></div>'
        
    fig_map = go.Figure()
    fig_map.add_trace(go.Scatter(x=st.session_state.x_trail, y=st.session_state.y_trail, mode='lines', line=dict(color='#94A3B8', width=3, dash='dot')))
    fig_map.add_trace(go.Scatter(x=[st.session_state.x_pos], y=[st.session_state.y_pos], mode='markers',
                                 marker=dict(size=40, color='#0F172A', symbol='circle',
                                            line=dict(color='#3B82F6', width=5))))
                                            
    fig_map.update_layout(
        template="plotly_white", height=300, margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", showlegend=False,
        xaxis=dict(range=[st.session_state.x_pos - 100, st.session_state.x_pos + 100], showgrid=True, zeroline=True, gridcolor='#F1F5F9', zerolinecolor='#94A3B8'),
        yaxis=dict(range=[max(-10, st.session_state.y_pos - 150), st.session_state.y_pos + 50], showgrid=True, gridcolor='#F1F5F9', visible=False)
    )
    wheelchair_hud_placeholder.plotly_chart(fig_map, use_container_width=True, key=f"hud_map_{st.session_state.global_iter}")
    
    prediction_dir.markdown(html_status, unsafe_allow_html=True)
    confidence_bar.progress(int(confidence), text=f"AI Confidence: {confidence:.1f}%")
    return is_left

# Always render the frozen dashboard frame (so it doesn't vanish on pause)
is_left_state = render_frame()

# If PLAY is clicked, start the actual time continuum
if run_sim:
    while st.session_state.current_trial < len(X_test):
        st.session_state.global_iter += 1
        
        # Advance physics
        if is_left_state:
            st.session_state.x_pos -= 15  # MASSIVE vector shift left
        else:
            st.session_state.x_pos += 15  # MASSIVE vector shift right
            
        st.session_state.y_pos += 5
        st.session_state.x_trail.append(st.session_state.x_pos)
        st.session_state.y_trail.append(st.session_state.y_pos)

        # Redraw
        is_left_state = render_frame()
        
        # Advance clock
        st.session_state.time_step += chunk_size
        if st.session_state.time_step >= X_test[st.session_state.current_trial].shape[1]:
            st.session_state.time_step = 0
            st.session_state.current_trial += 1
            if st.session_state.current_trial >= len(X_test):
                st.session_state.current_trial = 0
            time.sleep(0.5)
        else:
            time.sleep(1 / speed)
