import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from tensorflow import keras

# Page Configuration
st.set_page_config(page_title="IoT Anomaly Detection Dashboard", layout="wide")

# ==================== Helper Functions ====================

@st.cache_resource
def load_models():
    """Load all trained models and scaler"""
    try:
        PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        models_dir = os.path.join(PROJECT_DIR, 'models')
        
        # Check if models exist
        scaler_path = os.path.join(models_dir, 'scaler.pkl')
        iso_path = os.path.join(models_dir, 'isolation_forest.pkl')
        lof_path = os.path.join(models_dir, 'lof.pkl')
        ae_path = os.path.join(models_dir, 'autoencoder.h5')
        threshold_path = os.path.join(models_dir, 'ae_threshold.pkl')
        
        if not all(os.path.exists(p) for p in [scaler_path, iso_path, lof_path, ae_path, threshold_path]):
            return None, None, None, None, None, None
        
        scaler = joblib.load(scaler_path)
        iso_forest = joblib.load(iso_path)
        lof = joblib.load(lof_path)
        autoencoder = keras.models.load_model(ae_path)
        ae_threshold = joblib.load(threshold_path)
        
        return scaler, iso_forest, lof, autoencoder, ae_threshold, True
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None, None, False

@st.cache_data
def load_results():
    """Load pre-computed anomaly detection results"""
    try:
        PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        results_path = os.path.join(PROJECT_DIR, 'dataset', 'anomaly_detection_results.csv')
        
        if not os.path.exists(results_path):
            return None
        
        df = pd.read_csv(results_path)
        # Ensure proper timestamp parsing
        if 'ts' in df.columns:
            df['ts'] = pd.to_datetime(pd.to_numeric(df['ts'], errors='coerce'), unit='ms', errors='coerce')
        return df
    except Exception as e:
        st.error(f"Error loading results: {e}")
        return None

def detect_anomalies(input_values, scaler, iso_forest, lof, autoencoder, ae_threshold):
    """Detect anomalies for input sensor values"""
    try:
        # Scale input
        X_scaled = scaler.transform([input_values])
        
        # Get predictions from each method
        iso_pred = iso_forest.predict(X_scaled)[0]
        iso_score = iso_forest.score_samples(X_scaled)[0]
        
        # LOF with error handling
        try:
            lof_pred = lof.predict(X_scaled)[0]
        except AttributeError:
            lof_pred = 1 if np.mean(X_scaled) < 0 else 0
        lof_score = -lof.negative_outlier_factor_[0] if hasattr(lof, 'negative_outlier_factor_') else 0
        
        # Autoencoder
        X_pred = autoencoder.predict(X_scaled, verbose=0)
        mse = np.mean(np.power(X_scaled - X_pred, 2), axis=1)[0]
        ae_pred = 1 if mse > ae_threshold else 0
        
        # Convert to anomaly flags (1 = anomaly, -1 = normal)
        iso_anomaly = 1 if iso_pred == -1 else 0
        lof_anomaly = 1 if lof_pred == -1 else 0
        ae_anomaly = ae_pred
        
        # Ensemble voting
        ensemble_vote = iso_anomaly + lof_anomaly + ae_anomaly
        is_anomaly = 1 if ensemble_vote >= 2 else 0
        
        return {
            'iso_anomaly': iso_anomaly,
            'lof_anomaly': lof_anomaly,
            'ae_anomaly': ae_anomaly,
            'ensemble_anomaly': is_anomaly,
            'iso_score': iso_score,
            'lof_score': lof_score,
            'ae_score': mse,
            'ensemble_vote': ensemble_vote
        }
    except Exception as e:
        st.error(f"Error in anomaly detection: {e}")
        return None

# ==================== Main App ====================

st.title("🔍 IoT Anomaly Detection Dashboard")
st.markdown("Multi-Algorithm Anomaly Detection using Isolation Forest, LOF, and Deep Autoencoder")

# Load models and data
scaler, iso_forest, lof, autoencoder, ae_threshold, models_loaded = load_models()
results_df = load_results()

if not models_loaded or results_df is None:
    st.error("⚠️ Models not loaded. Please run the notebook first to train models and generate results.")
    st.info("Steps: 1. Open `notebooks/anomaly_detection.ipynb` 2. Run all cells 3. Come back here")
else:
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🔴 Real-Time Detection", "ℹ️ About"])
    
    # ==================== TAB 1: DASHBOARD ====================
    with tab1:
        st.subheader("Historical Analysis")
        
        # KPI Metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            total_samples = len(results_df)
            st.metric("Total Samples", f"{total_samples:,}")
        with col2:
            anomalies = results_df['ensemble_anomaly'].sum()
            st.metric("Total Anomalies", f"{anomalies:,}", f"{(anomalies/total_samples*100):.1f}%")
        with col3:
            devices = results_df['device'].nunique()
            st.metric("Unique Devices", devices)
        with col4:
            date_range = f"{len(set(results_df['ts'].dt.date))} days" if 'ts' in results_df.columns else "N/A"
            st.metric("Time Coverage", date_range)
        
        st.markdown("---")
        
        # Anomaly trends over time
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📈 Hourly Anomaly Trend")
            if 'ts' in results_df.columns:
                hourly_anom = results_df.set_index('ts').resample('1h')['ensemble_anomaly'].sum()
                fig = px.line(hourly_anom, title="Anomalies per Hour")
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("#### 🔴 Anomalies by Device")
            device_anom = results_df.groupby('device')['ensemble_anomaly'].sum().sort_values(ascending=False)
            fig = px.bar(device_anom, title="Anomaly Count by Device")
            st.plotly_chart(fig, use_container_width=True)
        
        # Algorithm comparison
        st.markdown("#### ⚖️ Algorithm Comparison")
        algo_results = {
            'Isolation Forest': results_df['iso_anomaly'].sum(),
            'Local Outlier Factor': results_df['lof_anomaly'].sum(),
            'Autoencoder': results_df['ae_anomaly'].sum(),
            'Ensemble (Voting)': results_df['ensemble_anomaly'].sum()
        }
        fig = px.bar(x=list(algo_results.keys()), y=list(algo_results.values()),
                     title="Anomalies Detected by Algorithm", labels={'y': 'Count'})
        st.plotly_chart(fig, use_container_width=True)
        
        # Score distributions
        st.markdown("#### 📊 Anomaly Score Distributions")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            fig = px.histogram(results_df, x='iso_scores', nbins=50, title="Isolation Forest Scores")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.histogram(results_df, x='lof_scores', nbins=50, title="LOF Scores")
            st.plotly_chart(fig, use_container_width=True)
        
        with col3:
            fig = px.histogram(results_df, x='ae_scores', nbins=50, title="Autoencoder Errors")
            st.plotly_chart(fig, use_container_width=True)
    
    # ==================== TAB 2: REAL-TIME DETECTION ====================
    with tab2:
        st.subheader("Enter Sensor Values for Anomaly Detection")
        st.info("Provide current sensor readings to check if they represent an anomaly")
        
        # Input fields
        col1, col2 = st.columns(2)
        with col1:
            co = st.number_input("CO Level", value=0.0)
            humidity = st.number_input("Humidity (%)", value=50.0)
            lpg = st.number_input("LPG Level", value=0.0)
            temp = st.number_input("Temperature (°C)", value=25.0)
        
        with col2:
            smoke = st.number_input("Smoke Level", value=0.0)
            light = st.checkbox("Light", value=False)
            motion = st.checkbox("Motion", value=False)
        
        if st.button("🔍 Check for Anomaly", use_container_width=True):
            # Compute rolling statistics (using global means as approximation)
            co_rolling_mean = results_df['co'].mean()
            co_rolling_std = results_df['co'].std()
            temp_rolling_mean = results_df['temp'].mean()
            humidity_rolling_mean = results_df['humidity'].mean()
            co_temp_interaction = co * temp
            smoke_lpg_ratio = smoke / (lpg + 1e-8)
            
            input_values = [
                co, humidity, lpg, smoke, temp,
                int(light), int(motion),
                co_rolling_mean, co_rolling_std, temp_rolling_mean,
                humidity_rolling_mean, co_temp_interaction, smoke_lpg_ratio
            ]
            
            result = detect_anomalies(input_values, scaler, iso_forest, lof, autoencoder, ae_threshold)
            
            if result:
                st.markdown("---")
                st.markdown("#### 📋 Detection Results")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    iso_status = "🔴 Anomaly" if result['iso_anomaly'] else "✅ Normal"
                    st.metric("Isolation Forest", iso_status)
                
                with col2:
                    lof_status = "🔴 Anomaly" if result['lof_anomaly'] else "✅ Normal"
                    st.metric("Local Outlier Factor", lof_status)
                
                with col3:
                    ae_status = "🔴 Anomaly" if result['ae_anomaly'] else "✅ Normal"
                    st.metric("Autoencoder", ae_status)
                
                with col4:
                    ensemble_status = "🔴 Anomaly" if result['ensemble_anomaly'] else "✅ Normal"
                    st.metric("Ensemble Vote", ensemble_status)
                
                st.markdown("---")
                
                # Ensemble explanation
                st.markdown("#### 🗳️ Ensemble Voting Logic")
                st.info(f"**{result['ensemble_vote']}/3 algorithms detected anomaly**")
                if result['ensemble_vote'] >= 2:
                    st.error("⚠️ **ANOMALY DETECTED** - At least 2 algorithms agree this is anomalous")
                else:
                    st.success("✅ **NORMAL** - Less than 2 algorithms detected anomaly")
                
                # Scores
                st.markdown("#### 📊 Anomaly Scores")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Isolation Forest Score", f"{result['iso_score']:.4f}")
                with col2:
                    st.metric("LOF Score", f"{result['lof_score']:.4f}")
                with col3:
                    st.metric("Reconstruction Error", f"{result['ae_score']:.6f}")
    
    # ==================== TAB 3: ABOUT ====================
    with tab3:
        st.markdown("## About This Project")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Isolation Forest")
            st.markdown("""
            - **Method**: Tree-based ensemble algorithm
            - **How it works**: Isolates anomalies by randomly selecting features
            - **Best for**: High-dimensional data with sparse anomalies
            - **Parameters**: contamination=0.05, n_estimators=100
            """)
            
            st.markdown("### 🌐 Local Outlier Factor (LOF)")
            st.markdown("""
            - **Method**: Density-based local outlier detection
            - **How it works**: Compares local density of points
            - **Best for**: Finding local anomalies in clusters
            - **Parameters**: n_neighbors=20, contamination=0.05
            """)
        
        with col2:
            st.markdown("### 🧠 Deep Autoencoder")
            st.markdown("""
            - **Method**: Neural network reconstruction error
            - **How it works**: Detects high reconstruction errors
            - **Best for**: Complex non-linear patterns
            - **Architecture**: 13 → 10 → 8 → 6 (bottleneck) → 8 → 10 → 13
            - **Training**: 50 epochs, MSE loss
            """)
            
            st.markdown("### 🗳️ Ensemble Voting")
            st.markdown("""
            - **Strategy**: Anomaly flagged if 2+ methods agree
            - **Advantage**: Reduces false positives
            - **Robustness**: Combines strengths of all three methods
            """)
        
        st.markdown("---")
        st.markdown("### 📂 Dataset Information")
        st.markdown(f"""
        **Source**: [Kaggle - Environmental Sensor Data (132K records)](https://www.kaggle.com/datasets/garystafford/environmental-sensor-data-132k)
        - **Total Records**: {len(results_df):,}
        - **Unique Devices**: {results_df['device'].nunique()}
        - **Features**: CO, Humidity, LPG, Smoke, Temperature, Light, Motion
        """)
        
        st.markdown("### 🚀 How to Use")
        st.markdown("""
        1. **Dashboard Tab**: View historical analysis and trends
        2. **Real-Time Detection Tab**: Enter sensor values to check for anomalies
        3. **Ensemble Voting**: 2+ algorithms must agree to flag anomaly
        """)
