# Intern ID: CITS1347

## 🚀 IoT Anomaly Detection System

A production-ready multi-algorithm anomaly detection system for IoT sensor data using ensemble voting. Combines **Isolation Forest**, **Local Outlier Factor (LOF)**, and a **Deep Autoencoder** for robust anomaly detection.

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Setup Kaggle API for automatic dataset download
# Create ~/.kaggle/kaggle.json with your Kaggle API credentials
# Get credentials from: https://www.kaggle.com/account

# 3. Train the models (run the Jupyter notebook)
cd notebooks
jupyter notebook
# Open anomaly_detection.ipynb and run all cells
# The first cell will automatically download the dataset from Kaggle if needed!

# 4. Launch the dashboard
cd ..
streamlit run app/app.py
```

That's it! Your browser will open to the interactive dashboard. 📊

**Note**: The dataset is downloaded automatically by the notebook on first run from Kaggle. It's NOT stored in GitHub to keep the repository size small (perfect for internship projects!)

---

## 📊 What This Does

This project implements a **three-method ensemble approach** to detect anomalies in IoT sensor data:

1. **Detects Anomalies** - Identifies unusual sensor readings using three independent algorithms
2. **Visualizes Results** - Interactive Streamlit dashboard with real-time detection
3. **Provides Ensemble Voting** - Anomaly flagged only if 2+ methods agree (reduces false positives)
4. **Enables Real-Time Inference** - Test any sensor values for anomalies

### Real-World Example

Imagine monitoring a building's CO levels:
- **Normal**: CO = 0.5, Humidity = 45%, Temp = 22°C → ✅ Normal
- **Anomalous**: CO = 5.0, Humidity = 95%, Temp = 45°C → 🔴 Anomaly
- **Borderline**: One algorithm says anomaly, two say normal → ✅ Normal (ensemble protects against false positives)

---

## 📋 Setup & Installation

### Prerequisites
- Python 3.8+
- pip (Python package manager)
- Kaggle account (free at https://kaggle.com)
- Git

### Installation Steps

```bash
# Clone the repository
git clone https://github.com/Rahi1108/Anomaly-Detection-in-IoT-Sensors.git
cd Anomaly-Detection-in-IoT-Sensors

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Setup Kaggle API (for automatic dataset download)
# 1. Go to https://www.kaggle.com/account
# 2. Click "Create New Token" (downloads kaggle.json)
# 3. Save it to ~/.kaggle/kaggle.json
# Windows: C:\Users\<YourUsername>\.kaggle\kaggle.json
# Linux/Mac: ~/.kaggle/kaggle.json
```

---

## 🏃 How to Run

### Part 1: Train the Models (Do This First!)

The notebook trains three different algorithms and saves all models:

```bash
cd notebooks
jupyter notebook
```

Your browser will open with Jupyter. Click on `anomaly_detection.ipynb`.

**Setup Requirements**:
- Kaggle account (free at https://kaggle.com)
- Kaggle API credentials (download from your Kaggle Account page and save to `~/.kaggle/kaggle.json`)

**Run the notebook:**
- Click the ▶️ button or press `Shift + Enter` on each cell
- OR use the "Run All" button (faster)
- Watch for the ✓ checkmarks that show each cell completed successfully

**What happens:**
- **Cell 1 (Setup)**: Automatically downloads the 132K sensor records from Kaggle using `kagglehub`
- **Cells 2-11**: Trains three different anomaly detection algorithms (~2 minutes)
- **Cells 12-30**: Generates beautiful visualizations and analysis
- **Final cell**: Saves all 5 models and results CSV

Once you see checkmarks on every cell, you're done! ✅

### Part 2: Launch the Dashboard

Once the notebook completes successfully:

```bash
cd ..
streamlit run app/app.py
```

Your browser will open to the interactive dashboard at `http://localhost:8501`

**Dashboard Features:**
- **📊 Dashboard Tab**: Historical analysis, hourly trends, device statistics
- **🔴 Real-Time Tab**: Enter sensor values to check for anomalies in real-time
- **ℹ️ About Tab**: Algorithm explanations and project information

---

## 🧠 Algorithm Explanations

### 1️⃣ Isolation Forest

**What it does:** Isolates anomalies by randomly building decision trees

**How it works:**
- Randomly selects features and split values
- Anomalies are "easier to isolate" → require fewer splits
- Normal points need more splits to isolate

**Best for:** High-dimensional data, works well with sparse anomalies

**Parameters Used:**
- `contamination=0.05`: Expect ~5% anomalies
- `n_estimators=100`: 100 trees in the ensemble

**Real-world example:**
```
CO level = 0.5 (normal) → Takes many splits to isolate → Normal
CO level = 10.0 (anomaly) → Takes few splits to isolate → Anomaly!
```

---

### 2️⃣ Local Outlier Factor (LOF)

**What it does:** Compares local density of points with their neighbors

**How it works:**
- For each point, calculates how "dense" the surrounding area is
- If density is much lower than neighbors → anomaly
- If density is similar to neighbors → normal

**Best for:** Finding local anomalies in mixed clusters

**Parameters Used:**
- `n_neighbors=20`: Compare with 20 nearest neighbors
- `contamination=0.05`: Expect ~5% anomalies

**Real-world example:**
```
Neighborhood 1: All CO levels = 0.5 (dense area)
  Your point: CO = 0.4 → Normal (similar density)
  
Neighborhood 2: All CO levels = 0.5, then your point: CO = 5.0
  Your point is isolated → Anomaly!
```

---

### 3️⃣ Deep Autoencoder

**What it does:** Learns to reconstruct normal sensor patterns, flags high reconstruction errors as anomalies

**How it works:**
1. **Encoder**: Compresses input (13 features → 6 bottleneck)
2. **Decoder**: Reconstructs from compression (6 → 13 features)
3. **Normal data**: Reconstructs well (low error)
4. **Anomalies**: Reconstruct poorly (high error)

**Architecture:**
```
Input (13 features)
  ↓
Dense(10) → ReLU
  ↓
Dense(8) → ReLU
  ↓
Dense(6) → ReLU (BOTTLENECK)
  ↓
Dense(8) → ReLU
  ↓
Dense(10) → ReLU
  ↓
Output (13 features)
```

**Training:**
- 50 epochs
- Batch size: 256
- Loss: Mean Squared Error (MSE)
- Threshold: 95th percentile of reconstruction error

**Real-world example:**
```
Normal pattern: [0.5, 45, 0.1, 0.2, 22, 1, 0, ...]
  Reconstructs as: [0.51, 45.2, 0.09, 0.19, 22.1, 1, 0, ...]
  Error: 0.005 ✅ Normal

Anomalous pattern: [5.0, 95, 0.8, 1.5, 45, 0, 1, ...]
  Reconstructs as: [0.6, 48, 0.15, 0.25, 23, 1, 0, ...]
  Error: 12.5 🔴 Anomaly!
```

---

### 🗳️ Ensemble Voting

**Strategy:** Anomaly flagged if **2 or more** methods agree

**Why this works:**
- **Reduces false positives**: One algorithm alone might be wrong
- **Robust**: Combines strengths of all three methods
- **Interpretable**: Can see which algorithms agree

**Example:**
```
Input: [5.0, 95, 0.8, 1.5, 45, 0, 1]

Isolation Forest: 🔴 Anomaly
Local Outlier Factor: 🔴 Anomaly
Autoencoder: ✅ Normal

Result: 2/3 agree → 🔴 ANOMALY
```

---

## 📂 Project Files

```
Anomaly-Detection-in-IoT-Sensors/
├── README.md                                  # This file
├── requirements.txt                           # Python dependencies
├── .gitignore                                 # Git ignore rules
├── .gitattributes                             # Git LFS configuration
│
├── app/
│   └── app.py                                 # Streamlit dashboard
│
├── notebooks/
│   └── anomaly_detection.ipynb                # Training & analysis notebook (34 cells)
│
├── dataset/                                   # Generated by notebook
│   ├── iot_telemetry_data.csv                # Downloaded from Kaggle (NOT in git)
│   └── anomaly_detection_results.csv         # Results from training (NOT in git)
│
└── models/                                    # Generated by notebook
    ├── scaler.pkl                            # StandardScaler (normalizes features)
    ├── isolation_forest.pkl                  # Trained Isolation Forest model
    ├── lof.pkl                               # Trained LOF model
    ├── autoencoder.h5                        # Trained Autoencoder model
    └── ae_threshold.pkl                      # Autoencoder threshold (95th percentile)
```

---

## 📥 About the Dataset

**Source**: [Environmental Sensor Data (132K records)](https://www.kaggle.com/datasets/garystafford/environmental-sensor-data-132k) from Kaggle by Gary Stafford

The dataset is **NOT stored in GitHub** to keep the repository lean (perfect for internship projects!). Instead:

1. **First time running**: The notebook automatically downloads the dataset from Kaggle using `kagglehub` (Cell 1)
2. **Subsequent runs**: Uses the local copy already in your `dataset/` folder
3. **Git LFS setup**: Models and large files use Git LFS for efficient storage

**Note**: To download from Kaggle, you'll need:
- A Kaggle account (free at https://kaggle.com)
- Kaggle API credentials (~/.kaggle/kaggle.json)
- The `kagglehub` package (automatically installed via requirements.txt)

This approach means:
- ✅ Small repository size (~50MB instead of 400MB)
- ✅ Faster cloning and pushing
- ✅ Professional structure for production projects
- ✅ Dataset always fresh from authoritative source
- ✅ Proper attribution to original data source

---

## 🧪 Example Usage

### Example 1: Check a Single Reading

**Scenario**: Your IoT sensor just sent these readings:
- CO: 0.8 ppm
- Humidity: 42%
- LPG: 0.15 ppm
- Smoke: 0.3 ppm
- Temperature: 23.5°C
- Light: On (1)
- Motion: Off (0)

**Steps:**
1. Open the dashboard
2. Go to "Real-Time Detection" tab
3. Enter these values
4. Click "Check for Anomaly"
5. Result: Likely ✅ Normal (all sensors within expected ranges)

### Example 2: Test an Anomalous Pattern

**Scenario**: Your sensor readings are way off:
- CO: 8.5 ppm (extremely high!)
- Humidity: 98%
- LPG: 2.5 ppm
- Smoke: 4.2 ppm
- Temperature: 42°C
- Light: Off (0)
- Motion: On (1)

**Steps:**
1. Open the dashboard
2. Go to "Real-Time Detection" tab
3. Enter these values
4. Click "Check for Anomaly"
5. Result: Likely 🔴 Anomaly (all three algorithms detect it)

---

## 🐛 Troubleshooting

### "Models not loaded" Error
**Problem**: Dashboard says "Models not loaded. Please run the notebook first"

**Solution**:
1. Make sure you've run `notebooks/anomaly_detection.ipynb` until completion
2. Verify these files exist:
   - `models/scaler.pkl`
   - `models/isolation_forest.pkl`
   - `models/lof.pkl`
   - `models/autoencoder.h5`
   - `models/ae_threshold.pkl`
   - `dataset/anomaly_detection_results.csv`
3. Re-run the notebook if files are missing

### "Dataset not found" Error
**Problem**: Notebook can't download the dataset

**Solution**:
1. Verify Kaggle API credentials are installed:
   - Visit https://www.kaggle.com/account
   - Click "Create New Token"
   - Save `kaggle.json` to `~/.kaggle/kaggle.json`
2. Verify `kagglehub` is installed: `pip install kagglehub`
3. Try running the setup cell manually

### Kaggle API Issues
**Problem**: "Kaggle credentials not found" or permission errors

**Solution**:
1. Download credentials from https://www.kaggle.com/account (requires login)
2. Create folder: `~/.kaggle/` (or `C:\Users\<YourUsername>\.kaggle\` on Windows)
3. Move `kaggle.json` to that folder
4. Run `chmod 600 ~/.kaggle/kaggle.json` on Linux/Mac (Windows doesn't need this)

### Streamlit Won't Start
**Problem**: `streamlit: command not found`

**Solution**:
```bash
pip install streamlit==1.28.1
streamlit run app/app.py
```

---

## 🚀 Next Steps

After successfully running this project:

1. **Understand the algorithms**: Read the algorithm explanations above
2. **Modify parameters**: Try different contamination rates or n_neighbors in the notebook
3. **Add more features**: Include additional sensor data or rolling statistics
4. **Deploy to cloud**: Use Streamlit Cloud for free hosting
5. **Real-time inference**: Connect live sensor data to the dashboard

---

## 📚 References

- [Isolation Forest Paper](https://cs.anu.edu.au/wp-content/uploads/2012/11/14-649.pdf)
- [Local Outlier Factor Paper](https://www.dbs.ifi.lmu.de/Publikationen/Papers/LOF.pdf)
- [Autoencoder Anomaly Detection](https://www.tensorflow.org/tutorials/generative/autoencoder)
- [Kaggle Dataset](https://www.kaggle.com/datasets/garystafford/environmental-sensor-data-132k)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## 📄 License

This project is open source and available under the MIT License.

---

## 🤝 Contributing

Found a bug or want to improve this? Feel free to:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

---

## 📞 Contact

For questions or suggestions, please open an issue on GitHub.

Happy detecting! 🔍✨
