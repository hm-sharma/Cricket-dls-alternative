# Cricket DLS Alternative - ML-Based Target Calculator

A machine learning-based alternative to the Duckworth-Lewis-Stern (DLS) method for calculating revised targets and par scores in rain-interrupted cricket matches.

## 🎯 Project Overview

This project uses XGBoost machine learning models trained on historical T20 International match data to calculate fair revised targets and par scores when matches are interrupted by rain. 

Unlike the traditional static DLS tables, this approach:
- ✅ Learns from actual match outcomes using historical T20I data.
- ✅ Uses transparent, data-driven predictions.
- ✅ Considers match context (wickets lost, balls bowled, and run rate).
- ✅ Adapts to modern high-scoring trends.
- ✅ Includes an interactive dark-mode Web Dashboard.

---

## 🏗️ Architecture & Methodology

### ML-Derived Resource Percentage Method
Rather than using a simple win predictor which is highly unstable at the start of a shortened chase (and ignores how many overs are actually available), this project models the core concept of **DLS Resources** using a machine learning regression model:

1. **1st Innings Model**: Predicts the expected final score of the batting team from any match state.
2. **Resource Percentage Calculation**: We query the model at over boundaries and linearly interpolate the expected remaining runs. The resource percentage remaining at $(W \text{ wickets}, B \text{ balls remain})$ is defined as:
   $$\text{Resource}(W, B) = \frac{\text{predict\_score}(Runs_{\text{ref}}, W, B) - Runs_{\text{ref}}}{\text{venue\_avg}}$$
3. **Monotonicity Enforcement**: Post-processing guarantees that resource percentages decrease monotonically as wickets are lost and balls remaining decreases.
4. **Target & Par Score Adjustments**: We apply standard DLS resource ratio formulas to calculate revised targets (for shortened matches) and par scores (for abandonments).

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Dependencies: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `requests` (installed via `requirements.txt`)

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/cricket-dls-alternative.git
   cd cricket-dls-alternative
   ```

2. Create a virtual environment and activate it:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 💻 Usage & Execution

### Step 1: Retrain the Models (Optional)
If you need to train the models locally on your current python environment:
```bash
python improved_model_trainer.py
```
This trains the 1st and 2nd innings models and saves them to the `models/` directory.

### Step 2: Launch the Web Dashboard
Start the local Python HTTP server:
```bash
python app.py
```
Then open your browser and navigate to:
👉 **`http://localhost:8000`**

The dashboard allows you to:
- Select between **Revised Target** and **Par Score** modes.
- Enter custom match parameters (runs, wickets, overs faced).
- Dynamic Charting: Displays the ML resource percentage decay curves.
- Comparison: Compare the ML-derived target against proportional targets and traditional DLS estimations.

### Step 3: Run Command Line Examples
To run command line demonstrations and interactive inputs:
```bash
python dls_replacement.py
```

### Step 4: Run Unit Tests
To run the automated verification suite for resource monotonicity:
```bash
python scratch/test_dls_logic.py
```

---

## 📁 Project Structure

```
cricket-dls-alternative/
│
├── app.py                      # Unbuffered HTTP server & API backend (Port 8000)
├── dls_replacement.py          # Core DLS alternative resource mathematics
├── improved_model_trainer.py   # Script to train XGBoost regression & classifier models
├── requirements.txt            # Python dependencies
├── README.md                   # This documentation
│
├── web/                        # Web Dashboard Frontend
│   ├── index.html              # Dark glassmorphism structure
│   ├── style.css               # Styling and premium micro-animations
│   └── app.js                  # AJAX controller & Chart.js graph visualization
│
├── scratch/
│   └── test_dls_logic.py       # Unit tests verifying monotonicity and targets
│
└── models/                     # Pickled XGBoost models & feature lists
    ├── t20s_1st_innings.pkl
    └── t20s_1st_features.json
```

---

## 📊 Sample Results

### Case 1: T20 Match Reduced to 15 Overs (Target Calculation)
- **Scenario**: Team 1 scores 180/5 in 20.0 overs. Rain reduces Team 2's chase to 15.0 overs before they start batting.
- **ML-Based DLS Target**: **127 runs** (Ours)
- **Proportional Target**: 136 runs
- **Traditional DLS Target**: ~153 runs

### Case 2: Chase Interrupted & Abandoned (Par Score Calculation)
- **Scenario**: Team 1 scored 175/7 in 20.0 overs. Team 2 is currently at 100/3 in 11.0 overs when play is abandoned.
- **ML-Based Par Score**: **102 runs**
- **Verdict**: Team 1 wins by 2 runs.