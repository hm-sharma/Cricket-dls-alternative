# Cricket DLS Alternative - ML-Based Target Calculator

A machine learning-based alternative to the Duckworth-Lewis-Stern (DLS) method for calculating revised targets in rain-interrupted cricket matches.

## 🎯 Project Overview

This project uses XGBoost machine learning models trained on historical T20 International match data to calculate fair revised targets when matches are interrupted by rain. Unlike the traditional DLS method, this approach:

- ✅ Learns from actual match outcomes
- ✅ Uses transparent, data-driven predictions
- ✅ Considers match context (wickets, run rate, overs remaining)
- ✅ Ensures both teams have equal win probability

## 🏗️ Architecture

### Two-Model Approach

1. **1st Innings Model**: Predicts final score from current match state
2. **2nd Innings Model**: Predicts win probability during chase

This separation allows for more accurate predictions by treating batting first and chasing as distinct tasks.

## 📊 Model Performance

### 1st Innings (Score Prediction)
- **Test MAE**: ~19 runs
- **R² Score**: 0.627
- Predicts final score within ±19 runs on average

### 2nd Innings (Win Prediction)
- **Test Accuracy**: 80.4%
- **Training Accuracy**: 85.0%
- **Overfitting Gap**: 4.6% ✓ Good generalization

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip

### Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/cricket-dls-alternative.git
cd cricket-dls-alternative
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Usage

#### Step 1: Download Data
```bash
python data_downloader.py
```
Downloads T20I match data from Cricsheet.

#### Step 2: Process Data
```bash
python data_loader.py
```
Parses JSON files into ball-by-ball CSV format.

#### Step 3: Feature Engineering
```bash
python feature_engineering.py
```
Creates ML features from ball-by-ball data.

#### Step 4: Train Models
```bash
python improved_model_trainer.py
```
Trains both the 1st and 2nd innings models.

#### Step 5: Calculate Revised Targets
```bash
python improved_dls_replacement.py
```
Run the DLS replacement calculator with example scenarios or interactive mode.

## 💡 Example

**Scenario**: Team 1 scores 180/5 in 20 overs. Rain reduces match to 15 overs for Team 2.

**Traditional DLS**: ~165-170 runs

**Our ML Model**: ~155-160 runs with Team 2 having ~50% win probability

## 📁 Project Structure

```
cricket-dls-alternative/
│
├── data_downloader.py              # Download cricket data
├── data_loader.py                  # Parse JSON to CSV
├── feature_engineering.py          # Create ML features
├── improved_model_trainer.py       # Train both models
├── improved_dls_replacement.py     # Calculate revised targets
│
├── models/                         # Trained models (included)
│   ├── t20s_1st_innings.pkl
│   ├── t20s_2nd_innings.pkl
│   ├── t20s_1st_features.json
│   └── t20s_2nd_features.json
│
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## 🔬 Methodology

### Feature Engineering

Key features used in the models:

**Match State:**
- Runs scored, wickets lost, balls bowled
- Balls/overs remaining
- Current run rate

**Context:**
- Powerplay indicator (first 6 overs)
- Death overs indicator (last 5 overs)
- Wickets in hand

**Chase-Specific (2nd innings only):**
- Target score
- Runs required
- Required run rate
- Run rate difference

### Model Training

**Regularization** to prevent overfitting:
- Max depth: 4
- L1/L2 regularization: 0.1/1.0
- Early stopping: 20 rounds
- Subsample: 0.7

**Data Split**: 80% training, 20% test (match-level split to prevent data leakage)

## 📈 Results & Insights

### Most Important Features (2nd Innings Model)
1. **Runs required** - Most critical factor
2. **Required run rate** - Determines pressure
3. **Wickets in hand** - Batting depth matters
4. **Balls remaining** - Time available
5. **Run rate difference** - How far behind/ahead

### Fairness Validation

The system ensures fairness by:
- Finding targets where Team 2 has ~50% win probability
- Binary search algorithm to find optimal target
- Validation against historical match outcomes

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- [ ] Add team strength ratings (Elo system)
- [ ] Include pitch/venue characteristics
- [ ] Support ODI format
- [ ] Add player-level features
- [ ] Create web interface
- [ ] Compare with actual DLS outcomes on historical matches

## 📚 Data Source

Data sourced from [Cricsheet](https://cricsheet.org/) - open cricket data in JSON format.

## ⚖️ License

This project is for educational purposes. Cricket data is sourced from Cricsheet under their terms of use.

## 🙏 Acknowledgments

- Cricsheet for providing free ball-by-ball data
- XGBoost library for the machine learning framework
- The cricket analytics community

## 📧 Contact

Created by hm-sharma - feel free to reach out!

---

**Note**: This is a research/educational project. For official cricket matches, the ICC-sanctioned DLS method should be used.