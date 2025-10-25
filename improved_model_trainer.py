"""
Improved Model Trainer - Separate models for 1st and 2nd innings
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle
import json

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
import xgboost as xgb
import matplotlib.pyplot as plt


class ImprovedPredictor:
    """
    Two-model approach:
    1. First innings: Predict final score
    2. Second innings: Predict win probability
    """

    def __init__(self, match_type='t20s'):
        self.match_type = match_type
        self.model_1st_innings = None  # Predicts final score
        self.model_2nd_innings = None  # Predicts win probability
        self.feature_columns_1st = None
        self.feature_columns_2nd = None
        self.total_balls = 120 if match_type == 't20s' else 300

    def load_data(self):
        """Load data"""
        filepath = Path(f"data/features/{self.match_type}_features.csv")
        if not filepath.exists():
            filepath_fixed = Path(f"data/features/{self.match_type}_features_fixed.csv")
            if filepath_fixed.exists():
                filepath = filepath_fixed

        print(f"Loading data from: {filepath}")
        df = pd.read_csv(filepath)
        print(f"Loaded {len(df):,} samples")

        return df

    def prepare_1st_innings_data(self, df):
        """Prepare data to predict final score from 1st innings state"""

        print("\n" + "=" * 60)
        print("Preparing 1st Innings Model Data")
        print("=" * 60)

        # Only 1st innings
        df_1st = df[df['innings'] == 1].copy()

        # Get final score for each match
        final_scores = df_1st.groupby('match_id')['runs_so_far'].max().to_dict()
        df_1st['final_score'] = df_1st['match_id'].map(final_scores)

        # Remove samples too close to end (last 2 overs)
        df_1st = df_1st[df_1st['balls_remaining'] >= 12]

        # Features
        exclude_cols = [
            'match_id', 'date', 'venue', 'match_type', 'team_batting',
            'team_bowling', 'toss_winner', 'toss_decision', 'winner',
            'result_type', 'wicket_type', 'equation', 'batting_team_won',
            'is_final', 'target', 'is_chasing', 'runs_required',
            'required_run_rate', 'run_rate_diff', 'final_score'
        ]

        self.feature_columns_1st = [col for col in df_1st.columns
                                    if col not in exclude_cols]

        X = df_1st[self.feature_columns_1st].fillna(0)
        y = df_1st['final_score']

        print(f"Samples: {len(X):,}")
        print(f"Features: {len(self.feature_columns_1st)}")
        print(f"Target: Final score (mean: {y.mean():.1f})")

        return X, y, df_1st

    def prepare_2nd_innings_data(self, df):
        """Prepare data to predict win probability during chase"""

        print("\n" + "=" * 60)
        print("Preparing 2nd Innings Model Data")
        print("=" * 60)

        # Only 2nd innings with valid targets
        df_2nd = df[(df['innings'] == 2) & (df['target'].notna())].copy()

        # Remove invalid targets
        df_2nd = df_2nd[df_2nd['target'] > 0]

        # Remove samples with missing target
        df_2nd = df_2nd.dropna(subset=['batting_team_won'])

        # Features (include chase-specific ones)
        exclude_cols = [
            'match_id', 'date', 'venue', 'match_type', 'team_batting',
            'team_bowling', 'toss_winner', 'toss_decision', 'winner',
            'result_type', 'wicket_type', 'equation', 'batting_team_won',
            'is_final'
        ]

        self.feature_columns_2nd = [col for col in df_2nd.columns
                                    if col not in exclude_cols]

        X = df_2nd[self.feature_columns_2nd].fillna(0)
        X = X.replace([np.inf, -np.inf], 0)
        y = df_2nd['batting_team_won'].astype(int)

        print(f"Samples: {len(X):,}")
        print(f"Features: {len(self.feature_columns_2nd)}")
        print(f"Target: Win/Loss (wins: {y.sum():,}, {y.mean():.1%})")

        return X, y, df_2nd

    def train_1st_innings_model(self, X_train, y_train, X_test, y_test):
        """Train model to predict final score"""

        print("\n" + "=" * 60)
        print("Training 1st Innings Model (Final Score Predictor)")
        print("=" * 60)

        params = {
            'objective': 'reg:squarederror',
            'max_depth': 5,
            'learning_rate': 0.1,
            'n_estimators': 150,
            'subsample': 0.8,
            'random_state': 42
        }

        self.model_1st_innings = xgb.XGBRegressor(**params)
        self.model_1st_innings.fit(X_train, y_train, verbose=False)

        # Evaluate
        y_train_pred = self.model_1st_innings.predict(X_train)
        y_test_pred = self.model_1st_innings.predict(X_test)

        train_mae = mean_absolute_error(y_train, y_train_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        test_r2 = r2_score(y_test, y_test_pred)

        print(f"\nMean Absolute Error:")
        print(f"  Training: {train_mae:.1f} runs")
        print(f"  Test: {test_mae:.1f} runs")
        print(f"  R² Score: {test_r2:.3f}")

        return {'mae': test_mae, 'r2': test_r2}

    def train_2nd_innings_model(self, X_train, y_train, X_test, y_test):
        """Train model to predict chase outcome"""

        print("\n" + "=" * 60)
        print("Training 2nd Innings Model (Chase Win Predictor)")
        print("=" * 60)

        # Reduced complexity to prevent overfitting
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': 4,  # Reduced from 6
            'learning_rate': 0.05,  # Slower learning
            'n_estimators': 150,  # Fewer trees
            'subsample': 0.7,  # More aggressive subsampling
            'colsample_bytree': 0.7,  # Sample features
            'min_child_weight': 3,  # Prevent overfitting
            'gamma': 0.1,  # Min loss reduction
            'reg_alpha': 0.1,  # L1 regularization
            'reg_lambda': 1.0,  # L2 regularization
            'random_state': 42
        }

        print("\nRegularization enabled to prevent overfitting:")
        print(f"  Max depth: {params['max_depth']}")
        print(f"  L1/L2 regularization: {params['reg_alpha']}/{params['reg_lambda']}")

        # Add early stopping to params for newer XGBoost versions
        params['early_stopping_rounds'] = 20

        self.model_2nd_innings = xgb.XGBClassifier(**params)

        # Train
        self.model_2nd_innings.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_test, y_test)],
            verbose=False
        )

        # Evaluate
        y_train_pred = self.model_2nd_innings.predict(X_train)
        y_test_pred = self.model_2nd_innings.predict(X_test)

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)

        gap = train_acc - test_acc

        print(f"\nAccuracy:")
        print(f"  Training: {train_acc:.1%}")
        print(f"  Test: {test_acc:.1%}")
        print(f"  Gap: {gap:.1%}", end="")

        if gap < 0.10:
            print(" ✓ Good generalization!")
        elif gap < 0.15:
            print(" ⚠ Slight overfitting")
        else:
            print(" ✗ Significant overfitting")

        return {'accuracy': test_acc, 'train_accuracy': train_acc, 'gap': gap}

    def train_both_models(self, df):
        """Train both models"""

        # === 1ST INNINGS MODEL ===
        X_1st, y_1st, df_1st = self.prepare_1st_innings_data(df)

        # Match-level split
        matches_1st = df_1st['match_id'].unique()
        train_matches, test_matches = train_test_split(
            matches_1st, test_size=0.2, random_state=42
        )

        train_mask = df_1st['match_id'].isin(train_matches)
        test_mask = df_1st['match_id'].isin(test_matches)

        X_train_1st = X_1st[train_mask]
        X_test_1st = X_1st[test_mask]
        y_train_1st = y_1st[train_mask]
        y_test_1st = y_1st[test_mask]

        metrics_1st = self.train_1st_innings_model(
            X_train_1st, y_train_1st, X_test_1st, y_test_1st
        )

        # === 2ND INNINGS MODEL ===
        X_2nd, y_2nd, df_2nd = self.prepare_2nd_innings_data(df)

        # Match-level split
        matches_2nd = df_2nd['match_id'].unique()
        train_matches, test_matches = train_test_split(
            matches_2nd, test_size=0.2, random_state=42
        )

        train_mask = df_2nd['match_id'].isin(train_matches)
        test_mask = df_2nd['match_id'].isin(test_matches)

        X_train_2nd = X_2nd[train_mask]
        X_test_2nd = X_2nd[test_mask]
        y_train_2nd = y_2nd[train_mask]
        y_test_2nd = y_2nd[test_mask]

        metrics_2nd = self.train_2nd_innings_model(
            X_train_2nd, y_train_2nd, X_test_2nd, y_test_2nd
        )

        return {**metrics_1st, **metrics_2nd}

    def save_models(self):
        """Save both models"""

        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True)

        # Save 1st innings model
        with open(models_dir / f"{self.match_type}_1st_innings.pkl", 'wb') as f:
            pickle.dump(self.model_1st_innings, f)

        with open(models_dir / f"{self.match_type}_1st_features.json", 'w') as f:
            json.dump(self.feature_columns_1st, f)

        # Save 2nd innings model
        with open(models_dir / f"{self.match_type}_2nd_innings.pkl", 'wb') as f:
            pickle.dump(self.model_2nd_innings, f)

        with open(models_dir / f"{self.match_type}_2nd_features.json", 'w') as f:
            json.dump(self.feature_columns_2nd, f)

        print(f"\n✓ Saved models to {models_dir}/")


def main():
    """Train improved two-model system"""

    print("=" * 60)
    print("Improved Two-Model Training System")
    print("=" * 60)

    predictor = ImprovedPredictor(match_type='t20s')

    # Load data
    df = predictor.load_data()

    # Train both models
    metrics = predictor.train_both_models(df)

    # Save
    predictor.save_models()

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print("\nNext step: Use improved_dls_replacement.py")


if __name__ == "__main__":
    main()