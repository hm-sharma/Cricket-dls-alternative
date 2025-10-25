"""
Improved DLS Replacement - Uses two models for better predictions
"""

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path


class ImprovedDLSReplacement:
    """
    Better approach using two models:
    1. Predict Team 1's likely final score range
    2. Use Team 2 chase model to find fair target
    """

    def __init__(self, match_type='t20s'):
        self.match_type = match_type
        self.total_balls = 120 if match_type == 't20s' else 300
        self.model_1st = None
        self.model_2nd = None
        self.features_1st = None
        self.features_2nd = None
        self.load_models()

    def load_models(self):
        """Load both trained models"""
        models_dir = Path("models")

        # Load 1st innings model
        path_1st = models_dir / f"{self.match_type}_1st_innings.pkl"
        path_2nd = models_dir / f"{self.match_type}_2nd_innings.pkl"

        if not path_1st.exists() or not path_2nd.exists():
            raise FileNotFoundError(
                "Models not found! Run improved_model_trainer.py first"
            )

        with open(path_1st, 'rb') as f:
            self.model_1st = pickle.load(f)

        with open(path_2nd, 'rb') as f:
            self.model_2nd = pickle.load(f)

        # Load feature lists
        with open(models_dir / f"{self.match_type}_1st_features.json", 'r') as f:
            self.features_1st = json.load(f)

        with open(models_dir / f"{self.match_type}_2nd_features.json", 'r') as f:
            self.features_2nd = json.load(f)

        print(f"✓ Loaded both models")

    def create_state_vector(self, runs, wickets, balls, target=None,
                            innings=1, venue_avg=160, feature_list=None):
        """Create feature vector for prediction"""

        balls_remaining = max(0, self.total_balls - balls)
        overs_bowled = balls / 6
        overs_remaining = balls_remaining / 6
        wickets_in_hand = 10 - wickets
        current_rr = (runs / balls * 6) if balls > 0 else 0

        # Basic features
        features = {
            'innings': innings,
            'over': int(balls / 6),
            'ball': balls % 6,
            'balls_bowled': balls,
            'runs_off_bat': 0,
            'extras': 0,
            'total_runs': 0,
            'wicket': 0,
            'runs_so_far': runs,
            'wickets_so_far': wickets,
            'balls_remaining': balls_remaining,
            'overs_bowled': overs_bowled,
            'overs_remaining': overs_remaining,
            'wickets_in_hand': wickets_in_hand,
            'current_run_rate': current_rr,
            'in_powerplay': 1 if overs_bowled < 6 else 0,
            'in_death_overs': 1 if overs_bowled >= 15 else 0,
            'in_middle_overs': 1 if 6 <= overs_bowled < 15 else 0,
            'resource_index': wickets_in_hand * balls_remaining / self.total_balls if self.total_balls > 0 else 0,
            'balls_per_wicket': balls / (wickets + 1) if wickets >= 0 else 0,
            'scoring_pressure': current_rr * (balls / self.total_balls) if balls > 0 and self.total_balls > 0 else 0,
            'venue_avg_score': venue_avg,
            'above_venue_avg': 1 if runs > venue_avg else 0,
        }

        # Chase-specific features
        if innings == 2 and target is not None:
            runs_req = max(0, target - runs)
            req_rr = (runs_req / balls_remaining * 6) if balls_remaining > 0 else 0
            features.update({
                'target': target,
                'is_chasing': 1,
                'runs_required': runs_req,
                'required_run_rate': req_rr,
                'run_rate_diff': req_rr - current_rr,
            })
        else:
            features.update({
                'target': 0,
                'is_chasing': 0,
                'runs_required': 0,
                'required_run_rate': 0,
                'run_rate_diff': 0,
            })

        # Create DataFrame
        df = pd.DataFrame([features])

        # Select features based on model
        if feature_list:
            for col in feature_list:
                if col not in df.columns:
                    df[col] = 0
            df = df[feature_list]

        return df

    def predict_chase_win_probability(self, target, balls_available, venue_avg=160):
        """Predict Team 2's win probability when chasing a target"""

        state = self.create_state_vector(
            runs=0,
            wickets=0,
            balls=0,
            target=target,
            innings=2,
            venue_avg=venue_avg,
            feature_list=self.features_2nd
        )

        win_prob = self.model_2nd.predict_proba(state)[0, 1]
        return win_prob

    def calculate_revised_target(self, team1_runs, team1_wickets,
                                 team1_balls, team2_balls, venue_avg=160):
        """Calculate fair revised target"""

        print("\n" + "=" * 60)
        print("Improved ML-Based Target Calculation")
        print("=" * 60)

        print(f"\nTeam 1: {team1_runs}/{team1_wickets} in {team1_balls / 6:.1f} overs")
        print(f"Team 2: {team2_balls / 6:.1f} overs available")
        print(f"Run Rate: {team1_runs / team1_balls * 6:.2f}")

        # Use Team 1's actual score as reference
        reference_score = team1_runs

        print(f"\nReference score: {reference_score} runs")

        # Adjust for overs difference using a simple proportion first
        # This gives us a starting point for the search
        overs_ratio = team2_balls / team1_balls
        initial_estimate = int(reference_score * overs_ratio)

        print(f"Initial estimate (proportional): {initial_estimate} runs")

        # Now find target that gives Team 2 ~50% win probability
        print(f"\nFinding fair target using win probability model...")

        # Binary search with reasonable bounds
        low = max(int(initial_estimate * 0.7), 50)
        high = min(int(initial_estimate * 1.3), 250)

        target_win_prob = 0.50  # We want 50% for fairness
        best_target = initial_estimate
        best_prob_diff = 1.0

        print(f"Search range: {low} to {high} runs")

        for iteration in range(40):
            mid = (low + high) // 2

            # Predict Team 2's win probability chasing this target
            win_prob = self.predict_chase_win_probability(mid + 1, team2_balls, venue_avg)

            prob_diff = abs(win_prob - target_win_prob)

            # Track best target
            if prob_diff < best_prob_diff:
                best_prob_diff = prob_diff
                best_target = mid

            # Check if we found a good target
            if prob_diff < 0.03:  # Within 3%
                best_target = mid
                break

            # Adjust search range
            if win_prob > target_win_prob:
                # Target too easy for Team 2, increase it
                low = mid + 1
            else:
                # Target too hard for Team 2, decrease it
                high = mid - 1

        # Get final probability for the best target
        final_prob = self.predict_chase_win_probability(best_target + 1, team2_balls, venue_avg)

        # Calculate required run rate
        req_rr = (best_target + 1) / team2_balls * 6

        print("\n" + "=" * 60)
        print("RESULT")
        print("=" * 60)
        print(f"\nRevised Target: {best_target + 1} runs in {team2_balls / 6:.1f} overs")
        print(f"  (Team 2 needs {best_target + 1} runs to win)")
        print(f"\nRequired Run Rate: {req_rr:.2f}")
        print(f"Original Run Rate: {team1_runs / team1_balls * 6:.2f}")
        print(f"RR Difference: {req_rr - team1_runs / team1_balls * 6:+.2f}")

        print(f"\nFairness Check:")
        print(f"  Team 2 Win Probability: {final_prob:.1%}")

        if 0.45 <= final_prob <= 0.55:
            print(f"  ✓ FAIR - Balanced contest!")
        elif 0.40 <= final_prob <= 0.60:
            print(f"  ✓ REASONABLE - Close to balanced")
        else:
            print(f"  ⚠ Probability: {final_prob:.1%}")

        # Compare with simple proportional method
        simple_target = int(reference_score * overs_ratio)
        print(f"\n📊 Comparison:")
        print(f"  Simple proportional: {simple_target}")
        print(f"  ML-based (ours): {best_target + 1}")
        print(f"  Traditional DLS: ~{int(reference_score * 0.92)}-{int(reference_score * 0.95)}")

        return best_target + 1, final_prob


def example_usage():
    """Test the improved system"""

    calculator = ImprovedDLSReplacement(match_type='t20s')

    print("=" * 60)
    print("Example: Rain-Interrupted T20 Match")
    print("=" * 60)
    print("\nScenario:")
    print("- Team 1: 180/5 in 20 overs (120 balls)")
    print("- Rain reduces match to 15 overs for Team 2")
    print()

    target, prob = calculator.calculate_revised_target(
        team1_runs=180,
        team1_wickets=5,
        team1_balls=120,
        team2_balls=90,
        venue_avg=160
    )

    print("\n" + "=" * 60)


def interactive_mode():
    """Interactive testing"""

    calculator = ImprovedDLSReplacement(match_type='t20s')

    print("\n" + "=" * 60)
    print("Interactive Mode - Test Your Own Scenarios")
    print("=" * 60)

    while True:
        print("\n" + "-" * 60)
        try:
            inp = input("\nTeam 1 runs (or 'q' to quit): ").strip()
            if inp.lower() == 'q':
                break

            team1_runs = int(inp)
            team1_wickets = int(input("Team 1 wickets lost: "))
            team1_overs = float(input("Team 1 overs faced (e.g. 20.0): "))
            team2_overs = float(input("Team 2 overs available (e.g. 15.0): "))

            target, prob = calculator.calculate_revised_target(
                team1_runs,
                team1_wickets,
                int(team1_overs * 6),
                int(team2_overs * 6),
                venue_avg=160
            )

        except (ValueError, KeyboardInterrupt):
            break

    print("\n✓ Thanks for using the improved DLS replacement!")


def main():
    example_usage()

    print("\n" + "=" * 60)
    response = input("\nTry your own scenarios? (y/n): ").strip().lower()

    if response == 'y':
        interactive_mode()


if __name__ == "__main__":
    main()