"""
Improved DLS Replacement - Uses ML-derived resources for revised target calculations
"""

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
import sys

# Configure stdout to use UTF-8 on Windows if supported, otherwise fall back to ASCII friendly prints
try:
    if sys.stdout.encoding.lower() != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8')
    CHECK_CHAR = "✓"
    CROSS_CHAR = "❌"
    WARN_CHAR = "⚠"
    BAR_CHAR = "📊"
except Exception:
    CHECK_CHAR = "[OK]"
    CROSS_CHAR = "[ERR]"
    WARN_CHAR = "[WARN]"
    BAR_CHAR = "[INFO]"


class ImprovedDLSReplacement:
    """
    ML-derived resource percentage replacement for the traditional DLS method.
    Uses the 1st innings score predictor model to calculate remaining run-scoring
    potential (resources) at any match state, then applies the DLS resource ratio logic.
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
        """Load trained models and feature lists"""
        models_dir = Path(__file__).parent / "models"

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

        print(f"{CHECK_CHAR} Loaded models successfully")

    def predict_score_at_over_end(self, runs, wickets, balls_bowled, venue_avg=160):
        """
        Predict the final score of the 1st innings at the end of an over.
        Enforces that balls_bowled is a multiple of 6 (or 0) to align with training data.
        """
        balls_bowled = min(self.total_balls, max(0, balls_bowled))
        # Ensure it's a multiple of 6 for model feature consistency
        balls_bowled = (balls_bowled // 6) * 6
        
        balls_remaining = max(0, self.total_balls - balls_bowled)
        overs_bowled = balls_bowled / 6
        overs_remaining = balls_remaining / 6
        wickets_in_hand = 10 - wickets
        current_rr = (runs / balls_bowled * 6) if balls_bowled > 0 else (venue_avg / 20)
        
        if balls_bowled > 0:
            over = int(balls_bowled / 6) - 1
            ball = 5
        else:
            over = 0
            ball = 0
            
        features = {
            'innings': 1,
            'over': over,
            'ball': ball,
            'balls_bowled': balls_bowled,
            'runs_off_bat': 1 if balls_bowled > 0 else 0,
            'extras': 0,
            'total_runs': 1 if balls_bowled > 0 else 0,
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
            'balls_per_wicket': balls_bowled / (wickets + 1) if wickets >= 0 else 0,
            'scoring_pressure': current_rr * (balls_bowled / self.total_balls) if balls_bowled > 0 and self.total_balls > 0 else 0,
            'venue_avg_score': venue_avg,
            'above_venue_avg': 1 if runs > venue_avg else 0,
        }
        
        df = pd.DataFrame([features])
        for col in self.features_1st:
            if col not in df.columns:
                df[col] = 0
        df = df[self.features_1st]
        
        return self.model_1st.predict(df)[0]

    def get_resource_percentage(self, wickets, balls_remaining, venue_avg=160):
        """
        Calculate remaining resource percentage using over-boundary linear interpolation.
        Enforces strict monotonicity with respect to wickets (more wickets lost = less resources).
        """
        if balls_remaining <= 0:
            return 0.0
            
        def get_raw_resource(w, b_rem):
            total_balls = self.total_balls
            balls_bowled = total_balls - b_rem
            
            # Determine surrounding over boundaries
            b_low = (balls_bowled // 6) * 6
            b_high = b_low + 6
            
            # Resource at low over boundary
            if b_low == 0:
                val_low = venue_avg * (10 - w) / 10
            else:
                runs_low = venue_avg * (b_low / total_balls)
                pred_low = self.predict_score_at_over_end(runs_low, w, b_low, venue_avg)
                val_low = max(0.0, pred_low - runs_low)
                
            # Resource at high over boundary
            if b_high > total_balls:
                val_high = 0.0
            else:
                runs_high = venue_avg * (b_high / total_balls)
                pred_high = self.predict_score_at_over_end(runs_high, w, b_high, venue_avg)
                val_high = max(0.0, pred_high - runs_high)
                
            # Linear interpolation
            weight = (balls_bowled - b_low) / 6.0
            rem_runs = val_low + weight * (val_high - val_low)
            
            # Express as a percentage of the venue average score
            res_pct = (rem_runs / venue_avg) * 100.0
            return min(100.0, max(0.0, res_pct))

        # Enforce monotonicity over wickets
        min_res = 100.0
        for w in range(wickets + 1):
            res_w = get_raw_resource(w, balls_remaining)
            if res_w < min_res:
                min_res = res_w
        return float(min_res)



    def calculate_revised_target(self, team1_runs, team1_overs_faced, team1_overs_scheduled=20.0,
                                 team1_wickets=10, team2_overs_scheduled=20.0, venue_avg=160):
        """
        Calculate fair revised target for Team 2.
        - If Team 2 has fewer resources: Target is scaled down proportionally.
        - If Team 2 has more resources: Target is increased using average run expectations.
        """
        # Convert overs to balls
        t1_balls_faced = int(team1_overs_faced * 6)
        t1_balls_scheduled = int(team1_overs_scheduled * 6)
        t2_balls_scheduled = int(team2_overs_scheduled * 6)
        
        # Calculate Team 1 resource
        if t1_balls_faced < t1_balls_scheduled:
            # Interrupted innings: Resource used = Resource at start - Resource remaining
            t1_start_res = self.get_resource_percentage(0, t1_balls_scheduled, venue_avg)
            t1_rem_res = self.get_resource_percentage(team1_wickets, t1_balls_scheduled - t1_balls_faced, venue_avg)
            t1_resource = t1_start_res - t1_rem_res
        else:
            # Full scheduled innings
            t1_resource = self.get_resource_percentage(0, t1_balls_scheduled, venue_avg)
            
        # Calculate Team 2 resource
        t2_resource = self.get_resource_percentage(0, t2_balls_scheduled, venue_avg)
        
        # Apply DLS Resource adjustment logic
        if t2_resource < t1_resource:
            # Deficit resources: scale down runs
            revised_target = int(team1_runs * (t2_resource / t1_resource)) + 1
        else:
            # Excess resources: add extra runs based on excess resource
            excess_resource = t2_resource - t1_resource
            extra_runs = int(excess_resource * venue_avg / 100)
            revised_target = team1_runs + extra_runs + 1
            
        return revised_target, t1_resource, t2_resource

    def calculate_par_score(self, team1_runs, team1_overs_faced, team1_overs_scheduled=20.0,
                            team1_wickets=10, team2_overs_scheduled=20.0, team2_overs_faced=0.0,
                            team2_wickets=0, venue_avg=160):
        """
        Calculate Par Score for Team 2 during their chase.
        Useful to determine winner in case of abandonment, or as a reference.
        """
        t1_balls_faced = int(team1_overs_faced * 6)
        t1_balls_scheduled = int(team1_overs_scheduled * 6)
        t2_balls_scheduled = int(team2_overs_scheduled * 6)
        t2_balls_faced = int(team2_overs_faced * 6)
        
        # Team 1 resource
        if t1_balls_faced < t1_balls_scheduled:
            t1_start_res = self.get_resource_percentage(0, t1_balls_scheduled, venue_avg)
            t1_rem_res = self.get_resource_percentage(team1_wickets, t1_balls_scheduled - t1_balls_faced, venue_avg)
            t1_resource = t1_start_res - t1_rem_res
        else:
            t1_resource = self.get_resource_percentage(0, t1_balls_scheduled, venue_avg)
            
        # Team 2 resource used up to interruption
        t2_start_res = self.get_resource_percentage(0, t2_balls_scheduled, venue_avg)
        t2_rem_res = self.get_resource_percentage(team2_wickets, t2_balls_scheduled - t2_balls_faced, venue_avg)
        t2_resource_used = t2_start_res - t2_rem_res
        
        # Calculate par score
        if t2_resource_used < t1_resource:
            par_score = int(team1_runs * (t2_resource_used / t1_resource))
        else:
            excess_resource = t2_resource_used - t1_resource
            extra_runs = int(excess_resource * venue_avg / 100)
            par_score = team1_runs + extra_runs
            
        return par_score, t1_resource, t2_resource_used


def example_usage():
    """Test the improved ML resource target calculator"""
    calculator = ImprovedDLSReplacement(match_type='t20s')

    print("=" * 60)
    print("Example 1: Rain-Interrupted 2nd Innings (Before chase starts)")
    print("=" * 60)
    print("Scenario:")
    print(" - Team 1: 180/5 in 20.0 overs (completed)")
    print(" - Rain reduces Match to 15.0 overs before Team 2 starts")
    
    target, t1_res, t2_res = calculator.calculate_revised_target(
        team1_runs=180,
        team1_overs_faced=20.0,
        team1_overs_scheduled=20.0,
        team1_wickets=5,
        team2_overs_scheduled=15.0,
        venue_avg=160
    )
    
    print(f"\nResults:")
    print(f" - Team 1 Resource: {t1_res:.1f}%")
    print(f" - Team 2 Resource: {t2_res:.1f}%")
    print(f" - Revised Target: {target} runs in 15.0 overs")
    print(f" - Proportional target: {int(180 * 15/20)} runs")
    print(f" - Traditional DLS target: ~153 runs")

    print("\n" + "=" * 60)
    print("Example 2: Rain Interruption during 2nd Innings (In-progress chase)")
    print("=" * 60)
    print("Scenario:")
    print(" - Team 1: 175/7 in 20.0 overs")
    print(" - Team 2: Chasing, currently at 100/3 in 11.0 overs. Match is abandoned.")
    
    par, t1_res, t2_res_used = calculator.calculate_par_score(
        team1_runs=175,
        team1_overs_faced=20.0,
        team1_wickets=7,
        team2_overs_scheduled=20.0,
        team2_overs_faced=11.0,
        team2_wickets=3,
        venue_avg=160
    )
    
    print(f"\nResults:")
    print(f" - Team 1 Resource: {t1_res:.1f}%")
    print(f" - Team 2 Resource Used: {t2_res_used:.1f}%")
    print(f" - Par Score at 11.0 overs (3 wickets lost): {par} runs")
    print(f" - Team 2 score: 100 runs")
    status = "Team 2 wins" if 100 > par else ("Team 1 wins" if 100 < par else "Tie")
    print(f" - Verdict: {status} (by DLS alternative)")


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
            team1_overs = float(input("Team 1 overs faced: "))
            
            is_chase_interrupted = input("Was Team 2's chase interrupted in progress? (y/n): ").strip().lower()
            
            if is_chase_interrupted == 'y':
                team2_overs_sched = float(input("Team 2 originally scheduled overs: "))
                team2_overs_faced = float(input("Team 2 overs faced at interruption: "))
                team2_wickets = int(input("Team 2 wickets lost: "))
                
                par, t1_res, t2_res = calculator.calculate_par_score(
                    team1_runs=team1_runs,
                    team1_overs_faced=team1_overs,
                    team1_wickets=team1_wickets,
                    team2_overs_scheduled=team2_overs_sched,
                    team2_overs_faced=team2_overs_faced,
                    team2_wickets=team2_wickets
                )
                print(f"\nPar Score: {par} runs")
                print(f"Team 1 Resource: {t1_res:.1f}% | Team 2 Resource Used: {t2_res:.1f}%")
            else:
                team2_overs = float(input("Team 2 overs available: "))
                target, t1_res, t2_res = calculator.calculate_revised_target(
                    team1_runs=team1_runs,
                    team1_overs_faced=team1_overs,
                    team1_wickets=team1_wickets,
                    team2_overs_scheduled=team2_overs
                )
                print(f"\nRevised Target: {target} runs in {team2_overs:.1f} overs")
                print(f"Team 1 Resource: {t1_res:.1f}% | Team 2 Resource: {t2_res:.1f}%")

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