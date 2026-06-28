import unittest
from dls_replacement import ImprovedDLSReplacement

class TestDLSLogic(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        cls.dls = ImprovedDLSReplacement(match_type='t20s')
        
    def test_monotonic_balls(self):
        """Test that resources decrease monotonically as balls remaining decreases"""
        # For 0 wickets lost
        prev_res = 100.0
        for balls_rem in [120, 100, 90, 60, 30, 12, 0]:
            res = self.dls.get_resource_percentage(wickets=0, balls_remaining=balls_rem)
            self.assertTrue(res <= prev_res, f"Resource increased from {prev_res} to {res} when balls remaining decreased!")
            prev_res = res
            
    def test_monotonic_wickets(self):
        """Test that resources decrease monotonically as wickets lost increases"""
        # For 90 balls remaining
        prev_res = 100.0
        for wickets in [0, 1, 2, 3, 5, 8, 9, 10]:
            res = self.dls.get_resource_percentage(wickets=wickets, balls_remaining=90)
            self.assertTrue(res <= prev_res, f"Resource increased from {prev_res} to {res} when wickets lost increased to {wickets}!")
            prev_res = res
            
    def test_baseline_and_zero(self):
        """Test that resource at 120 balls remaining (0 wickets) is 100% and at 0 balls remaining is 0%"""
        res_start = self.dls.get_resource_percentage(wickets=0, balls_remaining=120)
        res_end = self.dls.get_resource_percentage(wickets=0, balls_remaining=0)
        
        self.assertAlmostEqual(res_start, 100.0, places=1)
        self.assertAlmostEqual(res_end, 0.0, places=1)
        
    def test_target_scaling(self):
        """Test that revised target decreases as Team 2 overs scheduled decreases"""
        # Team 1 scores 180 in 20 overs
        target_20, _, _ = self.dls.calculate_revised_target(180, 20.0, 20.0, 5, 20.0)
        target_15, _, _ = self.dls.calculate_revised_target(180, 20.0, 20.0, 5, 15.0)
        target_10, _, _ = self.dls.calculate_revised_target(180, 20.0, 20.0, 5, 10.0)
        target_5, _, _ = self.dls.calculate_revised_target(180, 20.0, 20.0, 5, 5.0)
        
        self.assertTrue(target_15 < target_20)
        self.assertTrue(target_10 < target_15)
        self.assertTrue(target_5 < target_10)
        
        print(f"Targets at 20, 15, 10, 5 overs: {target_20}, {target_15}, {target_10}, {target_5}")

if __name__ == '__main__':
    unittest.main()
