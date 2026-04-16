import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from routing.feature_router import feature_router

class feature_importance:
    def __init__(self):
        self.router = feature_router().classifier()
    
    def compute_importance(self, importance_type="gain"):
        booster = self.router.get_booster()
        xgb.plot_importance(booster, importance_type=importance_type)
        plt.show()