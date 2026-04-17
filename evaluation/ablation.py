import os
import sys
import xgboost as xgb
import matplotlib.pyplot as plt
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from routing.feature_router import feature_router

class feature_importance:
    def __init__(self):
        self.router = feature_router().classifier()
    
    def compute_importance(self, importance_type="gain"):
        booster = self.router.get_booster()
        scores = booster.get_score(importance_type=importance_type)
        return scores
    
    def new_dataset(queries_df,dict_scores):
        worst_feature = min(dict_scores, key=dict_scores.get)
        new_df = queries_df.drop(columns=[worst_feature])
        return new_df
    