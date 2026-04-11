import scikit-learn
import xgboost as xgb

class FeatureRouter:
    def __init__(self):
        self.model = xgb.XGBClassifier()
    
    def train(self,train_dataset,labels):
        self.model.fit(train_dataset, labels)
        self.model.save_model("query_routing/feature_router_model.json")
    
    def classifier(self):
        model = self.model
        return model.load_model("query_routing/feature_router_model.json")