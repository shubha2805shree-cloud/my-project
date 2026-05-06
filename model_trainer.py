import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np

class RandomForestModel:
    """Random Forest model for SpaceX launch success prediction"""
    
    def __init__(self, model_path='models/spacex_rf_model.pkl'):
        self.model = None
        self.model_path = model_path
        self.metrics = {}
        
    def train(self, X, y, test_size=0.2, random_state=42):
        """Train Random Forest model"""
        print("\n=== Training Random Forest Model ===")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"✓ Data split: Train({X_train.shape[0]}), Test({X_test.shape[0]})")
        
        # Train model
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        print("✓ Model training complete")
        
        # Evaluate
        y_pred_train = self.model.predict(X_train)
        y_pred_test = self.model.predict(X_test)
        
        self.metrics = {
            'train_accuracy': accuracy_score(y_train, y_pred_train),
            'test_accuracy': accuracy_score(y_test, y_pred_test),
            'precision': precision_score(y_test, y_pred_test),
            'recall': recall_score(y_test, y_pred_test),
            'f1_score': f1_score(y_test, y_pred_test)
        }
        
        print(f"  Train Accuracy: {self.metrics['train_accuracy']:.4f}")
        print(f"  Test Accuracy: {self.metrics['test_accuracy']:.4f}")
        print(f"  Precision: {self.metrics['precision']:.4f}")
        print(f"  Recall: {self.metrics['recall']:.4f}")
        print(f"  F1-Score: {self.metrics['f1_score']:.4f}")
        
        # Feature importance
        self._print_feature_importance(X.columns)
        
        print("=== Training Complete ===\n")
        return self.model
    
    def _print_feature_importance(self, feature_names):
        """Print feature importance scores"""
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        print("\n  Feature Importance:")
        for i in range(len(feature_names)):
            print(f"{feature_names[indices[i]]}: {importances[indices[i]]:.4f}")
    
    def save_model(self):
        """Save trained model to disk"""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        with open(self.model_path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"✓ Model saved to {self.model_path}")
    
    def load_model(self):
        """Load trained model from disk"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        with open(self.model_path, 'rb') as f:
            self.model = pickle.load(f)
        print(f"✓ Model loaded from {self.model_path}")
        return self.model
    
    def predict(self, X):
        """Make predictions"""
        if self.model is None:
            self.load_model()
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        if self.model is None:
            self.load_model()
        return self.model.predict_proba(X)
    
    def get_metrics(self):
        """Return training metrics"""
        return self.metrics


class LandingPredictionModel(RandomForestModel):
    """
    Falcon 9 first-stage landing prediction model.
    Inherits all functionality from RandomForestModel.
    Saved separately so it doesn't overwrite the launch success model.
    """

    def __init__(self, model_path='models/spacex_landing_model.pkl'):
        super().__init__(model_path=model_path)

    def train(self, X, y, test_size=0.2, random_state=42):
        """Train landing-specific Random Forest model"""
        print("\n=== Training Falcon 9 Landing Prediction Model ===")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"✓ Data split: Train({X_train.shape[0]}), Test({X_test.shape[0]})")

        # Slightly tuned hyperparameters for landing classification
        self.model = RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight='balanced',   # handles class imbalance (early failures)
            random_state=random_state,
            n_jobs=-1
        )

        self.model.fit(X_train, y_train)
        print("✓ Landing model training complete")

        y_pred_train = self.model.predict(X_train)
        y_pred_test  = self.model.predict(X_test)

        self.metrics = {
            'train_accuracy': accuracy_score(y_train, y_pred_train),
            'test_accuracy':  accuracy_score(y_test,  y_pred_test),
            'precision':      precision_score(y_test, y_pred_test, zero_division=0),
            'recall':         recall_score(y_test,    y_pred_test, zero_division=0),
            'f1_score':       f1_score(y_test,        y_pred_test, zero_division=0),
        }

        print(f"  Train Accuracy : {self.metrics['train_accuracy']:.4f}")
        print(f"  Test  Accuracy : {self.metrics['test_accuracy']:.4f}")
        print(f"  Precision      : {self.metrics['precision']:.4f}")
        print(f"  Recall         : {self.metrics['recall']:.4f}")
        print(f"  F1-Score       : {self.metrics['f1_score']:.4f}")

        self._print_feature_importance(X.columns)
        print("=== Landing Model Training Complete ===\n")
        return self.model