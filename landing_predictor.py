import numpy as np
import pandas as pd

# ✅ FIXED IMPORTS
from .data_preprocessor import DataPreprocessor
from .model_trainer import RandomForestModel  # ← IMPORTANT (your file name)

# ---------------------------------------------------------------------------
# Confidence levels
# ---------------------------------------------------------------------------
_CONFIDENCE_LEVELS = [
    (0.85, 'Very High'),
    (0.70, 'High'),
    (0.55, 'Moderate'),
    (0.00, 'Low'),
]

def _confidence_label(prob: float) -> str:
    for threshold, label in _CONFIDENCE_LEVELS:
        if prob >= threshold:
            return label
    return 'Low'


class LandingPredictor:

    def __init__(self,
                 data_path='data/spacex_launches.csv',
                 model_path='models/spacex_rf_model.pkl'):

        self.preprocessor = DataPreprocessor(data_path)
        self.model = RandomForestModel(model_path)
        self._trained = False

    # ---------------------------
    # TRAIN
    # ---------------------------
    def train(self):
        X, y, _ = self.preprocessor.preprocess()
        self.model.train(X, y)
        self.model.save_model()
        self._trained = True
        return self.model.get_metrics()

    def load(self):
        self.model.load_model()
        self._trained = True

    # ---------------------------
    # PREDICT
    # ---------------------------
    def predict(self,
                payload_kg,
                booster_flights,
                reused,
                launch_site,
                orbit,
                booster='v1.0'):

        if not self._trained:
            raise RuntimeError("Train or load model first")

        # Encode
        site = self.preprocessor.label_encoders['Launch_Site'].transform([launch_site])[0]
        orb  = self.preprocessor.label_encoders['Orbit'].transform([orbit])[0]

        import numpy as np
        X = np.array([[payload_kg, booster_flights, reused, site, orb]])

        pred = self.model.predict(X)[0]
        prob = self.model.predict_proba(X)[0]

        return {
            "landed": bool(pred),
            "landing_probability": float(prob[1]),
            "confidence": _confidence_label(prob[1])
        }