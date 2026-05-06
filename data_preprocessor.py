import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os

class DataPreprocessor:
    """Preprocesses SpaceX launch data for Random Forest training"""
    
    def __init__(self, data_path='data/spacex_launches.csv'):
        self.data_path = data_path
        self.df = None
        self.label_encoders = {}
        self.categorical_columns = ['Booster', 'Launch_Site', 'Orbit']
        
    def load_data(self):
        """Load the CSV file"""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset not found at {self.data_path}")
        self.df = pd.read_csv(self.data_path)
        print(f"✓ Dataset loaded: {len(self.df)} rows, {len(self.df.columns)} columns")
        return self.df
    
    def clean_data(self):
        """Clean data: remove missing values, handle outliers"""
        initial_rows = len(self.df)
        
        # Remove rows with missing values
        self.df = self.df.dropna()
        
        print(f"✓ Data cleaned: Removed {initial_rows - len(self.df)} rows with missing values")
        return self.df
    
    def encode_categorical(self):
        """Encode categorical variables using LabelEncoder"""
        for col in self.categorical_columns:
            if col in self.df.columns:
                le = LabelEncoder()
                self.df[col + '_encoded'] = le.fit_transform(self.df[col])
                self.label_encoders[col] = le
                print(f"✓ Encoded '{col}': {len(le.classes_)} unique values")
        return self.df
    
    def prepare_features(self):
        """Prepare features and target for model training"""
        # Features: Payload, Booster_Flights, Reused, Launch_Site_encoded, Orbit_encoded
        feature_columns = ['Payload_kg', 'Booster_Flights', 'Reused', 
                          'Launch_Site_encoded', 'Orbit_encoded']
        
        # Target: Outcome (0 = failed, 1 = success)
        X = self.df[feature_columns]
        y = self.df['Outcome']
        
        print(f"✓ Features prepared: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"  Target distribution - Success: {(y==1).sum()}, Failure: {(y==0).sum()}")
        
        return X, y
    
    def prepare_landing_features(self):
        """
        Prepare features and target specifically for Falcon 9 landing prediction.
        Landing success is determined by the Outcome column (booster landing = mission success proxy).
        Features used: Payload_kg, Booster_Flights, Reused, Launch_Site_encoded, Orbit_encoded, Booster_encoded
        """
        feature_columns = ['Payload_kg', 'Booster_Flights', 'Reused',
                           'Launch_Site_encoded', 'Orbit_encoded', 'Booster_encoded']

        available = [col for col in feature_columns if col in self.df.columns]
        X = self.df[available]
        y = self.df['Outcome']  # 1 = landing success, 0 = landing failure

        print(f"✓ Landing features prepared: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"  Landing distribution - Landed: {(y==1).sum()}, Failed: {(y==0).sum()}")

        return X, y

    def encode_single_input(self, launch_site: str, orbit: str, booster: str = 'Block 5'):
        """
        Encode a single prediction input using fitted label encoders.
        Returns encoded integer values for launch_site, orbit, and booster.
        Falls back to 0 if unseen label is encountered.
        """
        def safe_encode(encoder, value):
            classes = list(encoder.classes_)
            if value in classes:
                return encoder.transform([value])[0]
            # Closest match fallback
            return 0

        site_enc = safe_encode(self.label_encoders['Launch_Site'], launch_site) \
                   if 'Launch_Site' in self.label_encoders else 0
        orbit_enc = safe_encode(self.label_encoders['Orbit'], orbit) \
                    if 'Orbit' in self.label_encoders else 0
        booster_enc = safe_encode(self.label_encoders['Booster'], booster) \
                      if 'Booster' in self.label_encoders else 0

        return site_enc, orbit_enc, booster_enc

    def get_label_encoder_classes(self, column: str):
        """Return list of known classes for a given categorical column."""
        if column in self.label_encoders:
            return list(self.label_encoders[column].classes_)
        return []

    def preprocess(self):
        """Run full preprocessing pipeline"""
        print("\n=== Starting Data Preprocessing ===")
        self.load_data()
        self.clean_data()
        self.encode_categorical()
        X, y = self.prepare_features()
        print("=== Preprocessing Complete ===\n")
        return X, y, self.df