#!/usr/bin/env python
"""
Training script for SpaceX Launch Success Prediction Model
Trains a Random Forest classifier on the SpaceX launch dataset
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.data_preprocessor import DataPreprocessor
from utils.model_trainer import RandomForestModel

def main():
    try:
        print("\n" + "="*60)
        print("🚀 SpaceX Launch Success Prediction - Model Training")
        print("="*60)
        
        # Step 1: Load and preprocess data
        print("\n[Step 1/3] Loading and preprocessing data...")
        preprocessor = DataPreprocessor('data/spacex_launches.csv')
        X, y, df = preprocessor.preprocess()
        
        # Step 2: Train model
        print("\n[Step 2/3] Training Random Forest model...")
        model = RandomForestModel('models/spacex_rf_model.pkl')
        model.train(X, y)
        
        # Step 3: Save model
        print("\n[Step 3/3] Saving trained model...")
        model.save_model()
        
        print("\n" + "="*60)
        print("✅ Training completed successfully!")
        print("="*60)
        print("\nModel is ready for predictions. Start the Flask app with:")
        print("  python app.py")
        print("\nThen visit: http://127.0.0.1:5000")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        sys.exit(1)

if __name__ == '__main__':
    main()
