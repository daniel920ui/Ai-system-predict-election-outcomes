"""
Model Training Module
=====================
This module handles machine learning model training for election prediction.
It supports Random Forest and Logistic Regression algorithms.

Author: AI Assistant
For: Final Year Project - IoT-Integrated AI System for Real-Time Election Outcome Prediction
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional, Any
import pickle
import os

# ML Libraries
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.metrics import precision_score, recall_score, f1_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not installed. Install with: pip install scikit-learn")

# Import our preprocessing modules
from data_preprocessing import (
    generate_historical_data, 
    split_data, 
    normalize_features,
    preprocess_real_time_data,
    clean_data,
    get_feature_importance
)
from config import ML_CONFIG


class ElectionModel:
    """
    Election Prediction Model
    ========================
    A class that handles training and inference for election outcome prediction.
    Supports Random Forest and Logistic Regression algorithms.
    """
    
    def __init__(self, model_type: Optional[str] = None):
        """
        Initialize Election Model
        
        Args:
            model_type: Type of model - "random_forest" or "logistic_regression"
        """
        self.model_type = model_type or ML_CONFIG['model_type']
        self.model = None
        self.feature_names = [
            'vote_count', 'sentiment_score', 'vote_normalized',
            'sentiment_category', 'sentiment_vote_interaction'
        ]
        self.is_trained = False
        self.training_history = {}
        
        # Initialize the model
        self._initialize_model()
    
    def _initialize_model(self):
        """
        Initialize the ML Model
        =======================
        Creates the model instance based on configured type.
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for model training")
        
        if self.model_type == "random_forest":
            self.model = RandomForestClassifier(
                n_estimators=ML_CONFIG['n_estimators'],
                random_state=ML_CONFIG['random_state'],
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2
            )
            print("Initialized Random Forest Classifier")
            
        elif self.model_type == "logistic_regression":
            self.model = LogisticRegression(
                random_state=ML_CONFIG['random_state'],
                max_iter=1000,
                C=1.0
            )
            print("Initialized Logistic Regression")
            
        else:
            # Default to Random Forest
            self.model = RandomForestClassifier(
                n_estimators=ML_CONFIG['n_estimators'],
                random_state=ML_CONFIG['random_state']
            )
            print("Initialized Default Random Forest Classifier")
    
    def train(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_test: pd.DataFrame = None,
        y_test: pd.Series = None
    ) -> Dict[str, Any]:
        """
        Train the Model
        ===============
        Trains the ML model on the provided data.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features (optional)
            y_test: Test labels (optional)
            
        Returns:
            Dict: Training metrics and results
        """
        if not SKLEARN_AVAILABLE:
            return {"error": "scikit-learn not available"}
        
        print(f"\n{'='*50}")
        print(f"Training {self.model_type.replace('_', ' ').title()} Model")
        print(f"{'='*50}")
        
        # Train the model
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Store training metrics
        results = {
            'model_type': self.model_type,
            'n_samples_train': len(X_train),
            'features': self.feature_names
        }
        
        # Calculate training accuracy
        train_pred = self.model.predict(X_train)
        train_accuracy = accuracy_score(y_train, train_pred)
        results['train_accuracy'] = train_accuracy
        print(f"Training Accuracy: {train_accuracy:.4f}")
        
        # If test data provided, evaluate on test set
        if X_test is not None and y_test is not None:
            test_pred = self.model.predict(X_test)
            test_accuracy = accuracy_score(y_test, test_pred)
            results['test_accuracy'] = test_accuracy
            results['test_predictions'] = test_pred.tolist()
            
            print(f"Test Accuracy: {test_accuracy:.4f}")
            
            # Additional metrics
            results['precision'] = precision_score(y_test, test_pred, average='weighted')
            results['recall'] = recall_score(y_test, test_pred, average='weighted')
            results['f1_score'] = f1_score(y_test, test_pred, average='weighted')
            
            print(f"Precision: {results['precision']:.4f}")
            print(f"Recall: {results['recall']:.4f}")
            print(f"F1-Score: {results['f1_score']:.4f}")
            
            # Confusion matrix
            cm = confusion_matrix(y_test, test_pred)
            results['confusion_matrix'] = cm.tolist()
            print(f"\nConfusion Matrix:")
            print(cm)
        
        # Get feature importance (for Random Forest)
        if self.model_type == "random_forest":
            importances = self.model.feature_importances_
            results['feature_importance'] = get_feature_importance(self.feature_names, importances)
            
            print(f"\nFeature Importance:")
            for item in results['feature_importance']:
                print(f"  {item['feature']}: {item['importance']:.4f}")
        
        self.training_history = results
        print(f"\n{'='*50}")
        print("Training Complete!")
        print(f"{'='*50}\n")
        
        return results
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make Predictions
        ================
        Predicts election outcomes for new data.
        
        Args:
            X: Features for prediction
            
        Returns:
            np.ndarray: Predicted class labels
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get Prediction Probabilities
        ============================
        Returns probability estimates for each class.
        
        Args:
            X: Features for prediction
            
        Returns:
            np.ndarray: Probability estimates [P(Party B), P(Party A)]
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict_proba(X)
    
    def predict_with_confidence(
        self, 
        vote_count: int, 
        sentiment_score: float
    ) -> Dict[str, Any]:
        """
        Predict with Full Details
        ==========================
        Makes a prediction with all relevant details including confidence.
        
        Args:
            vote_count: Current vote count
            sentiment_score: Current sentiment score (0-1)
            
        Returns:
            Dict: Prediction results with probability and confidence
        """
        # Preprocess the input data
        X = preprocess_real_time_data(vote_count, sentiment_score)
        X = X[self.feature_names]
        
        # Make prediction
        prediction = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]
        
        # Get party names
        party_b_prob = probabilities[0]
        party_a_prob = probabilities[1]
        
        # Determine winner
        winner = "Party A" if prediction == 1 else "Party B"
        confidence = max(party_a_prob, party_b_prob)
        
        return {
            'prediction': winner,
            'prediction_code': int(prediction),
            'party_a_probability': float(party_a_prob),
            'party_b_probability': float(party_b_prob),
            'confidence': float(confidence),
            'vote_count': vote_count,
            'sentiment_score': sentiment_score
        }
    
    def save_model(self, filepath: str):
        """
        Save Model to File
        ==================
        Saves the trained model to a pickle file.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save model
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'model_type': self.model_type,
                'feature_names': self.feature_names,
                'is_trained': self.is_trained,
                'training_history': self.training_history
            }, f)
        
        print(f"Model saved to: {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load Model from File
        ====================
        Loads a trained model from a pickle file.
        
        Args:
            filepath: Path to the saved model
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.model = data['model']
        self.model_type = data['model_type']
        self.feature_names = data['feature_names']
        self.is_trained = data['is_trained']
        self.training_history = data.get('training_history', {})
        
        print(f"Model loaded from: {filepath}")


def train_model(
    n_samples: int = 1000,
    model_type: str = "random_forest",
    test_size: float = 0.2
) -> Tuple[ElectionModel, Dict]:
    """
    Train Election Prediction Model
    ===============================
    Complete pipeline to train the election prediction model.
    
    Args:
        n_samples: Number of historical samples to generate
        model_type: Type of model to train
        test_size: Proportion of data for testing
        
    Returns:
        Tuple: (trained_model, training_results)
    """
    print("\n" + "="*60)
    print("ELECTION PREDICTION MODEL TRAINING")
    print("="*60 + "\n")
    
    # Step 1: Generate historical data
    print("Step 1: Generating historical election data...")
    df = generate_historical_data(n_samples)
    
    # Step 2: Clean data
    print("\nStep 2: Cleaning data...")
    df = clean_data(df)
    
    # Step 3: Split data
    print("\nStep 3: Splitting into train/test sets...")
    X_train, X_test, y_train, y_test = split_data(df, test_size=test_size)
    
    # Step 4: Normalize features
    print("\nStep 4: Normalizing features...")
    X_train_scaled, X_test_scaled, _, _ = normalize_features(X_train, X_test)
    
    # Step 5: Initialize and train model
    print(f"\nStep 5: Training {model_type} model...")
    model = ElectionModel(model_type)
    results = model.train(X_train_scaled, y_train, X_test_scaled, y_test)
    
    # Save the trained model
    model.save_model("models/election_model.pkl")
    
    return model, results


# ==================== DEMO FUNCTION ====================
def demo_model_training():
    """
    Demonstrate Model Training
    ============================
    Shows how to train and use the election prediction model.
    """
    print("\n" + "="*60)
    print("MODEL TRAINING DEMONSTRATION")
    print("="*60 + "\n")
    
    # Train the model
    model, results = train_model(n_samples=500, model_type="random_forest")
    
    # Test prediction
    print("\n" + "="*60)
    print("TESTING PREDICTION")
    print("="*60)
    
    # Make a test prediction
    test_prediction = model.predict_with_confidence(
        vote_count=500,
        sentiment_score=0.65
    )
    
    print(f"\nInput: vote_count=500, sentiment=0.65")
    print(f"Prediction: {test_prediction['prediction']}")
    print(f"Confidence: {test_prediction['confidence']:.2%}")
    print(f"Party A Probability: {test_prediction['party_a_probability']:.2%}")
    print(f"Party B Probability: {test_prediction['party_b_probability']:.2%}")
    
    print("\n" + "="*60)
    print("Demo Complete!")
    print("="*60)


if __name__ == "__main__":
    demo_model_training()
