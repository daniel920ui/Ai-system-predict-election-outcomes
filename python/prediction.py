"""
Prediction Module
=================
This module handles real-time predictions using the trained ML model.
It provides functions for making predictions and managing the prediction pipeline.

Author: AI Assistant
For: Final Year Project - IoT-Integrated AI System for Real-Time Election Outcome Prediction
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Any
import os
import pickle

# Import our modules
from model_training import ElectionModel, train_model
from data_preprocessing import preprocess_real_time_data, normalize_features
from firebase_client import FirebaseClient, get_vote_count
from sentiment_simulator import get_current_sentiment
from config import PARTIES, MIN_VOTES_FOR_PREDICTION, CONFIDENCE_THRESHOLD


class ElectionPredictor:
    """
    Election Outcome Predictor
    ==========================
    Main class for making real-time election predictions.
    Combines vote data, sentiment analysis, and ML model.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize Election Predictor
        
        Args:
            model_path: Path to saved model (optional)
        """
        self.model = None
        self.model_path = model_path or "models/election_model.pkl"
        self.is_ready = False
        
        # Try to load existing model
        self._load_or_train_model()
    
    def _load_or_train_model(self):
        """
        Load Existing Model or Train New One
        =====================================
        """
        # Check if model file exists
        if os.path.exists(self.model_path):
            try:
                print("Loading existing model...")
                self.model = ElectionModel()
                self.model.load_model(self.model_path)
                self.is_ready = True
                print("Model loaded successfully!")
            except Exception as e:
                print(f"Error loading model: {e}")
                print("Training new model...")
                self._train_new_model()
        else:
            print("No existing model found. Training new model...")
            self._train_new_model()
    
    def _train_new_model(self):
        """
        Train a New Model
        =================
        """
        try:
            # Train new model
            self.model, _ = train_model(
                n_samples=1000,
                model_type="random_forest"
            )
            self.is_ready = True
            
            # Save the model
            os.makedirs("models", exist_ok=True)
            self.model.save_model(self.model_path)
            
        except Exception as e:
            print(f"Error training model: {e}")
            self.is_ready = False
    
    def predict_from_firebase(self) -> Dict[str, Any]:
        """
        Predict from Firebase Data
        ==========================
        Gets real-time data from Firebase and makes a prediction.
        
        Returns:
            Dict: Prediction results
        """
        # Get vote count from Firebase
        vote_count = get_vote_count()
        
        # Get sentiment score
        sentiment_score = get_current_sentiment()
        
        # Make prediction
        return self.predict(vote_count, sentiment_score)
    
    def predict(
        self, 
        vote_count: int, 
        sentiment_score: float
    ) -> Dict[str, Any]:
        """
        Make Election Prediction
        =======================
        Predicts the winning party based on vote count and sentiment.
        
        Args:
            vote_count: Current vote count
            sentiment_score: Current sentiment score (0-1)
            
        Returns:
            Dict: Complete prediction results
        """
        if not self.is_ready:
            return {
                'error': 'Model not ready',
                'message': 'Please train the model first'
            }
        
        # Check minimum votes requirement
        if vote_count < MIN_VOTES_FOR_PREDICTION:
            return {
                'status': 'insufficient_data',
                'vote_count': vote_count,
                'minimum_required': MIN_VOTES_FOR_PREDICTION,
                'message': f'Need at least {MIN_VOTES_FOR_PREDICTION} votes for prediction',
                'sentiment_score': sentiment_score
            }
        
        # Get prediction from model
        prediction = self.model.predict_with_confidence(
            vote_count=vote_count,
            sentiment_score=sentiment_score
        )
        
        # Add additional information
        prediction['status'] = 'success'
        prediction['party_a_name'] = PARTIES['party_a']['name']
        prediction['party_b_name'] = PARTIES['party_b']['name']
        prediction['party_a_color'] = PARTIES['party_a']['color']
        prediction['party_b_color'] = PARTIES['party_b']['color']
        
        # Determine if prediction is confident enough
        prediction['is_confident'] = prediction['confidence'] >= CONFIDENCE_THRESHOLD
        
        # Format probabilities as percentages
        prediction['party_a_percentage'] = f"{prediction['party_a_probability']*100:.1f}%"
        prediction['party_b_percentage'] = f"{prediction['party_b_probability']*100:.1f}%"
        prediction['confidence_percentage'] = f"{prediction['confidence']*100:.1f}%"
        
        return prediction
    
    def get_prediction_summary(self, prediction: Dict) -> str:
        """
        Get Prediction Summary Text
        ===========================
        Creates a human-readable summary of the prediction.
        
        Args:
            prediction: Prediction dictionary
            
        Returns:
            str: Formatted summary
        """
        if 'error' in prediction:
            return f"Error: {prediction['message']}"
        
        if prediction.get('status') == 'insufficient_data':
            return (
                f"Insufficient Data: {prediction['vote_count']}/{prediction['minimum_required']} votes. "
                f"Need more votes for prediction."
            )
        
        winner = prediction['prediction']
        confidence = prediction['confidence_percentage']
        party_a_prob = prediction['party_a_percentage']
        party_b_prob = prediction['party_b_percentage']
        
        summary = f"""
Election Prediction Summary:
----------------------------
🏆 Predicted Winner: {winner}
📊 Confidence: {confidence}
🔵 {PARTIES['party_a']['name']}: {party_a_prob}
🟠 {PARTIES['party_b']['name']}: {party_b_prob}
📈 Votes Cast: {prediction['vote_count']}
💭 Current Sentiment: {prediction['sentiment_score']:.2f}
"""
        
        return summary.strip()
    
    def retrain_model(self, n_samples: int = 1000):
        """
        Retrain the Model
        =================
        Retrains the model with new data.
        
        Args:
            n_samples: Number of samples for training
        """
        print("Retraining model...")
        self._train_new_model()
        print("Model retrained successfully!")


def make_quick_prediction(vote_count: int, sentiment: float) -> Dict:
    """
    Quick Prediction Function
    ========================
    Simple function to make a prediction without class instantiation.
    
    Args:
        vote_count: Current vote count
        sentiment: Sentiment score (0-1)
        
    Returns:
        Dict: Prediction results
    """
    predictor = ElectionPredictor()
    return predictor.predict(vote_count, sentiment)


def get_live_prediction() -> Dict:
    """
    Get Live Prediction
    ==================
    Gets prediction using real-time data from Firebase.
    
    Returns:
        Dict: Live prediction results
    """
    predictor = ElectionPredictor()
    return predictor.predict_from_firebase()


# ==================== DEMO FUNCTION ====================
def demo_prediction():
    """
    Demonstrate Prediction
    ======================
    Shows how to use the prediction functions.
    """
    print("\n" + "="*60)
    print("ELECTION PREDICTION DEMO")
    print("="*60 + "\n")
    
    # Create predictor
    predictor = ElectionPredictor()
    
    # Test predictions with different vote counts
    test_cases = [
        (100, 0.55),   # Low votes, slight Party A sentiment
        (500, 0.65),   # Medium votes, Party A sentiment
        (1000, 0.45),  # High votes, Party B sentiment
        (2000, 0.70),  # Very high votes, strong Party A
    ]
    
    print("Testing various scenarios:\n")
    
    for votes, sentiment in test_cases:
        result = predictor.predict(votes, sentiment)
        print(predictor.get_prediction_summary(result))
        print("-" * 40)
    
    # Test with simulated Firebase data
    print("\n" + "="*60)
    print("Testing with live Firebase data (simulated):")
    print("="*60)
    
    live_result = predictor.predict_from_firebase()
    print(predictor.get_prediction_summary(live_result))
    
    print("\n" + "="*60)
    print("Demo Complete!")
    print("="*60)


if __name__ == "__main__":
    demo_prediction()
