"""
Election Prediction System Python Package
========================================
This package contains all the Python modules for the IoT-integrated
AI system for real-time election outcome prediction.

Modules:
- config: Configuration settings
- firebase_client: Firebase Firestore client
- data_preprocessing: Data preprocessing utilities
- model_training: ML model training
- prediction: Model inference and prediction
- sentiment_simulator: Voter sentiment simulation
- dashboard: Streamlit dashboard
- main: Main entry point

Author: AI Assistant
For: Final Year Project
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"

from .config import *
from .prediction import ElectionPredictor, make_quick_prediction, get_live_prediction
from .sentiment_simulator import get_current_sentiment, get_sentiment_info
from .firebase_client import FirebaseClient, get_vote_count
from .model_training import train_model
from .data_preprocessing import generate_historical_data
