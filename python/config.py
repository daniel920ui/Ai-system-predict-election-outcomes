"""
Configuration File for IoT Election Prediction System
=====================================================
This file contains all configuration settings for the project.
Update the Firebase credentials and other settings here.

Author: AI Assistant
For: Final Year Project
"""

# ==================== FIREBASE CONFIGURATION ====================
# Firebase Project Settings - UPDATE THESE WITH YOUR CREDENTIALS
FIREBASE_CONFIG = {
    # Your Firebase project ID
    "project_id": "your-project-id-here",
    
    # Firebase Web API Key
    "api_key": "your-api-key-here",
    
    # User email and password for authentication
    "user_email": "your-email@example.com",
    "user_password": "your-password-here",
    
    # Storage bucket (optional)
    "storage_bucket": "your-project-id.appspot.com"
}

# Firebase Firestore Collection Names
FIRESTORE_COLLECTIONS = {
    "votes": "votes",
    "sentiment": "sentiment",
    "predictions": "predictions",
    "history": "history"
}

# ==================== ML MODEL CONFIGURATION ====================
ML_CONFIG = {
    # Model type: "random_forest" or "logistic_regression"
    "model_type": "random_forest",
    
    # Number of trees in Random Forest (if using Random Forest)
    "n_estimators": 100,
    
    # Test set size (percentage as decimal)
    "test_size": 0.2,
    
    # Random state for reproducibility
    "random_state": 42
}

# ==================== SENTIMENT SIMULATION CONFIGURATION ====================
SENTIMENT_CONFIG = {
    # Minimum sentiment score (0-1)
    "min_score": 0.0,
    
    # Maximum sentiment score (0-1)
    "max_score": 1.0,
    
    # Update interval in seconds
    "update_interval": 30,
    
    # Party A sentiment weight (how much to favor Party A)
    # Values > 0.5 favor Party A, < 0.5 favor Party B
    "party_a_bias": 0.5
}

# ==================== DASHBOARD CONFIGURATION ====================
DASHBOARD_CONFIG = {
    # Streamlit page title
    "page_title": "Election Prediction Dashboard",
    
    # Page icon
    "page_icon": "📊",
    
    # Layout: "wide" or "centered"
    "layout": "wide",
    
    # Auto-refresh interval in seconds
    "refresh_interval": 5,
    
    # Chart colors
    "party_a_color": "#1f77b4",  # Blue
    "party_b_color": "#ff7f0e"   # Orange
}

# ==================== PARTY CONFIGURATION ====================
PARTIES = {
    "party_a": {
        "name": "National Democratic Party",
        "short_name": "NDP",
        "color": "#1f77b4"
    },
    "party_b": {
        "name": "People's Republican Party",
        "short_name": "PRP",
        "color": "#ff7f0e"
    }
}

# ==================== SIMULATION DATA CONFIGURATION ====================
# Generate synthetic historical data for model training
HISTORICAL_DATA_CONFIG = {
    # Number of historical records to generate
    "n_records": 1000,
    
    # Vote count range
    "min_votes": 100,
    "max_votes": 100000,
    
    # Sentiment range
    "sentiment_min": 0.0,
    "sentiment_max": 1.0
}

# ==================== THRESHOLD CONFIGURATION ====================
# Minimum votes required for prediction
MIN_VOTES_FOR_PREDICTION = 10

# Confidence threshold for displaying prediction
CONFIDENCE_THRESHOLD = 0.6
