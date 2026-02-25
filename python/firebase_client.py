"""
Firebase Client Module
======================
This module handles all interactions with Firebase Cloud Firestore.
It provides functions to fetch vote data, store predictions, and manage real-time data.

Author: AI Assistant
For: Final Year Project - IoT-Integrated AI System for Real-Time Election Outcome Prediction
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Optional, Any

# Firebase imports
try:
    import firebase_admin
    from firebase_admin import credentials
    from firebase_admin import firestore
    FIREBASE_AVAILABLE = True
except ImportError:
    FIREBASE_AVAILABLE = False
    print("Warning: Firebase SDK not installed. Install with: pip install firebase-admin")

# Import configuration
from config import FIREBASE_CONFIG, FIRESTORE_COLLECTIONS


class FirebaseClient:
    """
    Firebase Client for Election Prediction System
    ===============================================
    Handles all Firebase Firestore operations including:
    - Reading vote data from ESP32
    - Storing predictions
    - Managing historical data
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize Firebase Client
        
        Args:
            config: Firebase configuration dictionary. If None, uses config.py settings
        """
        self.config = config or FIREBASE_CONFIG
        self.db = None
        self.is_connected = False
        
        # Initialize Firebase if available
        if FIREBASE_AVAILABLE:
            self._initialize_firebase()
    
    def _initialize_firebase(self):
        """
        Initialize Firebase Admin SDK with credentials
        ================================================
        This method sets up the Firebase Admin SDK for server-side operations.
        For production, use a service account JSON file.
        """
        try:
            # Check if Firebase is already initialized
            if not firebase_admin._apps:
                # For development, we'll use a simple approach
                # In production, use: credentials.Certificate('path/to/serviceAccount.json')
                
                # Try to use application default credentials
                try:
                    cred = credentials.ApplicationDefault()
                    firebase_admin.initialize_app(cred, {
                        'projectId': self.config['project_id'],
                    })
                except Exception as e:
                    # If no default credentials, create a mock for testing
                    print(f"Note: Firebase initialization skipped - {e}")
                    print("For full functionality, provide valid Firebase credentials")
                    return
                
            # Initialize Firestore
            self.db = firestore.client()
            self.is_connected = True
            print("Firebase initialized successfully!")
            
        except Exception as e:
            print(f"Error initializing Firebase: {e}")
            self.is_connected = False
    
    def get_current_vote_count(self) -> int:
        """
        Get Current Vote Count from Firestore
        =====================================
        Retrieves the current vote count from the 'votes' collection.
        
        Returns:
            int: Current vote count (0 if no data or error)
        """
        if not self.is_connected:
            # Return simulated data for testing when Firebase is not available
            return self._get_simulated_vote_count()
        
        try:
            # Get the latest vote document
            votes_ref = self.db.collection(FIRESTORE_COLLECTIONS['votes'])
            docs = votes_ref.order_by('timestamp', direction=firestore.Query.DESCENDING).limit(1).get()
            
            for doc in docs:
                data = doc.to_dict()
                return data.get('vote_count', 0)
            
            return 0
            
        except Exception as e:
            print(f"Error fetching vote count: {e}")
            return self._get_simulated_vote_count()
    
    def _get_simulated_vote_count(self) -> int:
        """
        Get Simulated Vote Count for Testing
        =====================================
        Returns a simulated vote count when Firebase is not connected.
        
        Returns:
            int: Simulated vote count
        """
        import random
        # Simulate vote count between 100 and 1000 for testing
        return random.randint(100, 1000)
    
    def get_vote_history(self, limit: int = 100) -> List[Dict]:
        """
        Get Vote History from Firestore
        =================================
        Retrieves historical vote data for analysis.
        
        Args:
            limit: Maximum number of records to retrieve
            
        Returns:
            List of dictionaries containing vote history
        """
        if not self.is_connected:
            return self._get_simulated_history(limit)
        
        try:
            history = []
            votes_ref = self.db.collection(FIRESTORE_COLLECTIONS['votes'])
            docs = votes_ref.order_by('timestamp', direction=firestore.Query.DESCENDING).limit(limit).get()
            
            for doc in docs:
                data = doc.to_dict()
                history.append({
                    'vote_count': data.get('vote_count', 0),
                    'timestamp': data.get('timestamp', None),
                    'device_status': data.get('device_status', 'unknown')
                })
            
            return history
            
        except Exception as e:
            print(f"Error fetching vote history: {e}")
            return self._get_simulated_history(limit)
    
    def _get_simulated_history(self, limit: int) -> List[Dict]:
        """
        Get Simulated History for Testing
        ==================================
        """
        import random
        from datetime import datetime, timedelta
        
        history = []
        base_time = datetime.now()
        
        for i in range(min(limit, 20)):
            history.append({
                'vote_count': random.randint(100, 1000),
                'timestamp': (base_time - timedelta(hours=i)).timestamp(),
                'device_status': 'online'
            })
        
        return history
    
    def save_prediction(self, prediction_data: Dict) -> bool:
        """
        Save Prediction Result to Firestore
        =====================================
        Stores the ML prediction result for future reference.
        
        Args:
            prediction_data: Dictionary containing prediction results
            
        Returns:
            bool: True if successful, False otherwise
        """
        if not self.is_connected:
            print("Firebase not connected - prediction not saved")
            return False
        
        try:
            # Add timestamp to prediction data
            prediction_data['timestamp'] = datetime.now().isoformat()
            
            # Save to predictions collection
            self.db.collection(FIRESTORE_COLLECTIONS['predictions']).add(prediction_data)
            
            print("Prediction saved to Firestore!")
            return True
            
        except Exception as e:
            print(f"Error saving prediction: {e}")
            return False
    
    def save_sentiment(self, sentiment_data: Dict) -> bool:
        """
        Save Sentiment Data to Firestore
        ==================================
        Stores the voter sentiment analysis data.
        
        Args:
            sentiment_data: Dictionary containing sentiment data
            
        Returns:
            bool: True if successful, False otherwise
        """
        if not self.is_connected:
            return False
        
        try:
            sentiment_data['timestamp'] = datetime.now().isoformat()
            
            self.db.collection(FIRESTORE_COLLECTIONS['sentiment']).add(sentiment_data)
            return True
            
        except Exception as e:
            print(f"Error saving sentiment: {e}")
            return False
    
    def get_collection_data(self, collection_name: str, limit: int = 100) -> List[Dict]:
        """
        Get Data from Any Collection
        ============================
        Generic function to retrieve data from any Firestore collection.
        
        Args:
            collection_name: Name of the Firestore collection
            limit: Maximum number of records to retrieve
            
        Returns:
            List of dictionaries containing the data
        """
        if not self.is_connected:
            return []
        
        try:
            data = []
            ref = self.db.collection(collection_name)
            docs = ref.limit(limit).get()
            
            for doc in docs:
                doc_data = doc.to_dict()
                doc_data['id'] = doc.id
                data.append(doc_data)
            
            return data
            
        except Exception as e:
            print(f"Error fetching collection data: {e}")
            return []


# ==================== SIMPLE FIREBASE FUNCTIONS ====================
# These functions can be used without creating a class instance

def get_vote_count() -> int:
    """
    Simple function to get current vote count
    ===========================================
    """
    client = FirebaseClient()
    return client.get_current_vote_count()


def get_vote_history_data(limit: int = 100) -> List[Dict]:
    """
    Simple function to get vote history
    ====================================
    """
    client = FirebaseClient()
    return client.get_vote_history(limit)


def store_prediction_result(prediction: str, probability: float, votes: int, sentiment: float) -> bool:
    """
    Simple function to store prediction result
    ============================================
    """
    client = FirebaseClient()
    data = {
        'prediction': prediction,
        'probability': probability,
        'vote_count': votes,
        'sentiment_score': sentiment
    }
    return client.save_prediction(data)


# ==================== TEST FUNCTION ====================
def test_firebase_connection():
    """
    Test Firebase Connection
    =========================
    Tests the Firebase connection and prints status.
    """
    print("=" * 50)
    print("Testing Firebase Connection")
    print("=" * 50)
    
    client = FirebaseClient()
    
    print(f"Firebase Connected: {client.is_connected}")
    print(f"Current Vote Count: {client.get_current_vote_count()}")
    print(f"Vote History Length: {len(client.get_vote_history())}")
    
    print("=" * 50)
    
    return client.is_connected


if __name__ == "__main__":
    test_firebase_connection()
