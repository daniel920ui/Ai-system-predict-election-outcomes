"""
Data Preprocessing Module
=========================
This module handles all data preprocessing tasks for the election prediction system.
It includes data cleaning, feature engineering, and data transformation.

Author: AI Assistant
For: Final Year Project - IoT-Integrated AI System for Real-Time Election Outcome Prediction
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Optional
from datetime import datetime
import random

# Import configuration
from config import HISTORICAL_DATA_CONFIG, PARTIES


def generate_historical_data(n_records: Optional[int] = None) -> pd.DataFrame:
    """
    Generate Synthetic Historical Election Data
    ==============================================
    Creates realistic historical election data for training the ML model.
    This simulates past election results with vote counts and sentiment scores.
    
    The data follows realistic patterns:
    - Higher sentiment generally correlates with more votes
    - Vote counts follow normal distribution patterns
    - Winner is determined by a combination of votes and sentiment
    
    Args:
        n_records: Number of historical records to generate
        
    Returns:
        pd.DataFrame: Historical election data with features and labels
    """
    if n_records is None:
        n_records = HISTORICAL_DATA_CONFIG['n_records']
    
    # Get configuration values
    min_votes = HISTORICAL_DATA_CONFIG['min_votes']
    max_votes = HISTORICAL_DATA_CONFIG['max_votes']
    sentiment_min = HISTORICAL_DATA_CONFIG['sentiment_min']
    sentiment_max = HISTORICAL_DATA_CONFIG['sentiment_max']
    
    print(f"Generating {n_records} historical election records...")
    
    # Initialize lists for data
    vote_counts = []
    sentiment_scores = []
    party_a_wins = []
    
    for i in range(n_records):
        # Generate vote count with some randomness
        # Use normal distribution for more realistic data
        base_votes = np.random.normal((max_votes + min_votes) / 2, (max_votes - min_votes) / 4)
        vote_count = int(np.clip(base_votes, min_votes, max_votes))
        
        # Generate sentiment score
        sentiment = np.random.uniform(sentiment_min, sentiment_max)
        
        # Determine winner based on a combination of factors
        # This creates a realistic relationship between sentiment and voting
        # Add some randomness to make it realistic
        party_a_score = (sentiment * 0.6) + (np.random.uniform(0, 0.4))
        party_b_score = ((1 - sentiment) * 0.6) + (np.random.uniform(0, 0.4))
        
        # Add some noise based on vote count
        noise = np.random.normal(0, 0.1)
        party_a_score += noise
        party_b_score -= noise
        
        # Determine winner (1 = Party A wins, 0 = Party B wins)
        party_a_wins.append(1 if party_a_score > party_b_score else 0)
        
        vote_counts.append(vote_count)
        sentiment_scores.append(sentiment)
    
    # Create DataFrame
    df = pd.DataFrame({
        'vote_count': vote_counts,
        'sentiment_score': sentiment_scores,
        'party_a_wins': party_a_wins
    })
    
    # Add derived features for better predictions
    df = add_engineered_features(df)
    
    print(f"Generated {len(df)} records")
    print(f"Party A wins: {df['party_a_wins'].sum()} ({df['party_a_wins'].mean()*100:.1f}%)")
    print(f"Party B wins: {(df['party_a_wins'] == 0).sum()} ({(1-df['party_a_wins'].mean())*100:.1f}%)")
    
    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add Engineered Features
    =======================
    Creates additional features from existing data to improve model performance.
    
    Features added:
    - sentiment_vote_ratio: Ratio of sentiment to votes
    - vote_normalized: Normalized vote count
    - sentiment_category: Categorical sentiment (low/medium/high)
    
    Args:
        df: Input DataFrame with basic features
        
    Returns:
        pd.DataFrame: DataFrame with additional engineered features
    """
    # Create a copy to avoid modifying original
    df = df.copy()
    
    # Normalize vote count to 0-1 range
    df['vote_normalized'] = (df['vote_count'] - df['vote_count'].min()) / (df['vote_count'].max() - df['vote_count'].min() + 1)
    
    # Create sentiment categories
    def categorize_sentiment(score):
        if score < 0.33:
            return 0  # Low
        elif score < 0.66:
            return 1  # Medium
        else:
            return 2  # High
    
    df['sentiment_category'] = df['sentiment_score'].apply(categorize_sentiment)
    
    # Create interaction feature (sentiment * normalized votes)
    df['sentiment_vote_interaction'] = df['sentiment_score'] * df['vote_normalized']
    
    return df


def preprocess_real_time_data(vote_count: int, sentiment_score: float) -> pd.DataFrame:
    """
    Preprocess Real-Time Data for Prediction
    ==========================================
    Prepares incoming data from ESP32 for ML model prediction.
    
    Args:
        vote_count: Current vote count from ESP32
        sentiment_score: Current sentiment score
        
    Returns:
        pd.DataFrame: Preprocessed data ready for prediction
    """
    # Create a single-row DataFrame
    df = pd.DataFrame({
        'vote_count': [vote_count],
        'sentiment_score': [sentiment_score]
    })
    
    # Apply feature engineering
    df = add_engineered_features(df)
    
    return df


def split_data(
    df: pd.DataFrame, 
    test_size: float = 0.2, 
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split Data into Training and Testing Sets
    ==========================================
    Splits the DataFrame into features (X) and labels (y), then into train/test sets.
    
    Args:
        df: Input DataFrame with features and labels
        test_size: Proportion of data to use for testing (0-1)
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple: (X_train, X_test, y_train, y_test)
    """
    # Define features and target
    feature_columns = ['vote_count', 'sentiment_score', 'vote_normalized', 
                       'sentiment_category', 'sentiment_vote_interaction']
    
    X = df[feature_columns]
    y = df['party_a_wins']
    
    # Split using numpy for simplicity
    np.random.seed(random_state)
    indices = np.random.permutation(len(df))
    
    test_set_size = int(len(df) * test_size)
    test_indices = indices[:test_set_size]
    train_indices = indices[test_set_size:]
    
    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]
    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]
    
    print(f"Data split: {len(X_train)} training samples, {len(X_test)} test samples")
    
    return X_train, X_test, y_train, y_test


def normalize_features(
    X_train: pd.DataFrame, 
    X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Normalize Features using Standard Scaling
    ==========================================
    Normalizes features to have zero mean and unit variance.
    
    Args:
        X_train: Training features
        X_test: Test features
        
    Returns:
        Tuple: (X_train_scaled, X_test_scaled, scaler_mean, scaler_std)
    """
    # Calculate mean and std from training data
    mean = X_train.mean()
    std = X_train.std()
    
    # Normalize training data
    X_train_scaled = (X_train - mean) / (std + 1e-8)
    
    # Normalize test data using training statistics
    X_test_scaled = (X_test - mean) / (std + 1e-8)
    
    return X_train_scaled, X_test_scaled, mean.values, std.values


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and Validate Data
    =======================
    Removes invalid or missing data and ensures data quality.
    
    Args:
        df: Input DataFrame
        
    Returns:
        pd.DataFrame: Cleaned DataFrame
    """
    # Create a copy
    df = df.copy()
    
    # Check for missing values
    initial_rows = len(df)
    df = df.dropna()
    
    if len(df) < initial_rows:
        print(f"Removed {initial_rows - len(df)} rows with missing values")
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    if len(df) < initial_rows:
        print(f"Removed {initial_rows - len(df)} duplicate rows")
    
    # Ensure vote count is non-negative
    df = df[df['vote_count'] >= 0]
    
    # Ensure sentiment is in valid range [0, 1]
    df = df[(df['sentiment_score'] >= 0) & (df['sentiment_score'] <= 1)]
    
    return df


def get_feature_importance(
    feature_names: List[str], 
    importances: np.ndarray
) -> List[Dict]:
    """
    Get Feature Importance
    =====================
    Creates a sorted list of feature importances.
    
    Args:
        feature_names: List of feature names
        importances: Array of importance values
        
    Returns:
        List of dictionaries with feature and importance
    """
    importance_list = []
    
    for name, importance in zip(feature_names, importances):
        importance_list.append({
            'feature': name,
            'importance': float(importance)
        })
    
    # Sort by importance (descending)
    importance_list.sort(key=lambda x: x['importance'], reverse=True)
    
    return importance_list


# ==================== DEMO FUNCTION ====================
def demo_preprocessing():
    """
    Demonstrate Data Preprocessing
    ===============================
    Shows how the preprocessing functions work.
    """
    print("=" * 60)
    print("Data Preprocessing Demonstration")
    print("=" * 60)
    
    # Generate historical data
    print("\n1. Generating historical data...")
    df = generate_historical_data(100)
    print(f"   Generated {len(df)} records")
    print(f"   Columns: {list(df.columns)}")
    
    # Clean data
    print("\n2. Cleaning data...")
    df_clean = clean_data(df)
    print(f"   Cleaned {len(df_clean)} records")
    
    # Split data
    print("\n3. Splitting data...")
    X_train, X_test, y_train, y_test = split_data(df_clean, test_size=0.2)
    
    # Normalize features
    print("\n4. Normalizing features...")
    X_train_scaled, X_test_scaled, mean, std = normalize_features(X_train, X_test)
    
    # Preprocess real-time data
    print("\n5. Preprocessing real-time data...")
    realtime_df = preprocess_real_time_data(500, 0.65)
    print(f"   Real-time data shape: {realtime_df.shape}")
    print(f"   Features: {list(realtime_df.columns)}")
    
    print("\n" + "=" * 60)
    print("Preprocessing Complete!")
    print("=" * 60)


if __name__ == "__main__":
    demo_preprocessing()
