"""
Sentiment Simulator Module
==========================
This module simulates voter sentiment as a numeric score (0 to 1).
It generates realistic sentiment data for the AI prediction system.

The simulation can be:
1. Random - generates random sentiment scores
2. Biased - favors one party based on configuration
3. Dynamic - changes over time based on trends

Author: AI Assistant
For: Final Year Project - IoT-Integrated AI System for Real-Time Election Outcome Prediction
"""

import numpy as np
import random
import time
from typing import Dict, Optional, Tuple
from datetime import datetime, timedelta

# Import configuration
from config import SENTIMENT_CONFIG


class SentimentSimulator:
    """
    Voter Sentiment Simulator
    ========================
    Simulates voter sentiment as a score between 0 and 1.
    Values closer to 1 favor Party A, values closer to 0 favor Party B.
    """
    
    def __init__(
        self,
        min_score: float = None,
        max_score: float = None,
        party_a_bias: float = None
    ):
        """
        Initialize Sentiment Simulator
        
        Args:
            min_score: Minimum sentiment score (default from config)
            max_score: Maximum sentiment score (default from config)
            party_a_bias: Bias toward Party A (0.5 = neutral)
        """
        self.min_score = min_score or SENTIMENT_CONFIG['min_score']
        self.max_score = max_score or SENTIMENT_CONFIG['max_score']
        self.party_a_bias = party_a_bias or SENTIMENT_CONFIG['party_a_bias']
        
        # Current sentiment value (starts at neutral)
        self.current_sentiment = 0.5
        
        # Historical sentiment values for trend analysis
        self.sentiment_history = []
        
        # Trend direction (-1 = toward Party B, 0 = stable, 1 = toward Party A)
        self.trend = 0
        
        # Last update time
        self.last_update = datetime.now()
    
    def generate_random_sentiment(self) -> float:
        """
        Generate Random Sentiment Score
        ================================
        Creates a completely random sentiment score.
        
        Returns:
            float: Random sentiment score between min and max
        """
        sentiment = random.uniform(self.min_score, self.max_score)
        return sentiment
    
    def generate_biased_sentiment(self) -> float:
        """
        Generate Biased Sentiment Score
        =================================
        Creates a sentiment score biased toward a specific party.
        
        The bias determines the probability distribution:
        - 0.6 = 60% chance of Party A (> 0.5)
        - 0.4 = 60% chance of Party B (< 0.5)
        
        Returns:
            float: Biased sentiment score
        """
        # Generate base random value
        base = random.uniform(0, 1)
        
        # Apply bias toward Party A
        # If bias > 0.5, shift toward higher values
        # If bias < 0.5, shift toward lower values
        bias_factor = self.party_a_bias
        
        # Use weighted average
        sentiment = (base * 0.5) + (bias_factor * 0.5)
        
        # Clip to valid range
        sentiment = max(self.min_score, min(self.max_score, sentiment))
        
        return sentiment
    
    def generate_dynamic_sentiment(
        self, 
        vote_count: int,
        volatility: float = 0.1
    ) -> float:
        """
        Generate Dynamic Sentiment Based on Vote Count
        ================================================
        Creates sentiment that evolves based on vote count trends.
        
        Args:
            vote_count: Current vote count
            volatility: How much sentiment can change (0-1)
            
        Returns:
            float: Dynamic sentiment score
        """
        # Start from current sentiment
        sentiment = self.current_sentiment
        
        # Add some randomness based on volatility
        change = random.uniform(-volatility, volatility)
        sentiment += change
        
        # Factor in vote count trend
        if vote_count > 0:
            # Higher votes can influence sentiment
            vote_factor = min(vote_count / 10000, 1.0) * 0.1
            sentiment += random.uniform(-vote_factor, vote_factor)
        
        # Apply party bias
        if self.party_a_bias != 0.5:
            bias_effect = (self.party_a_bias - 0.5) * 0.2
            sentiment += bias_effect
        
        # Clip to valid range
        sentiment = max(self.min_score, min(self.max_score, sentiment))
        
        return sentiment
    
    def update_sentiment(
        self, 
        method: str = "biased",
        vote_count: int = 0
    ) -> float:
        """
        Update Sentiment Score
        =====================
        Updates the sentiment using the specified method.
        
        Args:
            method: "random", "biased", or "dynamic"
            vote_count: Current vote count (for dynamic method)
            
        Returns:
            float: Updated sentiment score
        """
        if method == "random":
            self.current_sentiment = self.generate_random_sentiment()
        elif method == "biased":
            self.current_sentiment = self.generate_biased_sentiment()
        elif method == "dynamic":
            self.current_sentiment = self.generate_dynamic_sentiment(vote_count)
        else:
            # Default to biased
            self.current_sentiment = self.generate_biased_sentiment()
        
        # Record in history
        self.sentiment_history.append({
            'sentiment': self.current_sentiment,
            'timestamp': datetime.now(),
            'vote_count': vote_count
        })
        
        # Keep only recent history (last 100 entries)
        if len(self.sentiment_history) > 100:
            self.sentiment_history = self.sentiment_history[-100:]
        
        self.last_update = datetime.now()
        
        return self.current_sentiment
    
    def get_current_sentiment(self) -> float:
        """
        Get Current Sentiment
        =====================
        Returns the most recent sentiment score.
        If enough time has passed, generates a new sentiment.
        
        Returns:
            float: Current sentiment score (0-1)
        """
        # Check if we need to update (based on config interval)
        update_interval = SENTIMENT_CONFIG['update_interval']
        time_since_update = (datetime.now() - self.last_update).seconds
        
        if time_since_update >= update_interval:
            self.update_sentiment(method="biased")
        
        return self.current_sentiment
    
    def get_sentiment_trend(self) -> str:
        """
        Get Sentiment Trend
        ===================
        Analyzes recent sentiment history to determine trend.
        
        Returns:
            str: "increasing" (toward Party A), "decreasing" (toward Party B), or "stable"
        """
        if len(self.sentiment_history) < 2:
            return "stable"
        
        # Calculate average of recent sentiments
        recent = self.sentiment_history[-5:]
        recent_avg = sum(s['sentiment'] for s in recent) / len(recent)
        
        # Compare to older values
        if len(recent) >= 10:
            older = self.sentiment_history[-10:-5]
            older_avg = sum(s['sentiment'] for s in older) / len(older)
            
            difference = recent_avg - older_avg
            
            if difference > 0.05:
                return "increasing"
            elif difference < -0.05:
                return "decreasing"
        
        return "stable"
    
    def get_party_advantage(self) -> Tuple[str, float]:
        """
        Get Party Advantage
        ====================
        Determines which party is currently favored.
        
        Returns:
            Tuple: (party_name, advantage_percentage)
        """
        sentiment = self.get_current_sentiment()
        
        if sentiment > 0.55:
            party = "Party A"
            advantage = (sentiment - 0.5) * 200  # Convert to percentage
        elif sentiment < 0.45:
            party = "Party B"
            advantage = (0.5 - sentiment) * 200
        else:
            party = "Tied"
            advantage = 0
        
        return party, advantage
    
    def get_sentiment_stats(self) -> Dict:
        """
        Get Sentiment Statistics
        ========================
        Returns statistics about the current sentiment.
        
        Returns:
            Dict: Statistics including average, min, max, trend
        """
        if not self.sentiment_history:
            return {
                'current': self.current_sentiment,
                'average': 0.5,
                'min': 0.5,
                'max': 0.5,
                'trend': 'stable',
                'party_advantage': 'Tied',
                'history_length': 0
            }
        
        sentiments = [s['sentiment'] for s in self.sentiment_history]
        
        party, advantage = self.get_party_advantage()
        
        return {
            'current': self.current_sentiment,
            'average': np.mean(sentiments),
            'min': min(sentiments),
            'max': max(sentiments),
            'trend': self.get_sentiment_trend(),
            'party_advantage': party,
            'advantage_percentage': advantage,
            'history_length': len(self.sentiment_history),
            'party_a_percentage': self.current_sentiment * 100,
            'party_b_percentage': (1 - self.current_sentiment) * 100
        }
    
    def simulate_poll_result(self, n_respondents: int = 1000) -> Dict:
        """
        Simulate Poll Results
        =====================
        Simulates a poll based on current sentiment.
        
        Args:
            n_respondents: Number of respondents to simulate
            
        Returns:
            Dict: Simulated poll results
        """
        sentiment = self.get_current_sentiment()
        
        # Simulate vote distribution
        party_a_votes = int(n_respondents * sentiment)
        party_b_votes = n_respondents - party_a_votes
        
        # Add some noise for realism
        noise = int(n_respondents * 0.05)
        party_a_votes += random.randint(-noise, noise)
        party_b_votes = n_respondents - party_a_votes
        
        # Ensure non-negative
        party_a_votes = max(0, party_a_votes)
        party_b_votes = max(0, party_b_votes)
        
        return {
            'party_a_votes': party_a_votes,
            'party_b_votes': party_b_votes,
            'total_respondents': n_respondents,
            'party_a_percentage': (party_a_votes / n_respondents) * 100,
            'party_b_percentage': (party_b_votes / n_respondents) * 100,
            'margin': abs(party_a_votes - party_b_votes),
            'sentiment': sentiment
        }


# ==================== GLOBAL INSTANCE ====================
# Create a global instance for easy access
_global_simulator = None


def get_sentiment_simulator() -> SentimentSimulator:
    """
    Get Global Sentiment Simulator
    ==============================
    Returns the global sentiment simulator instance.
    """
    global _global_simulator
    if _global_simulator is None:
        _global_simulator = SentimentSimulator()
    return _global_simulator


def get_current_sentiment() -> float:
    """
    Get Current Sentiment Score
    ============================
    Returns the current sentiment score (0-1).
    
    Returns:
        float: Current sentiment score
    """
    simulator = get_sentiment_simulator()
    return simulator.get_current_sentiment()


def get_sentiment_info() -> Dict:
    """
    Get Complete Sentiment Information
    ==================================
    Returns all sentiment statistics and info.
    
    Returns:
        Dict: Complete sentiment information
    """
    simulator = get_sentiment_simulator()
    return simulator.get_sentiment_stats()


def generate_sentiment_score(method: str = "biased") -> float:
    """
    Generate a Single Sentiment Score
    =================================
    Simple function to generate a sentiment score.
    
    Args:
        method: Generation method
        
    Returns:
        float: Sentiment score (0-1)
    """
    simulator = SentimentSimulator()
    return simulator.update_sentiment(method=method)


# ==================== DEMO FUNCTION ====================
def demo_sentiment():
    """
    Demonstrate Sentiment Simulation
    ================================
    Shows how the sentiment simulator works.
    """
    print("\n" + "="*60)
    print("SENTIMENT SIMULATOR DEMO")
    print("="*60 + "\n")
    
    # Create simulator
    simulator = SentimentSimulator(party_a_bias=0.55)
    
    print("Generating 10 sentiment samples:\n")
    
    for i in range(10):
        sentiment = simulator.update_sentiment(method="biased")
        party, advantage = simulator.get_party_advantage()
        
        print(f"Sample {i+1}:")
        print(f"  Sentiment Score: {sentiment:.3f}")
        print(f"  Party A: {sentiment*100:.1f}% | Party B: {(1-sentiment)*100:.1f}%")
        print(f"  Leading: {party} ({advantage:.1f}% advantage)")
        print()
    
    # Get statistics
    print("-" * 40)
    stats = simulator.get_sentiment_stats()
    print(f"\nStatistics:")
    print(f"  Current Sentiment: {stats['current']:.3f}")
    print(f"  Average: {stats['average']:.3f}")
    print(f"  Trend: {stats['trend']}")
    print(f"  Party Advantage: {stats['party_advantage']}")
    
    # Simulate poll
    print("\n" + "-" * 40)
    poll = simulator.simulate_poll_result(1000)
    print(f"\nSimulated Poll (1000 respondents):")
    print(f"  Party A: {poll['party_a_percentage']:.1f}% ({poll['party_a_votes']} votes)")
    print(f"  Party B: {poll['party_b_percentage']:.1f}% ({poll['party_b_votes']} votes)")
    print(f"  Margin: {poll['margin']} votes")
    
    print("\n" + "="*60)
    print("Demo Complete!")
    print("="*60)


if __name__ == "__main__":
    demo_sentiment()
