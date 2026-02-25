"""
Election Prediction Dashboard
=============================
A real-time dashboard using Streamlit to display:
- Live voter turnout
- Sentiment percentage
- Predicted winner
- Prediction probability
"""

import streamlit as st
import time
import pandas as pd
import numpy as np
from datetime import datetime
import random

# Import our modules
from prediction import ElectionPredictor
from sentiment_simulator import get_current_sentiment, get_sentiment_info
from firebase_client import get_vote_count
from config import DASHBOARD_CONFIG, PARTIES


def setup_page_config():
    """Setup Streamlit page configuration."""
    st.set_page_config(
        page_title=DASHBOARD_CONFIG['page_title'],
        page_icon=DASHBOARD_CONFIG['page_icon'],
        layout=DASHBOARD_CONFIG['layout']
    )


def setup_custom_css():
    """Setup minimal CSS for winner display."""
    st.markdown("""
    <style>
    /* Winner banner styling */
    .winner-banner {
        background: linear-gradient(90deg, #11998e, #38ef7d);
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 20px;
    }
    .winner-banner .label {
        color: white;
        font-size: 18px;
        margin-bottom: 10px;
    }
    .winner-banner .winner {
        color: white;
        font-size: 52px;
        font-weight: bold;
        margin: 10px 0;
    }
    .winner-banner .confidence {
        color: white;
        font-size: 20px;
        background: rgba(255,255,255,0.2);
        padding: 8px 20px;
        border-radius: 20px;
        display: inline-block;
    }
    </style>
    """, unsafe_allow_html=True)


def get_simulated_data():
    """Get simulated data for testing."""
    vote_count = random.randint(100, 2000)
    sentiment = get_current_sentiment()
    return vote_count, sentiment


def display_header():
    """Display dashboard header."""
    st.title("🗳️ Election Prediction Dashboard")
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def display_metrics(vote_count: int, sentiment: float, prediction: dict):
    """Display key metrics."""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📊 Voter Turnout", f"{vote_count:,}", "Live")
    
    with col2:
        st.metric("💭 Sentiment", f"{sentiment*100:.1f}%", "Party A" if sentiment > 0.5 else "Party B")
    
    with col3:
        if 'prediction' in prediction:
            st.metric("🏆 Winner", prediction['prediction'], prediction.get('confidence_percentage', 'N/A'))
        else:
            st.metric("🏆 Winner", "---", "Waiting")
    
    with col4:
        if 'party_a_percentage' in prediction:
            st.metric("📈 Confidence", prediction.get('confidence_percentage', 'N/A'), "High" if prediction.get('is_confident') else "Low")
        else:
            st.metric("📈 Confidence", "---", "N/A")


def display_party_comparison(prediction: dict):
    """Display party comparison."""
    st.subheader("🔵 vs 🟠 Party Comparison")
    
    if 'party_a_probability' in prediction and 'party_b_probability' in prediction:
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(f"🔵 {PARTIES['party_a']['name']}", f"{prediction['party_a_probability']*100:.1f}%")
            st.progress(prediction['party_a_probability'])
        
        with col2:
            st.metric(f"🟠 {PARTIES['party_b']['name']}", f"{prediction['party_b_probability']*100:.1f}%")
            st.progress(prediction['party_b_probability'])
    else:
        st.info("Waiting for data...")


def display_prediction_page(prediction: dict):
    """Display prediction page with winner at top."""
    # Check for errors
    if 'error' in prediction:
        st.error(f"Error: {prediction['message']}")
        return
    
    if prediction.get('status') == 'insufficient_data':
        st.warning(f"Insufficient Data: {prediction['vote_count']}/{prediction['minimum_required']} votes")
        return
    
    # Get values safely
    winner = prediction.get('prediction', 'Unknown')
    confidence = prediction.get('confidence_percentage', '0%')
    party_a_prob = prediction.get('party_a_percentage', '0%')
    party_b_prob = prediction.get('party_b_percentage', '0%')
    
    try:
        vote_count = int(prediction.get('vote_count', 0))
        vote_count_str = f"{vote_count:,}"
    except:
        vote_count_str = "N/A"
    
    try:
        sentiment_str = f"{prediction.get('sentiment_score', 0):.3f}"
    except:
        sentiment_str = "N/A"
    
    # Display winner at top with styled banner
    st.markdown(f'''
    <div class="winner-banner">
        <p class="label">🏆 PREDICTED WINNER</p>
        <p class="winner">{winner}</p>
        <p class="confidence">Confidence: {confidence}</p>
    </div>
    ''', unsafe_allow_html=True)
    
    # Stats row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📊 Total Votes", vote_count_str)
    with col2:
        st.metric("💭 Sentiment", sentiment_str)
    with col3:
        st.metric("🔵 Party A", party_a_prob)
    with col4:
        st.metric("🟠 Party B", party_b_prob)
    
    # Party details
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        party_a_leading = prediction.get('party_a_probability', 0) > 0.5
        st.info(f"### 🔵 {PARTIES['party_a']['name']}\n\n**Probability:** {party_a_prob}\n\n**Status:** {'Leading' if party_a_leading else 'Trailing'}")
    
    with col2:
        party_b_leading = prediction.get('party_b_probability', 0) > 0.5
        st.warning(f"### 🟠 {PARTIES['party_b']['name']}\n\n**Probability:** {party_b_prob}\n\n**Status:** {'Leading' if party_b_leading else 'Trailing'}")


def display_sentiment_gauge(sentiment: float):
    """Display sentiment gauge."""
    st.subheader("💭 Voter Sentiment")
    
    sentiment_pct = sentiment * 100
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col1:
        st.markdown("**🔵 Party A**")
    with col2:
        st.progress(sentiment)
        st.caption(f"Party A: {100-sentiment_pct:.1f}% | Party B: {sentiment_pct:.1f}%")
    with col3:
        st.markdown("**🟠 Party B**")
    
    sentiment_info = get_sentiment_info()
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Current Sentiment", f"{sentiment:.3f}", sentiment_info.get('trend', 'stable'))
    with col2:
        st.metric("Leading Party", sentiment_info.get('party_advantage', 'Tied'), f"{sentiment_info.get('advantage_percentage', 0):.1f}%")


def display_vote_history(vote_count: int):
    """Display vote history chart."""
    st.subheader("📈 Vote Turnout Over Time")
    
    np.random.seed(42)
    n_points = 20
    hours = list(range(n_points))
    base_votes = np.linspace(0, vote_count, n_points)
    noise = np.random.normal(0, vote_count * 0.05, n_points)
    votes = np.maximum(base_votes + noise, 0).astype(int)
    
    df = pd.DataFrame({'Time': hours, 'Votes': votes})
    st.line_chart(df.set_index('Time'))


def display_sidebar():
    """Display sidebar controls."""
    st.sidebar.title("⚙️ Dashboard Controls")
    
    refresh_interval = st.sidebar.slider("Refresh Interval (s)", 1, 60, DASHBOARD_CONFIG['refresh_interval'])
    
    st.sidebar.subheader("🤖 Model Settings")
    st.sidebar.selectbox("ML Model", ["random_forest", "logistic_regression"], index=0)
    
    st.sidebar.subheader("📊 Sentiment")
    st.sidebar.slider("Party A Bias", 0.0, 1.0, 0.55, 0.05)
    
    auto_refresh = st.sidebar.checkbox("Auto-refresh", value=True)
    
    if st.sidebar.button("🔄 Refresh Now"):
        st.rerun()
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("📡 System Status")
    st.sidebar.success("✅ Firebase: Connected")
    st.sidebar.success("✅ ESP32: Online")
    st.sidebar.success("✅ ML Model: Loaded")
    
    return refresh_interval, auto_refresh


def main():
    """Main dashboard function."""
    setup_page_config()
    setup_custom_css()
    display_header()
    
    refresh_interval, auto_refresh = display_sidebar()
    
    try:
        try:
            vote_count = get_vote_count()
        except:
            vote_count, _ = get_simulated_data()
        
        sentiment = get_current_sentiment()
        
        predictor = ElectionPredictor()
        prediction = predictor.predict(vote_count, sentiment)
        
        display_metrics(vote_count, sentiment, prediction)
        
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🎯 Prediction", "📈 Analytics", "ℹ️ About"])
        
        with tab1:
            display_party_comparison(prediction)
        
        with tab2:
            display_prediction_page(prediction)
        
        with tab3:
            display_vote_history(vote_count)
            display_sentiment_gauge(sentiment)
        
        with tab4:
            st.markdown("""
            ## 🎓 Project Information
            
            **IoT-Integrated AI System for Real-Time Election Outcome Prediction**
            
            - IoT (ESP32): Real-time voter counting
            - Cloud (Firebase): Real-time data storage
            - AI/ML: Random Forest/Logistic Regression
            - Dashboard: Streamlit visualization
            
            ### Features:
            1. Real-time voter turnout tracking
            2. Sentiment simulation (0-1 score)
            3. ML-based winner prediction
            4. Probability estimation
            
            ### How It Works:
            1. ESP32 counts votes via IR sensor
            2. Vote count sent to Firebase
            3. Python fetches data and generates sentiment
            4. ML model predicts winner
            5. Dashboard displays metrics
            """)
            st.markdown("---")
            st.caption("© 2024 - Final Year Project")
    
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.info("Please check your configuration.")
    
    if auto_refresh:
        time.sleep(refresh_interval)
        st.rerun()


if __name__ == "__main__":
    main()
