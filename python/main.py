"""
Main Entry Point
================
This is the main entry point for the Election Prediction System.
It orchestrates all components and provides a unified interface.

Author: AI Assistant
For: Final Year Project - IoT-Integrated AI System for Real-Time Election Outcome Prediction
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import all modules
from prediction import ElectionPredictor, make_quick_prediction, get_live_prediction
from sentiment_simulator import get_current_sentiment, get_sentiment_info
from firebase_client import FirebaseClient, get_vote_count
from model_training import train_model
from data_preprocessing import generate_historical_data
import config


def print_banner():
    """Print application banner"""
    print("\n" + "="*60)
    print("  IoT-Integrated AI System for")
    print("  Real-Time Election Outcome Prediction")
    print("="*60 + "\n")


def print_menu():
    """Print main menu"""
    print("\n" + "-"*40)
    print("MAIN MENU")
    print("-"*40)
    print("1. 🎯 Run Live Prediction")
    print("2. 📊 Train ML Model")
    print("3. 💭 View Sentiment Info")
    print("4. 📈 View Historical Data")
    print("5. 🧪 Run Demo")
    print("6. ⚙️  Configure Settings")
    print("7. ❌ Exit")
    print("-"*40 + "\n")


def run_live_prediction():
    """
    Run Live Prediction
    ==================
    Gets live data and makes a prediction.
    """
    print("\n" + "="*50)
    print("RUNNING LIVE PREDICTION")
    print("="*50 + "\n")
    
    # Get vote count from Firebase
    print("Fetching vote count from Firebase...")
    vote_count = get_vote_count()
    print(f"Current Vote Count: {vote_count:,}")
    
    # Get sentiment score
    print("\nFetching sentiment score...")
    sentiment = get_current_sentiment()
    print(f"Current Sentiment: {sentiment:.3f}")
    print(f"  Party A: {(1-sentiment)*100:.1f}%")
    print(f"  Party B: {sentiment*100:.1f}%")
    
    # Make prediction
    print("\nMaking prediction...")
    predictor = ElectionPredictor()
    result = predictor.predict(vote_count, sentiment)
    
    # Display results
    print("\n" + "="*50)
    print("PREDICTION RESULTS")
    print("="*50)
    print(predictor.get_prediction_summary(result))
    
    return result


def train_ml_model():
    """
    Train ML Model
    ==============
    Trains or retrains the ML model.
    """
    print("\n" + "="*50)
    print("TRAINING ML MODEL")
    print("="*50 + "\n")
    
    # Get user preferences
    print("Select model type:")
    print("1. Random Forest (recommended)")
    print("2. Logistic Regression")
    
    choice = input("Enter choice (1-2): ").strip()
    
    if choice == "1":
        model_type = "random_forest"
    else:
        model_type = "logistic_regression"
    
    n_samples = input("Enter number of training samples (default 1000): ").strip()
    n_samples = int(n_samples) if n_samples else 1000
    
    # Train model
    model, results = train_model(n_samples=n_samples, model_type=model_type)
    
    print("\n" + "="*50)
    print("TRAINING COMPLETE")
    print("="*50)
    print(f"Training Accuracy: {results['train_accuracy']:.4f}")
    if 'test_accuracy' in results:
        print(f"Test Accuracy: {results['test_accuracy']:.4f}")
        print(f"Precision: {results['precision']:.4f}")
        print(f"Recall: {results['recall']:.4f}")
        print(f"F1-Score: {results['f1_score']:.4f}")
    
    return model


def view_sentiment_info():
    """
    View Sentiment Information
    ==========================
    Displays current sentiment details.
    """
    print("\n" + "="*50)
    print("SENTIMENT INFORMATION")
    print("="*50 + "\n")
    
    sentiment = get_current_sentiment()
    info = get_sentiment_info()
    
    print(f"Current Sentiment Score: {sentiment:.3f}")
    print(f"Party A Percentage: {info.get('party_a_percentage', sentiment*100):.1f}%")
    print(f"Party B Percentage: {info.get('party_b_percentage', (1-sentiment)*100):.1f}%")
    print(f"Trend: {info.get('trend', 'stable')}")
    print(f"Leading Party: {info.get('party_advantage', 'Tied')}")
    print(f"Advantage: {info.get('advantage_percentage', 0):.1f}%")
    
    return info


def view_historical_data():
    """
    View Historical Data
    ====================
    Generates and displays historical election data.
    """
    print("\n" + "="*50)
    print("HISTORICAL DATA")
    print("="*50 + "\n")
    
    n_samples = input("Enter number of records to generate (default 100): ").strip()
    n_samples = int(n_samples) if n_samples else 100
    
    # Generate data
    df = generate_historical_data(n_samples)
    
    print(f"\nGenerated {len(df)} historical records")
    print("\nFirst 10 records:")
    print(df.head(10).to_string())
    
    print(f"\nData Summary:")
    print(f"  Vote Count - Min: {df['vote_count'].min()}, Max: {df['vote_count'].max()}")
    print(f"  Sentiment - Min: {df['sentiment_score'].min():.3f}, Max: {df['sentiment_score'].max():.3f}")
    print(f"  Party A Wins: {df['party_a_wins'].sum()} ({df['party_a_wins'].mean()*100:.1f}%)")
    print(f"  Party B Wins: {(df['party_a_wins']==0).sum()} ({(1-df['party_a_wins'].mean())*100:.1f}%)")
    
    return df


def run_demo():
    """
    Run Demonstration
    =================
    Runs a complete demonstration of all features.
    """
    print("\n" + "="*50)
    print("RUNNING DEMONSTRATION")
    print("="*50 + "\n")
    
    # Step 1: Show sentiment
    print("Step 1: Current Sentiment")
    print("-"*30)
    sentiment = get_current_sentiment()
    print(f"Sentiment Score: {sentiment:.3f}")
    print(f"Party A: {(1-sentiment)*100:.1f}%")
    print(f"Party B: {sentiment*100:.1f}%\n")
    
    # Step 2: Show vote count
    print("Step 2: Current Vote Count")
    print("-"*30)
    vote_count = get_vote_count()
    print(f"Total Votes: {vote_count:,}\n")
    
    # Step 3: Make prediction
    print("Step 3: Making Prediction")
    print("-"*30)
    result = make_quick_prediction(vote_count, sentiment)
    print(f"Predicted Winner: {result['prediction']}")
    print(f"Confidence: {result['confidence_percentage']}")
    print(f"Party A Probability: {result['party_a_percentage']}")
    print(f"Party B Probability: {result['party_b_percentage']}\n")
    
    # Step 4: Full prediction from Firebase
    print("Step 4: Live Prediction from Firebase")
    print("-"*30)
    live_result = get_live_prediction()
    if 'prediction' in live_result:
        print(f"Winner: {live_result['prediction']}")
        print(f"Confidence: {live_result['confidence_percentage']}")
    else:
        print("Status:", live_result.get('message', 'Unknown'))
    
    print("\n" + "="*50)
    print("DEMONSTRATION COMPLETE")
    print("="*50)


def configure_settings():
    """
    Configure Settings
    ==================
    Allows user to view and modify configuration.
    """
    print("\n" + "="*50)
    print("CONFIGURATION SETTINGS")
    print("="*50 + "\n")
    
    print("Current Settings:")
    print(f"  ML Model: {config.ML_CONFIG['model_type']}")
    print(f"  Sentiment Bias: {config.SENTIMENT_CONFIG['party_a_bias']}")
    print(f"  Min Votes for Prediction: {config.MIN_VOTES_FOR_PREDICTION}")
    print(f"  Confidence Threshold: {config.CONFIDENCE_THRESHOLD}")
    print(f"  Party A: {config.PARTIES['party_a']['name']}")
    print(f"  Party B: {config.PARTIES['party_b']['name']}")
    
    print("\nNote: To change settings, edit the config.py file")
    print("="*50)


def main():
    """
    Main Function
    =============
    Entry point for the application.
    """
    print_banner()
    
    # Check if this is being run from command line
    if len(sys.argv) > 1:
        # Command line mode
        if sys.argv[1] == "--predict" or sys.argv[1] == "-p":
            run_live_prediction()
        elif sys.argv[1] == "--train" or sys.argv[1] == "-t":
            train_ml_model()
        elif sys.argv[1] == "--demo" or sys.argv[1] == "-d":
            run_demo()
        elif sys.argv[1] == "--dashboard":
            print("Starting dashboard...")
            os.system("streamlit run dashboard.py")
        elif sys.argv[1] == "--help" or sys.argv[1] == "-h":
            print("""
Usage: python main.py [OPTIONS]

Options:
  -p, --predict      Run live prediction
  -t, --train        Train ML model
  -d, --demo         Run demonstration
  --dashboard        Launch Streamlit dashboard
  -h, --help         Show this help message
            """)
        else:
            print(f"Unknown option: {sys.argv[1]}")
            print("Use --help for usage information")
    else:
        # Interactive mode
        while True:
            try:
                print_menu()
                choice = input("Enter your choice (1-7): ").strip()
                
                if choice == "1":
                    run_live_prediction()
                elif choice == "2":
                    train_ml_model()
                elif choice == "3":
                    view_sentiment_info()
                elif choice == "4":
                    view_historical_data()
                elif choice == "5":
                    run_demo()
                elif choice == "6":
                    configure_settings()
                elif choice == "7":
                    print("\nThank you for using Election Prediction System!")
                    print("Exiting...\n")
                    break
                else:
                    print("\nInvalid choice. Please try again.\n")
                
                input("\nPress Enter to continue...")
                
            except KeyboardInterrupt:
                print("\n\nInterrupted by user. Exiting...\n")
                break
            except Exception as e:
                print(f"\nError: {e}\n")
                input("\nPress Enter to continue...")


if __name__ == "__main__":
    main()
