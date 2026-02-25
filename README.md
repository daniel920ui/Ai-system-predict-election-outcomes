# IoT-Integrated AI System for Real-Time Election Outcome Prediction

## Project Overview
This is a final year project that combines IoT (ESP32) with AI/ML to predict election outcomes in real-time. The system uses an ESP32 microcontroller with an IR sensor or push button to count voter turnout, sends data to Firebase Cloud Firestore, and uses Python machine learning to predict the winning party.

## Hardware Components
- ESP32 Development Board
- IR Sensor (or Push Button) for voter counting
- LED indicators (optional)
- Jumper wires and breadboard

## Software Requirements
- Arduino IDE (for ESP32 programming)
- Python 3.8+
- Firebase Account (Cloud Firestore)

## Project Structure
```
ELECTION_PREDICTION/
├── esp32_voter_counter/          # Arduino/ESP32 code
│   └── esp32_voter_counter.ino   # Main ESP32 firmware
├── python/                        # Python ML code
│   ├── config.py                  # Configuration settings
│   ├── firebase_client.py        # Firebase Firestore client
│   ├── data_preprocessing.py     # Data preprocessing
│   ├── model_training.py         # ML model training
│   ├── prediction.py             # Prediction module
│   ├── sentiment_simulator.py    # Sentiment simulation
│   ├── dashboard.py              # Streamlit dashboard
│   └── main.py                   # Main entry point
├── requirements.txt              # Python dependencies
└── README.md                      # This file
```

## Setup Instructions

### 1. Firebase Setup
1. Go to [Firebase Console](https://console.firebase.google.com/)
2. Create a new project
3. Enable Cloud Firestore database
4. Create a service account and download JSON credentials
5. Copy credentials to `python/config.py`

### 2. ESP32 Setup
1. Install ESP32 board in Arduino IDE
2. Open `esp32_voter_counter/esp32_voter_counter.ino`
3. Update WiFi credentials and Firebase credentials
4. Upload to ESP32

### 3. Python Setup
```
bash
cd python
pip install -r requirements.txt
```

### 4. Run the Dashboard
```
bash
cd python
streamlit run dashboard.py
```

## Features
- Real-time voter counting via IR sensor/push button
- Cloud data storage with Firebase Firestore
- Machine learning model (Random Forest/Logistic Regression)
- Voter sentiment simulation (0-1 score)
- Live dashboard showing:
  - Voter turnout count
  - Sentiment percentage
  - Predicted winner
  - Prediction probability

## How It Works
1. **Data Collection**: ESP32 counts votes via IR sensor/push button
2. **Data Transmission**: Vote count sent to Firebase in real-time
3. **Data Fetching**: Python fetches data from Firebase
4. **Sentiment Simulation**: Generates random sentiment scores (0-1)
5. **Model Training**: Trains ML model on historical + simulated data
6. **Prediction**: Predicts winning party based on current data
7. **Visualization**: Dashboard displays all metrics in real-time

## Machine Learning Model
- **Algorithm**: Random Forest Classifier (default) / Logistic Regression
- **Input Features**: 
  - Voter turnout count
  - Sentiment score (0-1)
  - Time-based features (optional)
- **Output**: Predicted winner (Party A or Party B)

## Customization
- Modify `config.py` for Firebase credentials
- Adjust sentiment simulation parameters in `sentiment_simulator.py`
- Change ML model in `model_training.py`
- Customize dashboard in `dashboard.py`

## License
This project is for educational purposes.
