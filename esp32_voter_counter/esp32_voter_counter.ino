/*
 * ESP32 Voter Counter with Firebase Integration
 * =============================================
 * This code counts voter turnout using an IR sensor or push button
 * and sends data to Firebase Cloud Firestore in real-time.
 * 
 * Hardware: ESP32, IR Sensor (or Push Button)
 * 
 * Author: AI Assistant
 * For: Final Year Project - IoT-Integrated AI System for Real-Time Election Outcome Prediction
 */

#include <WiFi.h>
#include <Firebase_ESP_Client.h>
#include <addons/TokenHelper.h>

// ==================== CONFIGURATION ====================
// WiFi Credentials - UPDATE THESE
const char* WIFI_SSID = "Your_WiFi_SSID";
const char* WIFI_PASSWORD = "Your_WiFi_PASSWORD";

// Firebase Project Credentials - UPDATE THESE
#define FIREBASE_PROJECT_ID "your-project-id"
#define FIREBASE_API_KEY "your-api-key"
#define FIREBASE_USER_EMAIL "your-email@example.com"
#define FIREBASE_USER_PASSWORD "your-password"

// Pin Definitions
#define IR_SENSOR_PIN 4       // IR Sensor output pin (GPIO4)
#define PUSH_BUTTON_PIN 5     // Push button pin (GPIO5) - alternative to IR sensor
#define LED_PIN 2             // LED indicator (GPIO2)

// Firebase Data Path
#define DATA_PATH "/election_data"

// ==================== GLOBAL VARIABLES ====================
FirebaseData fbdo;
FirebaseAuth auth;
FirebaseConfig config;

unsigned long sendDataPrevMillis = 0;
int voteCount = 0;
bool lastSensorState = false;
bool usePushButton = false;  // Set to true if using push button instead of IR sensor

// ==================== SETUP FUNCTION ====================
void setup() {
  Serial.begin(115200);
  
  // Configure pins
  pinMode(IR_SENSOR_PIN, INPUT);
  pinMode(PUSH_BUTTON_PIN, INPUT_PULLUP);
  pinMode(LED_PIN, OUTPUT);
  
  // Initial LED state (off)
  digitalWrite(LED_PIN, LOW);
  
  // Connect to WiFi
  connectWiFi();
  
  // Configure Firebase
  configureFirebase();
  
  Serial.println("ESP32 Voter Counter Ready!");
  Serial.println("Waiting for votes...");
}

// ==================== MAIN LOOP ====================
void loop() {
  // Check for vote input
  checkForVote();
  
  // Send data to Firebase every 5 seconds or when vote count changes
  if (Firebase.ready() && (millis() - sendDataPrevMillis > 5000 || voteCount > 0)) {
    sendDataPrevMillis = millis();
    sendVoteData();
  }
  
  delay(100);  // Small delay for stability
}

// ==================== WIFI CONNECTION ====================
void connectWiFi() {
  Serial.println("Connecting to WiFi...");
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 20) {
    delay(500);
    Serial.print(".");
    attempts++;
  }
  
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("");
    Serial.println("WiFi Connected!");
    Serial.print("IP Address: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("");
    Serial.println("WiFi Connection Failed!");
  }
}

// ==================== FIREBASE CONFIGURATION ====================
void configureFirebase() {
  // Set Firebase API Key
  config.api_key = FIREBASE_API_KEY;
  
  // Set Firebase user credentials
  auth.user.email = FIREBASE_USER_EMAIL;
  auth.user.password = FIREBASE_USER_PASSWORD;
  
  // Set Firebase project ID
  config.project_id = FIREBASE_PROJECT_ID;
  
  // Set the Firebase storage bucket (optional)
  // config.storage_bucket = "your-bucket.appspot.com";
  
  // Set the callback function for token generation
  config.token_status_callback = tokenStatusCallback;
  
  // Initialize Firebase
  Firebase.begin(&config, &auth);
  
  // Wait for Firebase to connect
  Serial.println("Connecting to Firebase...");
  int attempts = 0;
  while (!Firebase.ready() && attempts < 30) {
    delay(1000);
    Serial.print(".");
    attempts++;
  }
  
  if (Firebase.ready()) {
    Serial.println("\nFirebase Connected Successfully!");
  } else {
    Serial.println("\nFirebase Connection Failed!");
  }
}

// ==================== VOTE DETECTION ====================
void checkForVote() {
  bool currentState;
  
  if (usePushButton) {
    // Use push button (active LOW with internal pull-up)
    currentState = (digitalRead(PUSH_BUTTON_PIN) == LOW);
  } else {
    // Use IR sensor (detects when object is close)
    currentState = (digitalRead(IR_SENSOR_PIN) == LOW);
  }
  
  // Detect rising edge (button press or IR detection)
  if (currentState && !lastSensorState) {
    // Vote detected!
    voteCount++;
    
    // Flash LED
    digitalWrite(LED_PIN, HIGH);
    delay(100);
    digitalWrite(LED_PIN, LOW);
    
    Serial.print("Vote Detected! Total Votes: ");
    Serial.println(voteCount);
  }
  
  lastSensorState = currentState;
}

// ==================== SEND DATA TO FIREBASE ====================
void sendVoteData() {
  // Create a JSON document to send
  FirebaseJson json;
  
  // Add vote count
  json.set("vote_count", voteCount);
  
  // Add timestamp
  json.set("timestamp", Firebase.Firebase.getCurrentTimestamp());
  
  // Add device status
  json.set("device_status", "online");
  
  // Add signal strength
  json.set("wifi_rssi", WiFi.RSSI());
  
  // Send data to Firestore
  String documentPath = "votes/current_session";
  
  if (Firebase.Firestore.createDocument(&fbdo, FIREBASE_PROJECT_ID, "", documentPath.c_str(), json.raw())) {
    Serial.println("Data sent to Firebase successfully!");
    Serial.printf("Vote Count: %d\n", voteCount);
  } else {
    Serial.println("Failed to send data to Firebase");
    Serial.println(fbdo.errorReason());
  }
}

/*
 * Token Status Callback
 * =====================
 * This function is called whenever the Firebase authentication token
 * needs to be refreshed or when there's a status change.
 */
void tokenStatusCallback(FirebaseInfo *info) {
  if (info->token.status == token_status_error) {
    Serial.printf("Token error: %s\n", info->token.error.c_str());
  } else {
    Serial.printf("Token status: %s\n", info->token.status == token_ready ? "ready" : "not ready");
  }
}

/*
 * ALTERNATIVE: SIMPLE VERSION WITH REAL-TIME DATABASE
 * =====================================================
 * If you prefer using Firebase Realtime Database instead of Firestore,
 * use this simplified send function:
 */
/*
void sendVoteDataSimple() {
  // Set the vote count path
  if (Firebase.RTDB.setInt(&fbdo, "/election/vote_count", voteCount)) {
    Serial.println("Vote count updated!");
  } else {
    Serial.println("Failed to update vote count");
    Serial.println(fbdo.errorReason());
  }
}
*/

/*
 * HARDWARE WIRING INSTRUCTIONS
 * =============================
 * 
 * ESP32 Pin Layout:
 * -----------------
 * GPIO 4  -> IR Sensor OUT (or Push Button)
 * GPIO 5  -> Push Button (alternative)
 * GPIO 2  -> LED (Built-in LED on some boards)
 * 3.3V    -> IR Sensor VCC
 * GND     -> IR Sensor GND
 * 
 * IR Sensor Wiring:
 * -----------------
 * VCC (Red)   -> 3.3V ESP32
 * GND (Black) -> GND ESP32
 * OUT (Yellow)-> GPIO 4 ESP32
 * 
 * Push Button Wiring:
 * --------------------
 * One leg      -> GPIO 5 ESP32
 * Other leg    -> GND ESP32
 * (Internal pull-up enabled in code)
 * 
 * LED Wiring (Optional):
 * -----------------------
 * Anode (+)   -> GPIO 2 ESP32 (via 220Ω resistor)
 * Cathode (-) -> GND ESP32
 */
