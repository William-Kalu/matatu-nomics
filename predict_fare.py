import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import joblib
import os

def train_model():
    if not os.path.exists("data/final_dataset.csv"):
        print("Error: Run feature_engineering.py first!")
        return

    df = pd.read_csv("data/final_dataset.csv")
    
    # Categorical encoding for routes
    le = LabelEncoder()
    df['route_encoded'] = le.fit_transform(df['route'])
    
    # Prepare features and target
    X = df[['route_encoded', 'is_peak', 'is_rainy', 'day_of_week']]
    y = df['price']
    
    print("Fitting model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Persistence
    if not os.path.exists("models"):
        os.makedirs("models")
    joblib.dump(model, "models/fare_model.pkl")
    joblib.dump(le, "models/route_encoder.pkl")
    print("Model persisted to models/")
    return model, le

def predict_fare(route_name, is_peak, is_rainy, day_of_week):
    try:
        model = joblib.load("models/fare_model.pkl")
        le = joblib.load("models/route_encoder.pkl")
        
        # Encode the input route
        route_encoded = le.transform([route_name])[0]
        
        prediction = model.predict([[route_encoded, is_peak, is_rainy, day_of_week]])
        return round(prediction[0])
    except Exception as e:
        print(f"Prediction Error: {e}")
        return None

if __name__ == "__main__":
    train_model()
    
    print("\n--- TEST PREDICTION ---")
    test_route = "Rongai"
    print(f"Predicting fare for {test_route} (Peak: Yes, Rain: Yes)...")
    price = predict_fare(test_route, 1, 1, 0)
    if price:
        print(f"Estimated Fare: Ksh {price}")
