import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

# Load dataset
data = pd.read_csv("dataset/parking_dataset.csv")

# Convert timestamp to datetime
data['timestamp'] = pd.to_datetime(data['timestamp'])

# Extract useful features
data['hour'] = data['timestamp'].dt.hour
data['day'] = data['timestamp'].dt.dayofweek

# Input features
X = data[['hour','day']]

# Target variable
y = data['occupancy']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor()

model.fit(X_train, y_train)

print("Model trained successfully")

# Save model
joblib.dump(model, "parking_model.pkl")

print("Model saved as parking_model.pkl")