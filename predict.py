import joblib

# Load the trained model
model = joblib.load("parking_model.pkl")

# Example input: hour and day
hour = 18   # 6 PM
day = 4     # Friday

prediction = model.predict([[hour, day]])

print("Predicted occupancy:", int(prediction[0]))

capacity = 100
free_spaces = capacity - int(prediction[0])

print("Predicted free spaces:", free_spaces)