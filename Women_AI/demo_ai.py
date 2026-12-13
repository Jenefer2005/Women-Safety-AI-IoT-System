
import numpy as np
import joblib
from sklearn.ensemble import IsolationForest

print("=" * 45)
print("       WOMEN SAFETY BAND - AI MODULE")
print("=" * 45)

# Generate sample normal sensor readings for training
np.random.seed(42)

training_data = np.column_stack([
    np.random.normal(78, 12, 500),
    np.random.normal(36.8, 0.35, 500),
    np.random.normal(98, 1.2, 500),
    np.random.normal(118, 12, 500)
])

# Train the Isolation Forest model
model = IsolationForest(
    contamination=0.05,
    random_state=42
)

model.fit(training_data)

joblib.dump(model, "women_safety_ai_demo.pkl")

print("\nAI MODEL TRAINED SUCCESSFULLY!")
print("Algorithm: Isolation Forest")
print("Training samples:", len(training_data))

# Sample readings for demonstration
test_readings = [
    {
        "name": "Normal Reading",
        "values": [78, 36.8, 98, 118]
    },
    {
        "name": "Unusual Reading 1",
        "values": [145, 39.5, 82, 180]
    },
    {
        "name": "Unusual Reading 2",
        "values": [125, 38.2, 90, 155]
    }
]

print("\nAI ANALYSIS RESULTS")
print("-" * 45)

for reading in test_readings:
    values = np.array([reading["values"]])

    result = model.predict(values)[0]

    print("\n", reading["name"])
    print("Heart Rate:", values[0][0], "bpm")
    print("Temperature:", values[0][1], "C")
    print("Oxygen:", values[0][2], "%")
    print("Systolic:", values[0][3], "mmHg")

    if result == 1:
        print("AI RESULT: NORMAL PATTERN")
    else:
        print("AI RESULT: UNUSUAL PATTERN - ATTENTION REQUIRED")

print("\nAI ANALYSIS COMPLETED!")
