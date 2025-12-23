import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load the data
iris = load_iris()
X = iris.data
y = iris.target

# Train the model (Random Forest was 1.0 in your notebook)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save it to a file
with open('model.pkl', 'wb') as f:
    pickle.dump({'model': model, 'target_names': iris.target_names}, f)

print("Model saved successfully as model.pkl")