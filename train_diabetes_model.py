import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
data = pd.read_csv("datasets/diabetes.csv")

# Separate features and target
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# Create model
model = LogisticRegression(max_iter=1000)

# Train model
model.fit(X_train, y_train)

# Prediction
X_test_prediction = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, X_test_prediction)

print("Model Accuracy:", accuracy)

# Save model
filename = "saved_models/diabetes_model.sav"

pickle.dump(model, open(filename, "wb"))

print("Model saved successfully!")