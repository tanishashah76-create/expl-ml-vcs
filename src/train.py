
import os
import yaml
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# 1. Load parameters from params.yaml
with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

# 2. Load dataset
data_path = params["data"]["path"]
df = pd.read_csv(data_path)

# 3. Separate features and target
target_column = params["data"]["target_column"]

X = df.drop(columns=[target_column])
y = df[target_column]

# 4. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=params["training"]["test_size"],
    random_state=params["training"]["random_state"],
    stratify=y
)

# 5. Initialize Random Forest classifier
model = RandomForestClassifier(
    n_estimators=params["model"]["n_estimators"],
    max_depth=params["model"]["max_depth"],
    random_state=params["model"]["random_state"]
)

# 6. Train the model
model.fit(X_train, y_train)

# 7. Evaluate the model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Training Completed!")
print("Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 8. Save the trained model
model_path = params["output"]["model_path"]

os.makedirs(os.path.dirname(model_path), exist_ok=True)

joblib.dump(model, model_path)

print(f"\nModel saved successfully at: {model_path}")
