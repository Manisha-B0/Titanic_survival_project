import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Ensure results folder exists
os.makedirs("results", exist_ok=True)

# Load dataset
data = pd.read_csv(r"C:\Users\MANISHA MAADEPlli\Downloads\titanic_survival_prediction_project\Titanic-Dataset.csv", encoding='latin1')

# Basic preprocessing
data = data.dropna(subset=["Age", "Sex", "Fare", "Survived"], how='any')
data["Sex"] = data["Sex"].map({"male": 0, "female": 1})

# Feature selection
X = data[["Pclass", "Sex", "Age", "Fare"]]
y = data["Survived"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluate model
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

# Save evaluation report
with open("results/evaluation.txt", "w") as f:
    f.write(f"Model Accuracy: {acc:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(report)

# Save model
joblib.dump(model, "results/model.pkl")

# Save confusion matrix plot
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Not Survived", "Survived"], yticklabels=["Not Survived", "Survived"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png")
plt.close()

print("✅ Model training completed successfully!")
print(f"Accuracy: {acc:.2f}")
print("Results saved in 'results/' folder.")
