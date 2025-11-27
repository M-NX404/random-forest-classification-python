# file: work3.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -------------------------------------------------
# LOAD CSV
# -------------------------------------------------
csv_path = "dataset.csv"   # your dataset file
df = pd.read_csv(csv_path)

print("Dataset loaded successfully!")
print(df.head())

# -------------------------------------------------
# SPLIT FEATURES & LABEL
# -------------------------------------------------
X = df.drop(columns=["label"])   # all columns except target
y = df["label"]                  # target column

# -------------------------------------------------
# TRAIN / TEST SPLIT
# -------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------------------------
# RANDOM FOREST MODEL
# -------------------------------------------------
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    random_state=42
)

model.fit(X_train, y_train)
print("\nModel training complete!")

# -------------------------------------------------
# PREDICT
# -------------------------------------------------
y_pred = model.predict(X_test)

# -------------------------------------------------
# EVALUATION
# -------------------------------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# -------------------------------------------------
# SAMPLE PREDICTION
# -------------------------------------------------
print("\nSample Prediction:")
print("Input:", X_test.iloc[0])
print("Predicted Label:", model.predict([X_test.iloc[0]])[0])
print("Actual Label:", y_test.iloc[0])
