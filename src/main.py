import pandas as pd

from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("data/Students.csv")

# Separate features and target
X = data[["study_hours", "attendance", "previous_score"]]
y = data["exam_score"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training input:")
print(X_train)

print("\nTesting input:")
print(X_test)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

from sklearn.linear_model import LinearRegression

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# New student data
new_student = pd.DataFrame({
    "study_hours": [8],
    "attendance": [90],
    "previous_score": [80]
})

# Predict exam score
prediction = model.predict(new_student)

print("\nPredicted Exam Score:", prediction[0])

from sklearn.metrics import mean_absolute_error, r2_score

# Predict test data
y_pred = model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("MAE:", mae)
print("R2 Score:", r2)

import matplotlib.pyplot as plt

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Exam Scores")
plt.ylabel("Predicted Exam Scores")
plt.title("Actual vs Predicted Scores")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.savefig(
    "results/actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()