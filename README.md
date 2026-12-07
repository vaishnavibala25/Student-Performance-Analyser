# Student Performance Analyser

## Overview
A beginner-friendly Machine Learning project that predicts students' exam scores based on study hours, attendance, and previous academic performance.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Machine Learning Algorithm
Linear Regression (Supervised Learning)

## Features
- Student dataset loading and analysis
- Feature and target separation
- Training and testing data splitting
- Linear Regression model training
- Exam score prediction
- Model evaluation using MAE and R² score
- Actual vs Predicted score visualization

## Evaluation
The model is evaluated using:
- Mean Absolute Error (MAE)
- R² Score

## Results

The following graph compares actual exam scores
with the scores predicted by the Linear Regression model.

![Actual vs Predicted Scores](results/actual_vs_predicted.png)

## How to Run

1. Clone the repository.
2. Install dependencies:

   `pip install -r requirements.txt`

3. Run the project:

   `python src/main.py`

## Dataset
Contains sample, manually created student records for learning and demonstration purposes. It is not real student data.

## Learning Outcomes
- Understanding supervised learning
- Understanding regression
- Training and testing ML models
- Making predictions
- Evaluating model performance