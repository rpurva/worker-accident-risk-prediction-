# ==========================================================
# Worker Safety Accident Risk Prediction System
# Author: Purva
# Date: 14/02/2026

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


# 1. Output Folder

os.makedirs('outputs', exist_ok=True)


# 2. For Loading Dataset

try:
    df = pd.read_csv('worker_safety_dataset.csv')
    print("Dataset loaded successfully!\n")
except FileNotFoundError:
    print("Dataset file not found. Please check the file path!!.")
    exit()

print("First 5 rows of dataset:")
print(df.head())


# 3. Data Exploration

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# To drop missing values (basic approach)
df = df.dropna()


# 4. Data Preprocessing

# Converting categorical features to numeric
df['Safety_Training'] = df['Safety_Training'].map({'Yes':1,'No':0})
df['Safety_Gear_Used'] = df['Safety_Gear_Used'].map({'Yes':1,'No':0})
df['Shift'] = df['Shift'].map({'Day':0,'Night':1})
df['Machine_Risk_Level'] = df['Machine_Risk_Level'].map({'Low':0,'Medium':1,'High':2})
df['Accident_Risk'] = df['Accident_Risk'].map({'Low':0,'Medium':1,'High':2})

# Features & Target
X = df.drop('Accident_Risk', axis=1)
y = df['Accident_Risk']


# 5. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# 6.For Model Training

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42
)

model.fit(X_train, y_train)


# 7. Model Evaluation

y_pred = model.predict(X_test)

train_accuracy = model.score(X_train, y_train)
test_accuracy = accuracy_score(y_test, y_pred)

print("\n================ MODEL PERFORMANCE ================")
print(f"Train Accuracy: {train_accuracy:.4f}")
print(f"Test Accuracy : {test_accuracy:.4f}")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Cross Validation
cv_scores = cross_val_score(model, X, y, cv=5)
print(f"\nCross-Validation Accuracy: {np.mean(cv_scores):.4f}")


# 8. Feature Importance Analysis

importances = model.feature_importances_
feature_names = X.columns

feat_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print("\nFeature Importance Ranking:")
print(feat_df)

plt.figure(figsize=(8,5))
sns.barplot(x='Importance', y='Feature', data=feat_df)
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig('outputs/feature_importance.png')
plt.show()


# 9. Visualization for Presentation


# Risk Distribution
risk_counts = df['Accident_Risk'].map({0:'Low',1:'Medium',2:'High'}).value_counts()

plt.figure(figsize=(6,4))
risk_counts.plot(kind='bar', color=['green','orange','red'])
plt.title('Accident Risk Distribution')
plt.xlabel('Risk Level')
plt.ylabel('Number of Workers')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('outputs/risk_distribution.png')
plt.show()

# Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Low','Medium','High'],
            yticklabels=['Low','Medium','High'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png')
plt.show()


# 10. To Save Model

joblib.dump(model, 'outputs/worker_safety_model.pkl')
print("\n Model saved successfully!")

# 11. Sample Worker Prediction

sample_worker = pd.DataFrame({
    'Age':[25],
    'Experience_Years':[1],
    'Work_Hours_Per_Day':[12],
    'Safety_Training':[0],
    'Safety_Gear_Used':[0],
    'Machine_Risk_Level':[2],
    'Previous_Incidents':[1],
    'Shift':[1]
})

pred = model.predict(sample_worker)
risk_map = {0:'Low',1:'Medium',2:'High'}

print("\nSample Worker Prediction Result:")
print("Predicted Risk Level:", risk_map[pred[0]])

# To Save prediction
sample_worker['Predicted_Risk'] = risk_map[pred[0]]
sample_worker.to_csv('outputs/sample_prediction.csv', index=False)

print("\n Project Execution Completed Successfully!")
