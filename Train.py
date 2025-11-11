import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

#Load Dataset
IBM_Df = pd.read_csv('data/WA_Fn-UseC_-HR-Employee-Attrition.csv')

# Drop Unwanted Columns
IBM_Df = IBM_Df.drop(['EmployeeCount', 'StandardHours', 'Over18','EmployeeNumber'], axis=1)

# Using Label Encoder for object columns it have 2 unique values
Encoder = LabelEncoder()
IBM_Df['Attrition'] = Encoder.fit_transform(IBM_Df['Attrition'])
IBM_Df['Gender'] = Encoder.fit_transform(IBM_Df['Gender'])
IBM_Df['OverTime'] = Encoder.fit_transform(IBM_Df['OverTime'])

# Using One-Hot Encoder for object columns it have more than 2 unique values
IBM_Df = pd.get_dummies(IBM_Df, columns=['BusinessTravel', 'Department', 'EducationField', 'JobRole', 'MaritalStatus'], drop_first=True, dtype=int)


# Separate features and target first
X = IBM_Df.drop('Attrition', axis=1)
y = IBM_Df['Attrition']

# Initialize scaler
scaler = StandardScaler()

# Fit & transform on features only
X_scaled = scaler.fit_transform(X)

IBM_Df = pd.DataFrame(X_scaled, columns=X.columns)
IBM_Df['Attrition'] = y  # add back target column


# Train & Split
# 80% for training and 20% for testing.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Define models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'SVM': SVC(),
    'KNN': KNeighborsClassifier(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

# Train and evaluate each model
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"\n{name}")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

# Find the best model and Save the best model
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print(f"Best Model: {best_model_name}")

# Save model and feature names together
model_bundle = {
    "model": best_model,
    "features": X.columns.tolist()
}

joblib.dump(model_bundle, "model/best_model_bundle.pkl")
print("Saved model and feature names as 'best_model_bundle.pkl'")
