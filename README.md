# 🚀 IBM HR Employee Attrition Prediction – Machine Learning Project

This project predicts whether an employee will leave the company using various Machine Learning models.
The IBM HR Attrition dataset is used for training, evaluating, and deploying a classification model.

## 📌 Project Overview

Employee attrition is a major problem for companies, increasing recruitment and training costs.
This project builds a predictive ML model to identify employees likely to leave based on HR data.

The workflow includes:

✔ Data Understanding
✔ Data Cleaning & Preprocessing
✔ Exploratory Data Analysis
✔ Model Training & Comparison
✔ Selecting the Best Model
✔ Deployment using Streamlit

🗂 Dataset Information

Dataset: IBM HR Employee Attrition Dataset

Total Rows: 1470

Target Column: Attrition

Features include:
- Age
- Gender
- Job Role
- Monthly Income
- Job Satisfaction
- Environment Satisfaction
- OverTime
- YearsAtCompany and many more…

## 🧹 Data Cleaning Steps
- Removed irrelevant columns: EmployeeCount, StandardHours, Over18, EmployeeNumber
- No missing values in dataset
- Label Encoding: Attrition, Gender, OverTime
- **One-Hot Encoding:** BusinessTravel, Department, EducationField, JobRole, MaritalStatus
- Scaled numerical features using StandardScaler

## 📊 Exploratory Data Analysis

**Key findings from EDA:**
- Employees working OverTime have higher attrition
- Lower Monthly Income increases chance of leaving
- Low Job Satisfaction & Environment Satisfaction influence attrition
- Younger employees tend to leave more often

**Used visualizations:**
- ✔ Countplots
- ✔ Boxplots
- ✔ Barplot
- ✔ Heatmap

## 🤖 Machine Learning Models Used

**The following classification models were trained:**

- Logistic Regression
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- XGBoost
- Evaluation metrics: Accuracy, Precision, Recall, F1-Score, Confusion Matrix

## 🏆 Best Model Selection
All models were compared and the best model was chosen based on accuracy and stability.

**Best Performing Models:**
- 🔥 Random Forest
- 🔥 XGBoost

**The selected model was saved using:**
- best_model.pkl

## 🌐 Model Deployment (Streamlit)
- A Streamlit web application is created to predict employee attrition.

``` bash
Run the app locally
streamlit run app.py
```

**The UI accepts key features like:**

- Age
- Monthly Income
- Job Level
- Job Satisfaction
- Environment Satisfaction
- OverTime
- Years at Company
- Work Life Balance and predicts Attrition: Yes / No

## 📁 Project Structure

**📦 IBM-HR-Attrition-ML-Project**

``` bash
│── train.py
│── app.py
│── best_model.pkl
│── model_features.pkl
│── data/
│    └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│── presentation/
│    └── Project_Presentation.pptx
│── Documentation/
│    └── Documentation.docx
│── README.md
```

## 💡 Conclusion

This project demonstrates how machine learning can effectively predict employee attrition and assist HR teams in making data-driven decisions.
Key factors like OverTime, MonthlyIncome, JobSatisfaction, and WorkLifeBalance strongly influence attrition.

## 🚀 Future Enhancements

- Add more HR datasets
- Implement SHAP for feature explainability
- Create a full HR analytics dashboard
- Deploy on cloud (AWS / Render / Streamlit Cloud)

## 🙌 Thank You

Feel free to ask any questions or contribute to improvements!
