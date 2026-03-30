# ================================
# Customer Churn - EDA Notebook
# ================================

# 1. Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Style
sns.set(style="whitegrid")

# 2. Load Dataset
df = pd.read_csv("data.csv")

print("First 5 rows:")
print(df.head())

# 3. Basic Information
print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# 4. Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# 5. Data Cleaning (if needed)
# Convert categorical to numeric
df['contract_type'] = df['contract_type'].map({'Monthly': 0, 'Yearly': 1})

# 6. Exploratory Data Analysis (EDA)

# Churn Distribution
plt.figure()
sns.countplot(x='churn', data=df)
plt.title("Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.show()

# Monthly Charges vs Churn
plt.figure()
sns.boxplot(x='churn', y='monthly_charges', data=df)
plt.title("Monthly Charges vs Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")
plt.show()

# Age Distribution
plt.figure()
sns.histplot(df['age'], kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

# Tenure vs Churn
plt.figure()
sns.boxplot(x='churn', y='tenure', data=df)
plt.title("Tenure vs Churn")
plt.xlabel("Churn")
plt.ylabel("Tenure")
plt.show()

# Correlation Heatmap
plt.figure()
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

# 7. Observations (print basic insights)
print("\nBasic Observations:")
print("- Check if higher monthly charges lead to churn")
print("- Analyze tenure impact on churn")
print("- Look at correlation values for important features")

print("\nEDA Completed Successfully ✅")