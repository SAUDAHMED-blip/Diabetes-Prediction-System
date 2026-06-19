
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle

df = pd.read_csv("cleaned_diabetes.csv")

cols_to_fix = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

for col in cols_to_fix:
    df[col] = df[col].replace(0, df[col].median())

plt.figure(figsize=(6,4))
sns.countplot(x="Outcome", data=df)
plt.title("Diabetes Outcome Distribution")
plt.show()

plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=70, stratify=y
)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=30,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42
)

model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print("Improved Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n", classification_report(y_test, y_pred))


feature_importances = pd.Series(model.feature_importances_, index=X.columns)
feature_importances = feature_importances.sort_values(ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x=feature_importances, y=feature_importances.index)
plt.title("Feature Importance")
plt.show()


with open("diabetes_model.pkl", "wb") as file:
    pickle.dump({"model": model, "scaler": scaler}, file)

print("\nModel and scaler saved successfully!")



print("\n========== Diabetes Prediction (User Input) ==========\n")

try:
    pregnancies = float(input("Enter number of Pregnancies: "))
    glucose = float(input("Enter Glucose Level: "))
    blood_pressure = float(input("Enter Blood Pressure: "))
    skin_thickness = float(input("Enter Skin Thickness: "))
    insulin = float(input("Enter Insulin Level: "))
    bmi = float(input("Enter BMI: "))
    dpf = float(input("Enter Diabetes Pedigree Function (DPF): "))
    age = float(input("Enter Age: "))

    
    user_data = [[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]]

    
    user_scaled = scaler.transform(user_data)

   
    result = model.predict(user_scaled)[0]
    prob = model.predict_proba(user_scaled)[0][1]  

   
    print("\nProbability of Diabetes: {:.2f}%".format(prob * 100))

    if result == 1:
        print("⚠ HIGH chance of Diabetes — Please consult a doctor.")
    else:
        print("✔ LOW chance of Diabetes")

except Exception as e:
    print("Error:", e)
    print("Please enter valid numeric values!")
