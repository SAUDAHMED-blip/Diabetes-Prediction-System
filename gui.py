import tkinter as tk
from tkinter import messagebox
import pickle
import numpy as np

data = pickle.load(open("diabetes_model.pkl", "rb"))
model = data["model"]
scaler = data["scaler"]

def predict():
    try:
      
        pregnancies = float(var_pregnancies.get())
        glucose = float(var_glucose.get())
        blood_pressure = float(var_bp.get())
        skin_thickness = float(var_skin.get())
        insulin = float(var_insulin.get())
        bmi = float(var_bmi.get())
        dpf = float(var_dpf.get())
        age = float(var_age.get())

    
        user_input = np.array([[pregnancies, glucose, blood_pressure,
                                skin_thickness, insulin, bmi, dpf, age]])

       
        user_scaled = scaler.transform(user_input)

    
        result = model.predict(user_scaled)[0]
        prob = model.predict_proba(user_scaled)[0][1] 

        
        message = f"Diabetes Probability: {prob*100:.2f}%\n"
        if result == 1:
            message += "⚠ HIGH chance of Diabetes"
        else:
            message += "✔ LOW chance of Diabetes"

        messagebox.showinfo("Prediction Result", message)

    except Exception as e:
        messagebox.showerror("Error", f"Invalid input! {e}")


root = tk.Tk()
root.title("Diabetes Prediction System")
root.geometry("500x650")

tk.Label(root, text="Diabetes Prediction System", font=("Arial", 16, "bold")).pack(pady=10)

frame = tk.Frame(root)
frame.pack(pady=10)

pregnancies_options = list(range(0, 21))
glucose_options = list(range(50, 201, 5))
bp_options = list(range(30, 141, 5))
skin_options = list(range(0, 101, 5))
insulin_options = list(range(0, 901, 10))
bmi_options = [round(x * 0.5, 1) for x in range(0, 81)]
dpf_options = [round(x * 0.01, 2) for x in range(0, 101)]
age_options = list(range(10, 101))

var_pregnancies = tk.StringVar(root)
var_glucose = tk.StringVar(root)
var_bp = tk.StringVar(root)
var_skin = tk.StringVar(root)
var_insulin = tk.StringVar(root)
var_bmi = tk.StringVar(root)
var_dpf = tk.StringVar(root)
var_age = tk.StringVar(root)

var_pregnancies.set(pregnancies_options[0])
var_glucose.set(glucose_options[0])
var_bp.set(bp_options[0])
var_skin.set(skin_options[0])
var_insulin.set(insulin_options[0])
var_bmi.set(bmi_options[0])
var_dpf.set(dpf_options[0])
var_age.set(age_options[0])


labels = ["Pregnancies", "Glucose Level", "Blood Pressure", "Skin Thickness",
          "Insulin Level", "BMI", "Diabetes Pedigree Function (DPF)", "Age"]
variables = [var_pregnancies, var_glucose, var_bp, var_skin, var_insulin, var_bmi, var_dpf, var_age]
options = [pregnancies_options, glucose_options, bp_options, skin_options,
           insulin_options, bmi_options, dpf_options, age_options]

for lbl, var, opt in zip(labels, variables, options):
    tk.Label(frame, text=lbl).pack()
    tk.OptionMenu(frame, var, *opt).pack(pady=3)

btn = tk.Button(root, text="Run Prediction", font=("Arial", 14), bg="green", fg="white", command=predict)
btn.pack(pady=20)

root.mainloop()
