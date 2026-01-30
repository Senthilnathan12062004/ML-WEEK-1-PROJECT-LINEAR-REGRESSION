import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

data = pd.read_csv("salary_list_dataset.csv")
df = pd.DataFrame(data)

X = df[['Years_of_Experience', 'Age', 'Education_Level']]
y = df['Salary']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

b1, b2, b3 = model.coef_
c = model.intercept_

print("Multiple Linear Regression Equation:")
print(f"Salary = {b1:.2f} × Experience + {b2:.2f} × Age + {b3:.2f} × Education + {c:.2f}")

user_experience = float(input("Enter years of experience: "))
user_age = float(input("Enter age: "))
user_education = int(input("Enter education level (1=UG, 2=PG, 3=PhD, 4=Others): "))

user_input_df = pd.DataFrame({
    'Years_of_Experience': [user_experience],
    'Age': [user_age],
    'Education_Level': [user_education]
})

predicted_salary = model.predict(user_input_df)
print(f"Predicted Salary: {predicted_salary[0]:.2f}")

plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.title("Actual vs Predicted Salary (Multiple Linear Regression)")
plt.show()