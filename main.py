
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load data
df = pd.read_csv("data.csv")
print(df.head())   # ✅ check data load ho raha hai ya nahi

X = df[["age", "salary"]]
y = df["purchased"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Custom input
age = int(input("Enter age: "))
salary = int(input("Enter salary: "))

input_data = np.array([[age, salary]])
input_data = scaler.transform(input_data)

result = model.predict(input_data)

if result[0] == 1:
    print("Customer will purchase")
else:
    print("Customer will not purchase")
