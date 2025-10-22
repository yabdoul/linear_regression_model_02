import pandas as pd
from sklearn.preprocessing import LabelEncoder
import joblib as jb

# Load test data
test_data = pd.read_csv("test.csv")  
gender_submission =  pd.read_csv("gender_submission.csv")


# Fill missing values
test_data.fillna({
    "Age": test_data["Age"].median(),
    "Fare": test_data["Fare"].median(),
    "Embarked": "S"
}, inplace=True)

# Drop unnecessary columns
test_data.drop(columns=["Cabin", "Name", "Ticket", "PassengerId"], inplace=True)

# Encode categorical columns
le = LabelEncoder()
test_data["Sex"] = le.fit_transform(test_data["Sex"])
test_data["Embarked"] = le.fit_transform(test_data["Embarked"])

# One-hot encode 'Embarked'
test_data = pd.get_dummies(test_data, columns=["Embarked"])

for i in range(0, 3):
    col = f"Embarked_{i}"
    if col in test_data.columns:
        test_data[col] = test_data[col].astype(int)

y_test = gender_submission["Survived"]
x_test = test_data

jb.dump(x_test, "x_test.pkl")
jb.dump(y_test, "y_test.pkl")

print("✅ x_test.pkl and y_test.pkl saved")
