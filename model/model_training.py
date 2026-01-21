import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


def main():
    # 1. Load dataset
    df = pd.read_csv("titanic.csv")  # ensure file is in same folder

    # 2. Select allowed features
    selected_features = ["Pclass", "Sex", "Age", "Fare", "Embarked"]
    X = df[selected_features]
    y = df["Survived"]

    # 3a. Handle missing values
    X["Age"].fillna(X["Age"].median(), inplace=True)
    X["Embarked"].fillna(X["Embarked"].mode()[0], inplace=True)

    # 3b. Encode categorical variables
    le_sex = LabelEncoder()
    le_embarked = LabelEncoder()

    X["Sex"] = le_sex.fit_transform(X["Sex"])
    X["Embarked"] = le_embarked.fit_transform(X["Embarked"])

    # 3c. Feature scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 4. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # 5. Train model (Logistic Regression)
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # 6. Evaluate model
    y_pred = model.predict(X_test)
    print("Classification Report")
    print("---------------------")
    print(classification_report(y_test, y_pred))

    # 7. Save model
    with open("titanic_survival_model.pkl", "wb") as file:
        pickle.dump((model, scaler, le_sex, le_embarked), file)

    print("\nModel saved as titanic_survival_model.pkl")

    # 8. Reload model and test prediction
    with open("titanic_survival_model.pkl", "rb") as file:
        loaded_model, loaded_scaler, _, _ = pickle.load(file)

    sample = np.array([[3, 1, 22, 7.25, 2]])  # sample input
    sample_scaled = loaded_scaler.transform(sample)
    prediction = loaded_model.predict(sample_scaled)

    result = "Survived" if prediction[0] == 1 else "Did Not Survive"
    print("Reloaded model prediction:", result)


if __name__ == "__main__":
    main()
