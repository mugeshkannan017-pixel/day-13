import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

CSV_FILE = "Mobile_Price_Range_100_Records.csv"
CATEGORIES = {0: "Low", 1: "Medium", 2: "High", 3: "Very High"}


@st.cache_resource
def train_model():
    df = pd.read_csv(CSV_FILE).drop_duplicates()
    X = df.drop(columns=["Price_Range"])
    y = df["Price_Range"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = RandomForestClassifier(random_state=42).fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    return model, X, accuracy


st.title("Mobile Price Range Prediction")
model, X, accuracy = train_model()
st.caption(f"Random Forest model. Test accuracy: {accuracy:.0%}")

values = {}
for name in X.columns:
    column = X[name]
    if name in ("4G", "5G"):
        values[name] = 1 if st.checkbox(name, value=True) else 0
    else:
        kind = int if pd.api.types.is_integer_dtype(column) else float
        values[name] = st.number_input(
            name.replace("_", " "),
            min_value=kind(column.min()),
            max_value=kind(column.max()),
            value=kind(column.median()),
        )

if st.button("Predict price range"):
    prediction = int(model.predict(pd.DataFrame([values]))[0])
    st.success(f"Predicted class {prediction}: {CATEGORIES[prediction]}")
