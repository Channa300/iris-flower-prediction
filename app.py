
from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

# Create Flask application
app = Flask(__name__)

# Define model folder
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "weightfiles"
)

# Load trained KNN model
model = joblib.load(
    os.path.join(MODEL_PATH, "knn_model.pkl")
)

# Load saved scaler
scaler = joblib.load(
    os.path.join(MODEL_PATH, "scaler.pkl")
)

# Load flower species names
class_names = joblib.load(
    os.path.join(MODEL_PATH, "class_names.pkl")
)

# Load feature names
feature_names = joblib.load(
    os.path.join(MODEL_PATH, "feature_names.pkl")
)


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction page
@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Get values entered by the user
        sepal_length = float(request.form["sepal_length"])
        sepal_width = float(request.form["sepal_width"])
        petal_length = float(request.form["petal_length"])
        petal_width = float(request.form["petal_width"])

        # Create input dataset
        input_data = pd.DataFrame(
            [[
                sepal_length,
                sepal_width,
                petal_length,
                petal_width
            ]],
            columns=feature_names
        )

        # Apply feature scaling
        scaled_data = scaler.transform(input_data)

        # Predict flower species
        prediction = model.predict(scaled_data)

        # Convert numerical label into species name
        predicted_species = class_names[int(prediction[0])]

        # Display prediction
        return render_template(
            "index.html",
            prediction=predicted_species
        )

    except (ValueError, KeyError, TypeError):
        return render_template(
            "index.html",
            error="Please enter valid numerical values."
        )


# Run Flask application
if __name__ == "__main__":
    app.run(debug=True)
