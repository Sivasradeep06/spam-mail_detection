from flask import Flask, request, jsonify
import joblib

# Create Flask app
app = Flask(__name__)

# Load trained model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/detect", methods=["POST"])
def detect_spam():
    email_text = request.json["email"]

    # Convert text to numbers
    vector = vectorizer.transform([email_text])

    # Predict
    prediction = model.predict(vector)[0]

    result = "SPAM" if prediction == 1 else "NOT SPAM"

    return jsonify({
        "email": email_text,
        "result": result
    })

# Run the app
app.run(debug=True)
