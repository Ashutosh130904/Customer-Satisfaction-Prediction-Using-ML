from flask import Flask, request, jsonify
from datetime import datetime
import numpy as np
import joblib
from flask_cors import CORS

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# Load trained model and scaler
model = joblib.load("prediction.pkl")
scaler = joblib.load("scaler.pkl")

# Encode categorical data (same mapping used during training)
encode_map = {
    "gender": {"Male": 0, "Female": 1, "Other": 2},
    "ticketType": {"Issue": 0, "Query": 1, "Request": 2},
    "ticketStatus": {"Open": 0, "Closed": 1, "Pending": 2},
    "ticketPriority": {"Low": 0, "Medium": 1, "High": 2},
    "ticketChannel": {"Email": 0, "Phone": 1, "Chat": 2, "App": 3}
}

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Parse datetime fields
        response_dt = datetime.strptime(data['responseDatetime'], "%Y-%m-%dT%H:%M")
        resolution_dt = datetime.strptime(data['resolutionDatetime'], "%Y-%m-%dT%H:%M")
        purchase_dt = datetime.strptime(data['purchaseDate'], "%Y-%m-%d")

        # Extract datetime parts
        response_year, response_month, response_day, response_hour = (
            response_dt.year, response_dt.month, response_dt.day, response_dt.hour
        )
        resolution_year, resolution_month, resolution_day, resolution_hour = (
            resolution_dt.year, resolution_dt.month, resolution_dt.day, resolution_dt.hour
        )
        purchase_year, purchase_month, purchase_day = (
            purchase_dt.year, purchase_dt.month, purchase_dt.day
        )

        # Encode categorical fields
        gender = encode_map["gender"].get(data["gender"], 0)
        ticket_type = encode_map["ticketType"].get(data["ticketType"], 0)
        ticket_status = encode_map["ticketStatus"].get(data["ticketStatus"], 0)
        ticket_priority = encode_map["ticketPriority"].get(data["ticketPriority"], 0)
        ticket_channel = encode_map["ticketChannel"].get(data["ticketChannel"], 0)

        # Convert product name to numeric hash
        product = hash(data["product"]) % 1000

        # Create input array in the same order as training
        features = np.array([[
            float(data["age"]), gender, product,
            ticket_type, ticket_status, ticket_priority, ticket_channel,
            response_year, response_month, response_day, response_hour,
            resolution_year, resolution_month, resolution_day, resolution_hour,
            purchase_year, purchase_month, purchase_day
        ]], dtype=float)

        # Apply scaling
        features_scaled = scaler.transform(features)

        # Predict satisfaction
        prediction = model.predict(features_scaled)

        return jsonify({"predicted_satisfaction": float(prediction[0])})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)
