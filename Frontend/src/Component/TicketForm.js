import React, { useState } from "react";
import "./TicketForm.css";

const TicketForm = () => {
const [formData, setFormData] = useState({
age: "",
gender: "",
product: "",
ticketType: "",
ticketStatus: "",
ticketPriority: "",
ticketChannel: "",
responseDatetime: "",
resolutionDatetime: "",
purchaseDate: "",
});

const [prediction, setPrediction] = useState(null);
const [loading, setLoading] = useState(false);
const [error, setError] = useState(null);

const handleChange = (e) => {
setFormData({ ...formData, [e.target.name]: e.target.value });
};

const handleSubmit = async (e) => {
e.preventDefault();
setLoading(true);
setError(null);
setPrediction(null);

try {
  const response = await fetch("http://127.0.0.1:5000/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(formData),
  });

  const result = await response.json();

  if (response.ok) {
    setPrediction(result.predicted_satisfaction);
  } else {
    setError(result.error || "Something went wrong!");
  }
} catch (err) {
  console.error("Fetch Error:", err);
  setError("Error connecting to backend. Please check if Flask is running.");
} finally {
  setLoading(false);
}


};

return ( <div className="form-wrapper"> <h2>Customer Satisfaction Prediction Form</h2>


  <form onSubmit={handleSubmit}>
    <label>Customer Age</label>
    <input
      type="number"
      name="age"
      min="10"
      max="100"
      required
      onChange={handleChange}
    />

    <label>Customer Gender</label>
    <select name="gender" required onChange={handleChange}>
      <option value="">Select</option>
      <option value="Male">Male</option>
      <option value="Female">Female</option>
      <option value="Other">Other</option>
    </select>

    <label>Product Purchased</label>
    <input type="text" name="product" required onChange={handleChange} />

    <label>Ticket Type</label>
    <select name="ticketType" required onChange={handleChange}>
      <option value="">Select</option>
      <option value="Issue">Issue</option>
      <option value="Query">Query</option>
      <option value="Request">Request</option>
    </select>

    <label>Ticket Status</label>
    <select name="ticketStatus" required onChange={handleChange}>
      <option value="">Select</option>
      <option value="Open">Open</option>
      <option value="Closed">Closed</option>
      <option value="Pending">Pending</option>
    </select>

    <label>Ticket Priority</label>
    <select name="ticketPriority" required onChange={handleChange}>
      <option value="">Select</option>
      <option value="Low">Low</option>
      <option value="Medium">Medium</option>
      <option value="High">High</option>
    </select>

    <label>Ticket Channel</label>
    <select name="ticketChannel" required onChange={handleChange}>
      <option value="">Select</option>
      <option value="Email">Email</option>
      <option value="Phone">Phone</option>
      <option value="Chat">Chat</option>
      <option value="App">App</option>
    </select>

    <label>Response Datetime</label>
    <input
      type="datetime-local"
      name="responseDatetime"
      required
      onChange={handleChange}
    />

    <label>Resolution Datetime</label>
    <input
      type="datetime-local"
      name="resolutionDatetime"
      required
      onChange={handleChange}
    />

    <label>Purchase Date</label>
    <input
      type="date"
      name="purchaseDate"
      required
      onChange={handleChange}
    />

    <button type="submit" disabled={loading}>
      {loading ? "Predicting..." : "Submit"}
    </button>
  </form>

  {/* ✅ Display Results */}
  {prediction && (
    <div className="result-box">
      <h3>🎯 Prediction Result</h3>
      {(() => {
        let label = "";
        let emoji = "";

        if (prediction <= 1) {
          label = "Very Dissatisfied";
          emoji = "😡";
        } else if (prediction <= 2) {
          label = "Dissatisfied";
          emoji = "😕";
        } else if (prediction <= 3) {
          label = "Neutral";
          emoji = "😐";
        } else if (prediction <= 4) {
          label = "Satisfied";
          emoji = "🙂";
        } else {
          label = "Very Satisfied";
          emoji = "😍";
        }

        return (
          <p>
            Predicted Satisfaction: <strong>{label} {emoji}</strong>
            <br />
            <span style={{ color: "#555", fontSize: "0.9rem" }}>
              (Score: {prediction.toFixed(2)})
            </span>
          </p>
        );
      })()}
    </div>
  )}

  {error && (
    <div className="error-box">
      <p>{error}</p>
    </div>
  )}
</div>


);
};

export default TicketForm;
