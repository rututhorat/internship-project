from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open('model/fraud_model.pkl', 'rb'))
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        amount = float(request.form['amount'])
        trans_type = request.form['type'].upper().strip()
        oldbalance = float(request.form['oldbalanceOrg'])
        newbalance = float(request.form['newbalanceOrig'])

        # ✅ Only check for negative values
        if amount < 0 or oldbalance < 0 or newbalance < 0:
            return render_template('index.html', prediction=None, error="❌ Negative values are not allowed.")

        # ✅ Default to 'TRANSFER' if unknown type
        type_mapping = {'CASH_OUT': 0, 'TRANSFER': 1, 'CASH_IN': 2, 'DEBIT': 3, 'PAYMENT': 4}
        type_encoded = type_mapping.get(trans_type, type_mapping['TRANSFER'])

        features = np.array([[amount, type_encoded, oldbalance, newbalance]])
        prediction = model.predict(features)
        result = '🚨 Fraud Transaction' if prediction[0] == 1 else '✅ Not Fraud Transaction'

        return render_template('index.html', prediction=result, error=None)

    except ValueError:
        return render_template('index.html', prediction=None, error="❌ Please enter valid numeric inputs.")
if __name__ == "__main__":
    app.run(debug=True)
