from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import pickle

data = pd.read_csv('fraud_data.csv')
X = data[['amount', 'type', 'oldbalanceOrg', 'newbalanceOrig']]
y = data['isFraud']

model = RandomForestClassifier()
model.fit(X, y)

with open('model/fraud_model.pkl', 'wb') as f:
    pickle.dump(model, f)