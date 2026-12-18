from flask import Flask,request,jsonify,render_template
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
application = Flask(__name__)
app=application

#import the models
rig_model = pickle.load(open('models/regressor.pkl', 'rb'))
standard_scaler = pickle.load(open('models/scaler.pkl', 'rb'))



@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == "POST":
        feature_names = [
            'Temperature', 'RH', 'Ws', 'Rain', 'FFMC',
            'DMC', 'ISI', 'Classes', 'Region'
        ]
        try:
            values = [float(request.form[name]) for name in feature_names]
            if not np.all(np.isfinite(values)):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            return render_template(
                'homes.html',
                error='Please enter a valid number for all fields.'
            )

        df = pd.DataFrame([values], columns=feature_names)
        df_scaled = standard_scaler.transform(df)
        prediction = rig_model.predict(df_scaled)
        return render_template(
            'homes.html',
            prediction=prediction[0]
        )
    else:
        return render_template('homes.html')


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)