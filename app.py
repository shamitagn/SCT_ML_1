from flask import Flask, render_template, request
import pickle
import numpy as np
import datetime

app = Flask(__name__)

# Load the trained model
model = pickle.load(open('model.pkl', 'rb'))

# Store prediction history in memory
history = []

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    area = int(request.form['area'])
    bedrooms = int(request.form['bedrooms'])
    bathrooms = int(request.form['bathrooms'])
    
    features = np.array([[area, bedrooms, bathrooms]])
    prediction = model.predict(features)[0]
    prediction = round(prediction, 2)

    # Extra values for chart (±10%)
    prediction_high = round(prediction * 1.1, 2)
    prediction_low = round(prediction * 0.9, 2)

    # Save prediction to history
    history.append({
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "price": prediction,
        "time": datetime.datetime.now().strftime("%d %b %Y %H:%M")
    })

    return render_template(
        'result.html',
        prediction=prediction,
        prediction_high=prediction_high,
        prediction_low=prediction_low
    )

@app.route('/history')
def show_history():
    return render_template('history.html', history=history)

if __name__ == "__main__":
    app.run(debug=True)
