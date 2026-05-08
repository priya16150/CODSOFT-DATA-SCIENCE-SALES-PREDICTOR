from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

try:
    model = joblib.load('model.pkl')
    print("Model loaded successfully!")
except FileNotFoundError:
    print("Error: 'model.pkl' not found. Please run model.py first.")
    model = None

@app.route('/')
def home():
    """Render the main prediction page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle prediction requests from the web form.
    Expects JSON data with TV, Radio, and Newspaper values.
    """
    if model is None:
        return jsonify({'error': 'Model not loaded. Please check server logs.'}), 500
    
    try:
        data = request.get_json()
        
        tv = float(data['tv'])
        radio = float(data['radio'])
        newspaper = float(data['newspaper'])
        
        features = np.array([[tv, radio, newspaper]])
        
        prediction = model.predict(features)[0]
        
        return jsonify({
            'success': True,
            'prediction': round(prediction, 2),
            'input': {
                'tv': tv,
                'radio': radio,
                'newspaper': newspaper
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/predict_form', methods=['POST'])
def predict_form():
    """Handle form submissions from the web page."""
    if model is None:
        return "Model not loaded. Please check server logs.", 500
    
    tv = float(request.form['tv'])
    radio = float(request.form['radio'])
    newspaper = float(request.form['newspaper'])
    
    features = np.array([[tv, radio, newspaper]])
    prediction = model.predict(features)[0]
    
    return render_template('index.html', 
                         prediction=round(prediction, 2),
                         tv=tv, radio=radio, newspaper=newspaper)

if __name__ == '__main__':
    app.run(debug=True)