from flask import Flask, request, jsonify, render_template
from house_prediction import predict_house_price
import pandas as pd
import tempfile
import os

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index_page.html')

@app.route('/documentation')
def documentation():
    return render_template('documentation.html')

@app.route('/predict')
def predict_form():
    return render_template('predict.html')

@app.route('/api/house/predict', methods=['POST'])
def api_house_predict():
    if request.content_type.startswith('application/json'):
        # JSON input
        data = request.get_json()
        try:
            features = [data['area'], data['bedrooms'], data['age']]
            # Use custom dataset if provided, otherwise use default
            dataset_path = data.get('dataset', 'house_prices.csv')
            price = predict_house_price(features, dataset_path)
            return jsonify({"predicted_price": price})
        except Exception as e:
            return jsonify({"error": str(e)}), 400
    elif request.content_type.startswith('multipart/form-data'):
        # File upload with optional manual inputs
        file = request.files.get('file')
        
        # Get manual input parameters if provided
        area = request.form.get('area')
        bedrooms = request.form.get('bedrooms')
        age = request.form.get('age')
        
        results = []
        temp_file_path = None
        
        try:
            # Determine which dataset to use for training
            if file and file.filename != '':
                # Save uploaded file temporarily to use as training dataset
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.csv')
                temp_file_path = temp_file.name
                file.save(temp_file_path)
                training_dataset = temp_file_path
            else:
                # Use default file if no file is uploaded
                training_dataset = "house_prices.csv"
            
            # Check if manual inputs are provided
            if area and bedrooms and age:
                # Single prediction with manual inputs
                features = [float(area), int(bedrooms), int(age)]
                price = predict_house_price(features, training_dataset)
                results.append({
                    "features": features,
                    "predicted_price": price
                })
            else:
                raise ValueError("Manual input parameters 'area', 'bedrooms', and 'age' are required for prediction.")
            # Clean up temporary file
            if temp_file_path and os.path.exists(temp_file_path):
                os.remove(temp_file_path)
            
            # Return single result or array based on input
            if len(results) == 1:
                return jsonify({"predicted_price": results[0]["predicted_price"]})
            else:
                return jsonify(results)
                
        except Exception as e:
            # Clean up on error
            if temp_file_path and os.path.exists(temp_file_path):
                os.remove(temp_file_path)
            return jsonify({"error": str(e)}), 400
    else:
        return jsonify({"error": "Unsupported Content-Type"}), 400

if __name__ == '__main__':
    app.run(debug=True)