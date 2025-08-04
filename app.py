from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load model and preprocessing objects
model = joblib.load('stress_model.pkl')
scaler = joblib.load('scaler.pkl')
features = joblib.load('features.pkl')
le_dict = joblib.load('label_encoders.pkl')

@app.route('/')
def home():
    return render_template('home.html')  # Landing page
@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/recommendations')
def recommendations():
    return render_template('recommendations.html')


@app.route('/predict-form')
def predict_form():
    return render_template('index.html')  # Form page

@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_data = {}
        for feat in features:
            value = request.form[feat]
            if feat in le_dict:
                value = le_dict[feat].transform([value])[0]
            else:
                value = float(value)
            input_data[feat] = value

        input_df = pd.DataFrame([input_data])
        input_scaled = scaler.transform(input_df)
        pred = model.predict(input_scaled)[0]

        label_map = {0: "Low", 1: "Moderate", 2: "High"}
        label = label_map.get(pred, f"Unknown ({pred})")

        css_class = label.lower()  # For styling result box
        return render_template('index.html', prediction_text=label, css_class=css_class)
    
    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}", css_class="high")

if __name__ == '__main__':
    app.run(debug=True)
