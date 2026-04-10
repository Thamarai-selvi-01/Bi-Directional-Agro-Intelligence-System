from flask import Flask, render_template, request
from predict import recommend_crop_and_fertilizer

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def home():
    crop = None
    fertilizer = None
    explanation = None
    confidence = None

    if request.method == 'POST':
        try:
            temperature = float(request.form['temperature'])
            humidity = float(request.form['humidity'])
            moisture = float(request.form['moisture'])
            soil_type = request.form['soil_type']

            nitrogen = float(request.form['nitrogen'])
            potassium = float(request.form['potassium'])
            phosphorous = float(request.form['phosphorous'])

            crop, fertilizer, explanation, confidence = recommend_crop_and_fertilizer(
                temperature, humidity, moisture, soil_type, nitrogen, potassium, phosphorous
            )

        except Exception as e:
            print("❌ Model error:", e)

    return render_template(
        'index.html',
        crop=crop,
        fertilizer=fertilizer,
        explanation=explanation,
        confidence=confidence
    )

if __name__ == "__main__":
    app.run(debug=True)