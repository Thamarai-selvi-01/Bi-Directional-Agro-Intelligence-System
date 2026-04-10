import joblib
import numpy as np
import shap

# Load encoders
soil_encoder = joblib.load("models/soil_encoder.pkl")
crop_encoder = joblib.load("models/crop_encoder.pkl")
fert_encoder = joblib.load("models/fert_encoder.pkl")

# Load models
crop_model = joblib.load("models/crop_model.pkl")
fert_model = joblib.load("models/fert_model.pkl")

# SHAP explainer
explainer = shap.TreeExplainer(crop_model)

def explain_with_shap(input_data):
    feature_names = ["Temperature", "Humidity", "Moisture", "Soil Type", "Nitrogen", "Potassium", "Phosphorous"]
    shap_values = explainer.shap_values(input_data)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    values = np.array(shap_values).flatten()
    contributions = list(zip(feature_names, values))
    contributions = sorted(contributions, key=lambda x: abs(x[1]), reverse=True)
    top = contributions[:3]
    explanation = "Recommended because " + ", ".join(
        [f"{f} increased suitability" if v>0 else f"{f} decreased suitability" for f,v in top]
    ) + "."
    return explanation

def recommend_crop_and_fertilizer(temp, hum, moist, soil, n, k, p):
    # Encode soil
    soil_enc = soil_encoder.transform([soil])[0]

    # Crop input
    crop_input = [[temp, hum, moist, soil_enc, n, k, p]]

    # Predict crop
    crop_pred = crop_model.predict(crop_input)[0]
    crop_name = crop_encoder.inverse_transform([crop_pred])[0]

    # SHAP explanation
    explanation = explain_with_shap(crop_input)

    # Fertilizer input (2-stage)
    fert_input = [[temp, hum, moist, soil_enc, n, k, p, crop_pred]]

    fert_pred = fert_model.predict(fert_input)[0]
    fert_name = fert_encoder.inverse_transform([fert_pred])[0]

    # Confidence
    prob = fert_model.predict_proba(fert_input)
    confidence = round(np.max(prob)*100,2)

    return crop_name, fert_name, explanation, confidence