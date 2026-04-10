import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import os

os.makedirs("models", exist_ok=True)

data = pd.read_csv("data/data_core.csv")

soil_encoder = LabelEncoder()
crop_encoder = LabelEncoder()
fert_encoder = LabelEncoder()

data["Soil Type"] = soil_encoder.fit_transform(data["Soil Type"])
data["Crop Type"] = crop_encoder.fit_transform(data["Crop Type"])
data["Fertilizer Name"] = fert_encoder.fit_transform(data["Fertilizer Name"])

joblib.dump(soil_encoder, "models/soil_encoder.pkl")
joblib.dump(crop_encoder, "models/crop_encoder.pkl")
joblib.dump(fert_encoder, "models/fert_encoder.pkl")

# Crop model
X_crop = data[[
    "Temparature",
    "Humidity",
    "Moisture",
    "Soil Type",
    "Nitrogen",
    "Potassium",
    "Phosphorous"
]]

y_crop = data["Crop Type"]

X_train, X_test, y_train, y_test = train_test_split(X_crop, y_crop, test_size=0.2, random_state=42)

crop_model = XGBClassifier(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=5,
    objective="multi:softmax",
    eval_metric="mlogloss"
)

crop_model.fit(X_train, y_train)
joblib.dump(crop_model, "models/crop_model.pkl")

# Fertilizer model
X_fert = data[[
    "Nitrogen",
    "Potassium",
    "Phosphorous",
    "Crop Type"
]]

y_fert = data["Fertilizer Name"]

X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(X_fert, y_fert, test_size=0.2, random_state=42)

fert_model = XGBClassifier(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=5,
    objective="multi:softmax",
    eval_metric="mlogloss"
)

fert_model.fit(X_train_f, y_train_f)
joblib.dump(fert_model, "models/fert_model.pkl")

print("✅ Models trained and saved successfully")