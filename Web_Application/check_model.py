
from pathlib import Path
import joblib
from tensorflow.keras.models import load_model

model_folder = Path(__file__).resolve().parent.parent / "Models" / "Transaction"

model = load_model(
    model_folder / "fraud_detection_deep_learning_model.keras"
)

scaler = joblib.load(model_folder / "scaler.pkl")
encoders = joblib.load(model_folder / "encoders.pkl")
features = joblib.load(model_folder / "feature_columns.pkl")

print("Model loaded successfully!")
print("Model input shape:", model.input_shape)
print("Number of features:", len(features))
print("Feature names:", features)
print("Scaler input count:", scaler.n_features_in_)
print("Encoder columns:", list(encoders.keys()))

assert model.input_shape[-1] == len(features)
assert scaler.n_features_in_ == len(features)

print("Basic feature-count checks passed!")
