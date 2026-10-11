
from flask import (
    Flask,
    render_template,
    request,
    session,
    redirect,
    url_for
)

from pathlib import Path
from datetime import datetime
from functools import wraps

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

import os
import json
import sqlite3
import joblib
import pandas as pd

from tensorflow.keras.models import load_model


# ==========================================
# 1. FLASK APPLICATION
# ==========================================

app = Flask(__name__)

app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "local-development-secret-change-before-deployment"
)

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

MODELS_DIR = PROJECT_DIR / "Models"

TRANSACTION_DIR = MODELS_DIR / "Transaction"
MESSAGE_DIR = MODELS_DIR / "Message_Link"
SCAM_CALL_DIR = MODELS_DIR / "Scam_Call"

DATABASE_DIR = PROJECT_DIR / "Database"
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = DATABASE_DIR / "financial_fraud.db"


# ==========================================
# 3. DEMONSTRATION LOGIN CREDENTIALS
# ==========================================

DEMO_USERNAME = "admin"

DEMO_PASSWORD_HASH = generate_password_hash(
    "admin123"
)


# ==========================================
# 4. LOGIN PROTECTION
# ==========================================

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if not session.get("logged_in"):
            return redirect(url_for("home"))

        return function(*args, **kwargs)

    return wrapper


# ==========================================
# 5. LOAD TRANSACTION FRAUD MODEL
# ==========================================

transaction_model = load_model(
    TRANSACTION_DIR
    / "fraud_detection_deep_learning_model.keras"
)

scaler = joblib.load(
    TRANSACTION_DIR / "scaler.pkl"
)

encoders = joblib.load(
    TRANSACTION_DIR / "encoders.pkl"
)

feature_columns = joblib.load(
    TRANSACTION_DIR / "feature_columns.pkl"
)

categories = {
    name: encoder.classes_.tolist()
    for name, encoder in encoders.items()
}

if transaction_model.input_shape[-1] != len(feature_columns):
    raise ValueError(
        "Transaction model feature count mismatch."
    )

if scaler.n_features_in_ != len(feature_columns):
    raise ValueError(
        "Transaction scaler feature count mismatch."
    )


# ==========================================
# 6. LOAD MESSAGE & LINK FRAUD MODEL
# ==========================================

message_model = joblib.load(
    MESSAGE_DIR / "message_link_fraud_model.pkl"
)


# ==========================================
# 7. LOAD SCAM CALL FRAUD MODEL
# ==========================================

scam_call_model = joblib.load(
    SCAM_CALL_DIR / "scam_call_fraud_model.pkl"
)

scam_call_features = [
    "Asks_OTP_PIN",
    "Asks_Money_Transfer",
    "Threatens_Account",
    "Claims_Prize",
    "Impersonates_Bank",
    "Uses_Urgent_Language"
]


# ==========================================
# 8. SQLITE DATABASE INITIALIZATION
# ==========================================

def initialize_database():

    with sqlite3.connect(DATABASE_PATH) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                module TEXT NOT NULL,
                input_details TEXT NOT NULL,
                prediction TEXT NOT NULL,
                risk_score REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


# ==========================================
# 9. SAVE PREDICTION HISTORY
# ==========================================

def save_prediction(
    module,
    input_details,
    prediction,
    risk_score
):

    with sqlite3.connect(DATABASE_PATH) as connection:

        connection.execute("""
            INSERT INTO prediction_history
            (
                module,
                input_details,
                prediction,
                risk_score,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            module,
            json.dumps(input_details),
            prediction,
            risk_score,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))


initialize_database()


# ==========================================
# 10. LOGIN PAGE
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    if session.get("logged_in"):
        return redirect(url_for("dashboard"))

    error = None

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        password = request.form.get(
            "password", ""
        )

        if (
            username == DEMO_USERNAME
            and check_password_hash(
                DEMO_PASSWORD_HASH,
                password
            )
        ):

            session.clear()

            session["logged_in"] = True
            session["username"] = username

            return redirect(url_for("dashboard"))

        error = "Invalid username or password."

    return render_template(
        "login.html",
        error=error
    )


# ==========================================
# 11. DASHBOARD WITH STATISTICS
# ==========================================

@app.route("/dashboard")
@login_required
def dashboard():

    with sqlite3.connect(DATABASE_PATH) as connection:

        total_predictions = connection.execute("""
            SELECT COUNT(*)
            FROM prediction_history
        """).fetchone()[0]

        fraud_predictions = connection.execute("""
            SELECT COUNT(*)
            FROM prediction_history
            WHERE risk_score >= 50
        """).fetchone()[0]

        genuine_predictions = connection.execute("""
            SELECT COUNT(*)
            FROM prediction_history
            WHERE risk_score < 50
        """).fetchone()[0]

        transaction_count = connection.execute("""
            SELECT COUNT(*)
            FROM prediction_history
            WHERE module = 'Transaction Fraud'
        """).fetchone()[0]

        message_count = connection.execute("""
            SELECT COUNT(*)
            FROM prediction_history
            WHERE module = 'Message & Link Fraud'
        """).fetchone()[0]

        scam_call_count = connection.execute("""
            SELECT COUNT(*)
            FROM prediction_history
            WHERE module = 'Scam Call Fraud'
        """).fetchone()[0]

    return render_template(
        "dashboard.html",
        total_predictions=total_predictions,
        fraud_predictions=fraud_predictions,
        genuine_predictions=genuine_predictions,
        transaction_count=transaction_count,
        message_count=message_count,
        scam_call_count=scam_call_count
    )


# ==========================================
# 12. TRANSACTION FRAUD FORM
# ==========================================

@app.route("/transaction")
@login_required
def transaction():

    return render_template(
        "transaction.html",
        categories=categories
    )


# ==========================================
# 13. TRANSACTION FRAUD PREDICTION
# ==========================================

@app.route("/predict-transaction", methods=["POST"])
@login_required
def predict_transaction():

    try:

        input_data = {}

        for column in feature_columns:

            value = request.form.get(column)

            if value is None or value.strip() == "":
                raise ValueError(
                    f"Missing input: {column}"
                )

            if column in encoders:

                encoder = encoders[column]

                if value not in encoder.classes_:
                    raise ValueError(
                        f"Invalid category for {column}: {value}"
                    )

                input_data[column] = int(
                    encoder.transform([value])[0]
                )

            else:

                input_data[column] = float(value)

        input_df = pd.DataFrame(
            [input_data],
            columns=feature_columns
        )

        scaled_data = scaler.transform(
            input_df
        )

        probability = float(
            transaction_model.predict(
                scaled_data,
                verbose=0
            )[0][0]
        )

        prediction = (
            "Potential Fraud"
            if probability >= 0.5
            else "Genuine Transaction"
        )

        risk_score = round(
            probability * 100,
            2
        )

        save_prediction(
            module="Transaction Fraud",
            input_details=input_data,
            prediction=prediction,
            risk_score=risk_score
        )

        return render_template(
            "result.html",
            prediction=prediction,
            risk_score=risk_score
        )

    except (ValueError, KeyError) as error:

        return (
            f"Invalid transaction input: {error}",
            400
        )


# ==========================================
# 14. MESSAGE & LINK FRAUD FORM
# ==========================================

@app.route("/message-link")
@login_required
def message_link():

    return render_template(
        "message_link.html"
    )


# ==========================================
# 15. MESSAGE & LINK FRAUD PREDICTION
# ==========================================

@app.route("/predict-message-link", methods=["POST"])
@login_required
def predict_message_link():

    message = request.form.get(
        "message", ""
    ).strip()

    url = request.form.get(
        "url", ""
    ).strip()

    if not message or not url:
        return (
            "Please enter both message and URL.",
            400
        )

    combined_text = message + " " + url

    predicted_label = int(
        message_model.predict(
            [combined_text]
        )[0]
    )

    fraud_index = list(
        message_model.classes_
    ).index(1)

    probability = float(
        message_model.predict_proba(
            [combined_text]
        )[0][fraud_index]
    )

    prediction = (
        "Potential Fraud"
        if predicted_label == 1
        else "Genuine Message / Link"
    )

    risk_score = round(
        probability * 100,
        2
    )

    save_prediction(
        module="Message & Link Fraud",
        input_details={
            "message": message,
            "url": url
        },
        prediction=prediction,
        risk_score=risk_score
    )

    return render_template(
        "result.html",
        prediction=prediction,
        risk_score=risk_score
    )


# ==========================================
# 16. SCAM CALL FRAUD FORM
# ==========================================

@app.route("/scam-call")
@login_required
def scam_call():

    return render_template(
        "scam_call.html"
    )


# ==========================================
# 17. SCAM CALL FRAUD PREDICTION
# ==========================================

@app.route("/predict-scam-call", methods=["POST"])
@login_required
def predict_scam_call():

    try:

        input_data = {}

        for feature in scam_call_features:

            value = request.form.get(feature)

            if value not in ("0", "1"):
                raise ValueError(
                    f"Select Yes or No for {feature}"
                )

            input_data[feature] = int(value)

        input_df = pd.DataFrame(
            [input_data],
            columns=scam_call_features
        )

        predicted_label = int(
            scam_call_model.predict(
                input_df
            )[0]
        )

        fraud_index = list(
            scam_call_model.classes_
        ).index(1)

        probability = float(
            scam_call_model.predict_proba(
                input_df
            )[0][fraud_index]
        )

        prediction = (
            "Potential Scam Call"
            if predicted_label == 1
            else "Lower Scam Risk"
        )

        risk_score = round(
            probability * 100,
            2
        )

        save_prediction(
            module="Scam Call Fraud",
            input_details=input_data,
            prediction=prediction,
            risk_score=risk_score
        )

        return render_template(
            "result.html",
            prediction=prediction,
            risk_score=risk_score
        )

    except (ValueError, KeyError) as error:

        return (
            f"Invalid scam call input: {error}",
            400
        )


# ==========================================
# 18. PREDICTION HISTORY
# ==========================================

@app.route("/history")
@login_required
def history():

    with sqlite3.connect(DATABASE_PATH) as connection:

        connection.row_factory = sqlite3.Row

        records = connection.execute("""
            SELECT
                id,
                module,
                prediction,
                risk_score,
                created_at
            FROM prediction_history
            ORDER BY id DESC
        """).fetchall()

    return render_template(
        "history.html",
        records=records
    )


# ==========================================
# 19. LOGOUT
# ==========================================

@app.route("/logout")
@login_required
def logout():

    session.clear()

    return redirect(
        url_for("home")
    )


# ==========================================
# 20. RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(debug=True)
