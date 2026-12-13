
import requests
import pandas as pd
import joblib

from getpass import getpass
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

CHANNEL_ID = "3597019"
URL = f"https://api.thingspeak.com/channels/{CHANNEL_ID}/feeds.json"

MODEL_FILE = "isolation_forest_model.pkl"
SCALER_FILE = "sensor_scaler.pkl"
INFO_FILE = "ai_sensor_info.pkl"

FIELD_MAPPING = {
    "field3": "heart_rate",
    "field4": "temperature",
    "field5": "oxygen",
    "field6": "systolic"
}

VALID_RANGES = {
    "heart_rate": (30, 220),
    "temperature": (0, 85),
    "oxygen": (50, 100),
    "systolic": (60, 250)
}

# Preliminary demonstration thresholds only.
# These are not medical diagnostic limits.
RISK_LIMITS = {
    "heart_rate": (50, 120),
    "temperature": (35, 38),
    "oxygen": (92, 100),
    "systolic": (90, 180)
}

MIN_VALID_PARAMETERS = 3
MIN_ABNORMAL_PARAMETERS = 2


def fetch_data(api_key):
    print("\nConnecting to ThingSpeak...")

    response = requests.get(
        URL,
        params={"api_key": api_key, "results": 8000},
        timeout=20
    )

    response.raise_for_status()

    feeds = response.json().get("feeds", [])

    if not feeds:
        raise Exception("No ThingSpeak readings found.")

    df = pd.DataFrame(feeds)
    df = df.rename(columns=FIELD_MAPPING)

    return df


def clean_data(df):
    features = list(VALID_RANGES.keys())

    for column in features:
        if column not in df.columns:
            df[column] = pd.NA

        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

        low, high = VALID_RANGES[column]

        df.loc[
            ~df[column].between(low, high),
            column
        ] = float("nan")

    valid_counts = {
        column: int(df[column].notna().sum())
        for column in features
    }

    print("\nSENSOR DATA SUMMARY")

    for column, count in valid_counts.items():
        print(f"{column}: {count} valid readings")

    # Keep parameters with sufficient historical data.
    selected_features = [
        column for column in features
        if valid_counts[column] >= 10
        and df[column].nunique() >= 2
    ]

    if len(selected_features) < MIN_VALID_PARAMETERS:
        raise Exception(
            "At least 3 sensors need 10 or more valid "
            "historical readings. Check your hardware data."
        )

    usable_rows = df[
        df[selected_features].notna().sum(axis=1)
        >= MIN_VALID_PARAMETERS
    ].copy()

    if len(usable_rows) < 10:
        raise Exception(
            "Not enough records containing at least "
            "3 valid sensor parameters."
        )

    medians = usable_rows[selected_features].median()

    X = usable_rows[selected_features].fillna(medians)

    return df, X, selected_features, medians


def train_ai(X, selected_features, medians):
    print("\nTraining Isolation Forest AI...")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=100,
        contamination=0.10,
        random_state=42
    )

    model.fit(X_scaled)

    results = X.copy()

    predictions = model.predict(X_scaled)

    results["AI_Status"] = [
        "Unusual Pattern" if p == -1 else "Normal Pattern"
        for p in predictions
    ]

    joblib.dump(model, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)

    joblib.dump({
        "features": selected_features,
        "medians": medians.to_dict()
    }, INFO_FILE)

    print("AI model trained and saved.")

    return model, scaler, results


def assess_multi_parameter_risk(reading):
    abnormal = []
    valid = []

    for parameter, value in reading.items():

        if value is None:
            continue

        valid.append(parameter)

        low, high = RISK_LIMITS[parameter]

        if parameter == "oxygen":
            if value < low:
                abnormal.append(parameter)

        elif value < low or value > high:
            abnormal.append(parameter)

    if len(valid) < MIN_VALID_PARAMETERS:
        return {
            "status": "INSUFFICIENT DATA",
            "valid_parameters": valid,
            "abnormal_parameters": abnormal,
            "message": "At least 3 valid parameters are required."
        }

    if len(abnormal) >= MIN_ABNORMAL_PARAMETERS:
        return {
            "status": "POSSIBLE EMERGENCY",
            "valid_parameters": valid,
            "abnormal_parameters": abnormal,
            "message": "Multiple abnormal sensor parameters detected."
        }

    if len(abnormal) == 1:
        return {
            "status": "MONITOR",
            "valid_parameters": valid,
            "abnormal_parameters": abnormal,
            "message": "One abnormal sensor parameter detected."
        }

    return {
        "status": "NORMAL",
        "valid_parameters": valid,
        "abnormal_parameters": [],
        "message": "No combined risk detected."
    }


def predict_latest(df):
    model = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    info = joblib.load(INFO_FILE)

    features = info["features"]
    medians = info["medians"]

    latest = df.iloc[-1]

    reading = {}

    for parameter in VALID_RANGES:
        value = latest.get(parameter)

        try:
            value = float(value)
        except (TypeError, ValueError):
            value = None

        if value is not None:
            low, high = VALID_RANGES[parameter]

            if not (low <= value <= high):
                value = None

        reading[parameter] = value

    risk = assess_multi_parameter_risk(reading)

    available = [
        parameter for parameter in features
        if reading.get(parameter) is not None
    ]

    if len(available) < MIN_VALID_PARAMETERS:
        risk["ai_pattern"] = "NOT ENOUGH VALID DATA"
        return risk

    model_input = {
        parameter: (
            reading[parameter]
            if reading[parameter] is not None
            else medians[parameter]
        )
        for parameter in features
    }

    X = pd.DataFrame([model_input], columns=features)
    X_scaled = scaler.transform(X)

    prediction = model.predict(X_scaled)[0]

    risk["ai_pattern"] = (
        "UNUSUAL SENSOR PATTERN"
        if prediction == -1
        else "NORMAL SENSOR PATTERN"
    )

    # Isolation Forest is supporting information.
    # It does not independently trigger an emergency.

    risk["readings"] = reading

    return risk


def display_results(df, results):
    print("\n================================")
    print("       WOMEN SAFETY AI")
    print("================================")

    print("\nLATEST SENSOR READINGS")

    latest = df.iloc[-1]

    for parameter in VALID_RANGES:
        print(f"{parameter}: {latest.get(parameter)}")

    print("\nMULTI-PARAMETER RISK ASSESSMENT")

    risk = predict_latest(df)

    print("Status:", risk["status"])
    print("Valid parameters:", risk["valid_parameters"])
    print("Abnormal parameters:", risk["abnormal_parameters"])
    print("Message:", risk["message"])
    print("AI pattern:", risk.get("ai_pattern", "Unavailable"))

    print("\nLAST 10 TRAINING RESULTS")
    print(results.tail(10).to_string(index=False))

    print("\n================================")


def main():
    print("================================")
    print("     WOMEN SAFETY BAND AI")
    print("================================")

    api_key = getpass("Enter your READ API KEY: ").strip()

    if not api_key:
        print("API key cannot be empty.")
        return

    try:
        df = fetch_data(api_key)

        df, X, features, medians = clean_data(df)

        model, scaler, results = train_ai(
            X, features, medians
        )

        display_results(df, results)

    except requests.exceptions.RequestException as error:
        print("\nNETWORK ERROR:", error)

    except Exception as error:
        print("\nAI ERROR:", error)


if __name__ == "__main__":
    main()
