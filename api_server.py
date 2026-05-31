import sys
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import warnings
import pandas as pd
from flask import Flask, jsonify
from predict import PressurePredictor
from update_data import update_features

warnings.filterwarnings("ignore")

app = Flask(__name__)

DATA_PATH = "grodno_data/features.csv"

print("Загружаем модель LSTM...")
predictor = PressurePredictor()
print("Модель готова.")

print("Обновляем данные из Open-Meteo...")
update_features()
print("Сервер запускается на http://localhost:5000")


@app.route("/forecast")
def forecast():
    try:
        update_features()
        result = predictor.predict_latest(DATA_PATH)
        return jsonify({
            "current_hpa":  result["current_hpa"],
            "timestamp":    result["timestamp"],
            "forecast_1h":  result["forecast"]["+1h"]["hpa"],
            "forecast_3h":  result["forecast"]["+3h"]["hpa"],
            "forecast_6h":  result["forecast"]["+6h"]["hpa"],
            "delta_1h":     result["forecast"]["+1h"]["delta"],
            "delta_3h":     result["forecast"]["+3h"]["delta"],
            "delta_6h":     result["forecast"]["+6h"]["delta"],
            "danger_code":  result["danger"]["code"],
            "danger_name":  result["danger"]["name"],
            "danger_emoji": result["danger"]["emoji"],
            "status": "ok",
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": "lstm_v1"})


@app.route("/history")
def history():
    try:
        update_features()
        df = pd.read_csv(DATA_PATH)
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed")
        df = df.sort_values("timestamp").tail(48)
        records = [
            {"ts": str(row["timestamp"]), "hpa": round(float(row["pressure_msl"]), 1)}
            for _, row in df.iterrows()
        ]
        return jsonify({"history": records, "count": len(records)})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
