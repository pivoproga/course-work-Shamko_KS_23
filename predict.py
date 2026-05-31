import os, json, argparse, warnings
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")


class PressureLSTM(nn.Module):
    def __init__(self, n_features, hidden, layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers,
                            dropout=dropout if layers > 1 else 0.0,
                            batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


DANGER_LEVELS = [
    (6.0, "CRITICAL", "🔴", "КРИТИЧНО"),
    (4.0, "HIGH",     "🟠", "ОПАСНО"),
    (2.0, "MEDIUM",   "🟡", "ВНИМАНИЕ"),
    (0.0, "LOW",      "🟢", "НОРМА"),
]

def classify_danger(delta_3h: float) -> dict:
    abs_d = abs(delta_3h)
    for threshold, code, emoji, name in DANGER_LEVELS:
        if abs_d >= threshold:
            return {"code": code, "emoji": emoji, "name": name,
                    "delta_3h": round(delta_3h, 2)}
    return {"code": "LOW", "emoji": "🟢", "name": "НОРМА",
            "delta_3h": round(delta_3h, 2)}


class PressurePredictor:
    MODEL_DIR = "lstm_model"

    def __init__(self, model_dir: str = None):
        self.model_dir = model_dir or self.MODEL_DIR
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load_artifacts()

    def _load_artifacts(self):
        d = self.model_dir
        with open(os.path.join(d, "feature_cols.json")) as f:
            meta = json.load(f)
        self.feature_cols  = meta["feature_cols"]
        self.target_cols   = meta["target_cols"]
        self.window_size   = meta["window_size"]

        self.scaler_X = joblib.load(os.path.join(d, "scaler_X.pkl"))
        self.scaler_y = joblib.load(os.path.join(d, "scaler_y.pkl"))

        self.model = PressureLSTM(
            n_features=len(self.feature_cols),
            hidden=128, layers=2, dropout=0.2,
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(os.path.join(d, "model.pt"),
                       map_location=self.device, weights_only=True)
        )
        self.model.eval()

    def predict_from_df(self, df: pd.DataFrame) -> dict:
        if len(df) < self.window_size:
            raise ValueError(
                f"Недостаточно данных: нужно ≥{self.window_size} строк, "
                f"передано {len(df)}"
            )

        window = df[self.feature_cols].iloc[-self.window_size:].values
        if np.isnan(window).any():
            raise ValueError("Входные данные содержат NaN")

        X_norm = self.scaler_X.transform(window)
        tensor = torch.FloatTensor(X_norm).unsqueeze(0).to(self.device)

        with torch.no_grad():
            pred_norm = self.model(tensor).cpu().numpy()

        pred_hpa = self.scaler_y.inverse_transform(pred_norm)[0]

        current_p = float(df["pressure_msl"].iloc[-1])
        pred_1h   = float(pred_hpa[0])
        pred_3h   = float(pred_hpa[1])
        pred_6h   = float(pred_hpa[2])

        delta_1h = pred_1h - current_p
        delta_3h = pred_3h - current_p
        delta_6h = pred_6h - current_p

        danger = classify_danger(delta_3h)

        return {
            "timestamp":   datetime.now().isoformat(timespec="seconds"),
            "current_hpa": round(current_p, 1),
            "forecast": {
                "+1h": {"hpa": round(pred_1h, 1), "delta": round(delta_1h, 2)},
                "+3h": {"hpa": round(pred_3h, 1), "delta": round(delta_3h, 2)},
                "+6h": {"hpa": round(pred_6h, 1), "delta": round(delta_6h, 2)},
            },
            "danger": danger,
        }

    def predict_latest(self, data_path: str = "grodno_data/features.csv") -> dict:
        df = pd.read_csv(data_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed")
        df = df.sort_values("timestamp").reset_index(drop=True)
        df = df[df["timestamp"] <= pd.Timestamp.now()].reset_index(drop=True)
        return self.predict_from_df(df)

    def predict_from_array(self, readings: np.ndarray) -> dict:
        df_temp = pd.DataFrame(readings, columns=self.feature_cols)
        df_temp["pressure_msl"] = df_temp["pressure_msl"]
        return self.predict_from_df(df_temp)


def format_forecast(result: dict, use_deepseek: bool = False) -> str:
    d = result["danger"]
    f = result["forecast"]

    def delta_str(v):
        sign = "+" if v >= 0 else ""
        return f"{sign}{v:.1f}"

    lines = [
        f"{d['emoji']} *Прогноз давления* — {d['name']}",
        f"",
        f"📍 Сейчас: *{result['current_hpa']} гПа*",
        f"",
        f"🔮 Прогноз:",
        f"  • Через 1ч → *{f['+1h']['hpa']} гПа*  ({delta_str(f['+1h']['delta'])} гПа)",
        f"  • Через 3ч → *{f['+3h']['hpa']} гПа*  ({delta_str(f['+3h']['delta'])} гПа)",
        f"  • Через 6ч → *{f['+6h']['hpa']} гПа*  ({delta_str(f['+6h']['delta'])} гПа)",
    ]

    delta = d["delta_3h"]
    if d["code"] == "CRITICAL":
        lines += ["", f"⚠️ Критическое изменение давления ({delta_str(delta)} гПа за 3ч).",
                  "Метеочувствительным людям рекомендуется ограничить нагрузки."]
    elif d["code"] == "HIGH":
        lines += ["", f"⚠️ Значительное изменение давления ({delta_str(delta)} гПа за 3ч).",
                  "Возможно ухудшение самочувствия у метеочувствительных людей."]
    elif d["code"] == "MEDIUM":
        lines += ["", f"📌 Умеренное изменение давления ({delta_str(delta)} гПа за 3ч)."]
    else:
        lines += ["", "✅ Давление стабильно."]

    if use_deepseek:
        ai_comment = _deepseek_interpret(result)
        if ai_comment:
            lines += ["", f"🤖 *AI-комментарий:* {ai_comment}"]

    lines.append(f"\n⏱ {result['timestamp']}")
    return "\n".join(lines)


def _deepseek_interpret(result: dict) -> str | None:
    try:
        import openai

        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not api_key:
            return None

        client = openai.OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
        )

        f = result["forecast"]
        prompt = (
            f"Текущее давление: {result['current_hpa']} гПа. "
            f"Прогноз: +1ч={f['+1h']['hpa']} гПа, "
            f"+3ч={f['+3h']['hpa']} гПа, "
            f"+6ч={f['+6h']['hpa']} гПа. "
            f"Изменение за 3ч: {f['+3h']['delta']:+.1f} гПа. "
            "Дай краткий (1-2 предложения) практический совет для метеочувствительного человека. "
            "Только совет, без вводных слов."
        )

        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system",
                 "content": "Ты метеоролог-консультант. Отвечай кратко и по делу на русском."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=120,
            temperature=0.4,
        )
        return response.choices[0].message.content.strip()

    except Exception:
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Прогноз атмосферного давления (LSTM)")
    parser.add_argument("--data",      default="grodno_data/features.csv",
                        help="Путь к CSV с данными")
    parser.add_argument("--model-dir", default="lstm_model",
                        help="Папка с моделью")
    parser.add_argument("--deepseek",  action="store_true",
                        help="Добавить интерпретацию через DeepSeek API")
    parser.add_argument("--json",      action="store_true",
                        help="Вывести сырой JSON вместо текста")
    args = parser.parse_args()

    print("Загружаем модель...")
    predictor = PressurePredictor(model_dir=args.model_dir)

    print(f"Читаем данные из {args.data}...")
    result = predictor.predict_latest(data_path=args.data)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("\n" + "=" * 50)
        text = format_forecast(result, use_deepseek=args.deepseek)
        text = text.replace("*", "").replace("_", "")
        print(text)
        print("=" * 50)
        print(f"\nJSON: {json.dumps(result, ensure_ascii=False)}")
