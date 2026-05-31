import requests
import pandas as pd
import numpy as np
import os
import time
import json
from datetime import datetime

LAT = 53.6884
LON = 23.8258

START_DATE = "2019-01-01"
END_DATE   = "2023-12-31"

OUT_DIR = "grodno_data"

DANGER_THRESHOLD_HPA = 4.0

ARCHIVE_URL  = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

HOURLY_VARS = [
    "pressure_msl",
    "surface_pressure",
    "temperature_2m",
    "dewpoint_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "precipitation",
    "rain",
    "snowfall",
    "cloud_cover",
    "cloud_cover_low",
    "shortwave_radiation",
]


def fetch_chunk(start: str, end: str, retries: int = 3) -> pd.DataFrame | None:
    params = {
        "latitude":    LAT,
        "longitude":   LON,
        "start_date":  start,
        "end_date":    end,
        "hourly":      ",".join(HOURLY_VARS),
        "timezone":    "Europe/Minsk",
        "wind_speed_unit": "ms",
    }

    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(ARCHIVE_URL, params=params, timeout=120)
            if resp.status_code == 200:
                data = resp.json()
                hourly = data["hourly"]
                df = pd.DataFrame({"timestamp": pd.to_datetime(hourly["time"])})
                for var in HOURLY_VARS:
                    if var in hourly:
                        df[var] = hourly[var]
                    else:
                        print(f"  [!] Переменная {var!r} отсутствует в ответе — пропускаем")
                return df

            elif resp.status_code == 429:
                wait = 30 * attempt
                print(f"  [!] Rate limit — ждём {wait} сек...")
                time.sleep(wait)

            else:
                print(f"  [!] HTTP {resp.status_code}: {resp.text[:200]}")
                return None

        except requests.exceptions.Timeout:
            print(f"  [!] Таймаут (попытка {attempt}/{retries}), повтор...")
            time.sleep(5 * attempt)
        except Exception as e:
            print(f"  [!] Ошибка: {e}")
            return None

    return None


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values("timestamp").reset_index(drop=True)
    p = df["pressure_msl"]

    df["dp_1h"]  = p.diff(1).round(3)
    df["dp_3h"]  = p.diff(3).round(3)
    df["dp_6h"]  = p.diff(6).round(3)
    df["dp_12h"] = p.diff(12).round(3)
    df["dp_24h"] = p.diff(24).round(3)

    df["ddp_1h"] = df["dp_1h"].diff(1).round(3)

    df["p_ma3h"]  = p.rolling(3,  min_periods=1).mean().round(2)
    df["p_ma6h"]  = p.rolling(6,  min_periods=1).mean().round(2)
    df["p_ma12h"] = p.rolling(12, min_periods=1).mean().round(2)
    df["p_ma24h"] = p.rolling(24, min_periods=1).mean().round(2)

    df["p_anom6h"]  = (p - df["p_ma6h"]).round(2)
    df["p_anom24h"] = (p - df["p_ma24h"]).round(2)

    if "dewpoint_2m" in df.columns and "temperature_2m" in df.columns:
        df["dewpoint_deficit"] = (df["temperature_2m"] - df["dewpoint_2m"]).round(2)

    if "wind_direction_10m" in df.columns:
        wd_rad = np.deg2rad(df["wind_direction_10m"])
        df["wind_dir_sin"] = np.sin(wd_rad).round(4)
        df["wind_dir_cos"] = np.cos(wd_rad).round(4)
        df.drop(columns=["wind_direction_10m"], inplace=True)

    df["hour_sin"] = np.sin(2 * np.pi * df["timestamp"].dt.hour / 24).round(4)
    df["hour_cos"] = np.cos(2 * np.pi * df["timestamp"].dt.hour / 24).round(4)
    df["doy_sin"]  = np.sin(2 * np.pi * df["timestamp"].dt.dayofyear / 365).round(4)
    df["doy_cos"]  = np.cos(2 * np.pi * df["timestamp"].dt.dayofyear / 365).round(4)
    df["month_sin"] = np.sin(2 * np.pi * df["timestamp"].dt.month / 12).round(4)
    df["month_cos"] = np.cos(2 * np.pi * df["timestamp"].dt.month / 12).round(4)

    for h in [1, 3, 6]:
        df[f"target_{h}h"] = p.shift(-h).round(1)

    df["danger_flag"] = (df["dp_3h"].abs() >= DANGER_THRESHOLD_HPA).astype(int)

    df = df.dropna(subset=["dp_24h", "target_6h"]).reset_index(drop=True)

    return df


def print_summary(df_raw: pd.DataFrame, df_feat: pd.DataFrame, path: str) -> None:
    p = df_raw["pressure_msl"].dropna()
    dp3 = df_feat["dp_3h"].dropna()
    danger = df_feat["danger_flag"].sum()

    lines = [
        "=" * 60,
        f"  Метеоданные Гродно (Беларусь)",
        f"  {df_raw['timestamp'].min().strftime('%Y-%m-%d')} → "
        f"{df_raw['timestamp'].max().strftime('%Y-%m-%d')}",
        "=" * 60,
        "",
        "── Датасет ───────────────────────────────────────────────",
        f"  Сырых записей:      {len(df_raw):>8,}",
        f"  Записей с признаками:{len(df_feat):>7,}",
        f"  Признаков в модели: {len(df_feat.columns):>8}",
        "",
        "── Давление (гПа) ────────────────────────────────────────",
        f"  Среднее:   {p.mean():>8.1f}",
        f"  Мин:       {p.min():>8.1f}",
        f"  Макс:      {p.max():>8.1f}",
        f"  Стд. откл.:{p.std():>8.2f}",
        "",
        "── Изменения давления ────────────────────────────────────",
        f"  |ΔP за 3ч| среднее: {dp3.abs().mean():.2f} гПа",
        f"  |ΔP за 3ч| макс:    {dp3.abs().max():.1f} гПа",
        "",
        f"── Опасные события (|ΔP| ≥ {DANGER_THRESHOLD_HPA} гПа за 3 ч) ──────────────",
        f"  Всего часов:  {danger:>6,} ({danger / len(df_feat) * 100:.1f}% времени)",
        f"  В год (avg):  {danger / ((df_raw['timestamp'].max() - df_raw['timestamp'].min()).days / 365):.0f} случаев",
        "",
        "── Файлы ─────────────────────────────────────────────────",
        f"  raw.csv:      сырые данные ({len(df_raw):,} строк)",
        f"  features.csv: признаки для LSTM ({len(df_feat):,} строк, {len(df_feat.columns)} колонок)",
        "=" * 60,
    ]

    text = "\n".join(lines)
    print(text)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Гродно ({LAT}° N, {LON}° E) · {START_DATE} → {END_DATE}")
    print(f"Переменных: {len(HOURLY_VARS)}\n")

    years = range(int(START_DATE[:4]), int(END_DATE[:4]) + 1)
    chunks = []
    for yr in years:
        s = f"{yr}-01-01"
        e = f"{yr}-12-31"
        if s < START_DATE: s = START_DATE
        if e > END_DATE:   e = END_DATE
        chunks.append((s, e))

    dfs = []
    for i, (s, e) in enumerate(chunks, 1):
        print(f"[{i}/{len(chunks)}] {s} → {e} ...", end=" ", flush=True)
        df_chunk = fetch_chunk(s, e)
        if df_chunk is not None:
            non_null = df_chunk["pressure_msl"].notna().sum()
            print(f"OK ({len(df_chunk):,} строк, давление: {non_null:,} значений)")
            dfs.append(df_chunk)
        else:
            print("ОШИБКА — пропускаем год")
        time.sleep(1)

    if not dfs:
        print("\n[ОШИБКА] Не удалось получить данные. Проверьте интернет-соединение.")
        return

    df_raw = (
        pd.concat(dfs, ignore_index=True)
        .drop_duplicates("timestamp")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    missing = df_raw.isnull().mean() * 100
    if missing.max() > 10:
        print("\n[!] Высокий процент пропусков:")
        print(missing[missing > 5].to_string())

    numeric_cols = df_raw.select_dtypes(include=np.number).columns
    df_raw[numeric_cols] = df_raw[numeric_cols].interpolate(
        method="linear", limit=3, limit_direction="both"
    )

    print("\nВычисляем признаки для LSTM...")
    df_feat = build_features(df_raw)

    df_raw_save = df_raw.copy()
    df_raw_save["timestamp"] = df_raw_save["timestamp"].dt.strftime("%Y-%m-%dT%H:%M")

    df_feat_save = df_feat.copy()
    df_feat_save["timestamp"] = df_feat_save["timestamp"].dt.strftime("%Y-%m-%dT%H:%M")

    raw_path  = os.path.join(OUT_DIR, "raw.csv")
    feat_path = os.path.join(OUT_DIR, "features.csv")
    summ_path = os.path.join(OUT_DIR, "summary.txt")

    df_raw_save.to_csv(raw_path, index=False)
    df_feat_save.to_csv(feat_path, index=False)
    print(f"\nСохранено: {raw_path}")
    print(f"Сохранено: {feat_path}")

    print()
    print_summary(df_raw, df_feat, summ_path)
    print(f"\nСтатистика: {summ_path}")

    feature_cols = [c for c in df_feat.columns
                    if c not in ("timestamp", "danger_flag",
                                 "target_1h", "target_3h", "target_6h")]
    meta = {
        "input_features":   feature_cols,
        "target_columns":   ["target_1h", "target_3h", "target_6h"],
        "danger_threshold": DANGER_THRESHOLD_HPA,
        "lat": LAT, "lon": LON,
        "start": START_DATE, "end": END_DATE,
        "generated_at": datetime.now().isoformat(),
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"\nВсё готово! Папка: {os.path.abspath(OUT_DIR)}/")
    print(f"  Признаков для LSTM: {len(feature_cols)}")
    print(f"  Целевые переменные: target_1h, target_3h, target_6h")


if __name__ == "__main__":
    main()
