import sys
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import os, argparse

import requests
import pandas as pd
import numpy as np

LAT  = 53.6884
LON  = 23.8258
FORECAST_URL     = "https://api.open-meteo.com/v1/forecast"
CACHE_MINUTES    = 5
DANGER_THRESHOLD = 4.0

HOURLY_VARS = [
    "pressure_msl", "surface_pressure",
    "temperature_2m", "dewpoint_2m", "apparent_temperature",
    "relative_humidity_2m",
    "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m",
    "precipitation", "rain", "snowfall",
    "cloud_cover", "cloud_cover_low",
    "shortwave_radiation",
]


def _fetch_raw() -> pd.DataFrame:
    params = {
        "latitude":        LAT,
        "longitude":       LON,
        "hourly":          ",".join(HOURLY_VARS),
        "current":         ",".join(HOURLY_VARS),
        "past_days":       3,
        "forecast_days":   1,
        "timezone":        "Europe/Minsk",
        "wind_speed_unit": "ms",
    }
    resp = requests.get(FORECAST_URL, params=params, timeout=60)
    resp.raise_for_status()
    data   = resp.json()
    hourly = data["hourly"]

    df = pd.DataFrame({"timestamp": pd.to_datetime(hourly["time"])})
    for var in HOURLY_VARS:
        if var in hourly:
            df[var] = hourly[var]

    cur = data.get("current", {})
    if cur and "time" in cur:
        cur_ts = pd.to_datetime(cur["time"])
        if cur_ts > df["timestamp"].max():
            cur_row = {"timestamp": cur_ts}
            for var in HOURLY_VARS:
                cur_row[var] = cur.get(var, np.nan)
            df = pd.concat([df, pd.DataFrame([cur_row])], ignore_index=True)

    num_cols = df.select_dtypes(include=np.number).columns
    df[num_cols] = df[num_cols].interpolate(
        method="linear", limit=3, limit_direction="both"
    )
    return df


def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("timestamp").reset_index(drop=True).copy()
    p  = df["pressure_msl"].copy()

    df.loc[:, "dp_1h"]  = p.diff(1).round(3)
    df.loc[:, "dp_3h"]  = p.diff(3).round(3)
    df.loc[:, "dp_6h"]  = p.diff(6).round(3)
    df.loc[:, "dp_12h"] = p.diff(12).round(3)
    df.loc[:, "dp_24h"] = p.diff(24).round(3)
    df.loc[:, "ddp_1h"] = df["dp_1h"].diff(1).round(3)

    df.loc[:, "p_ma3h"]   = p.rolling(3,  min_periods=1).mean().round(2)
    df.loc[:, "p_ma6h"]   = p.rolling(6,  min_periods=1).mean().round(2)
    df.loc[:, "p_ma12h"]  = p.rolling(12, min_periods=1).mean().round(2)
    df.loc[:, "p_ma24h"]  = p.rolling(24, min_periods=1).mean().round(2)
    df.loc[:, "p_anom6h"]  = (p - df["p_ma6h"]).round(2)
    df.loc[:, "p_anom24h"] = (p - df["p_ma24h"]).round(2)

    if "dewpoint_2m" in df.columns and "temperature_2m" in df.columns:
        df.loc[:, "dewpoint_deficit"] = (df["temperature_2m"] - df["dewpoint_2m"]).round(2)

    if "wind_direction_10m" in df.columns:
        wd_rad = np.deg2rad(df["wind_direction_10m"])
        df.loc[:, "wind_dir_sin"] = np.sin(wd_rad).round(4)
        df.loc[:, "wind_dir_cos"] = np.cos(wd_rad).round(4)
        df = df.drop(columns=["wind_direction_10m"])

    ts = df["timestamp"]
    df.loc[:, "hour_sin"]  = np.sin(2 * np.pi * ts.dt.hour / 24).round(4)
    df.loc[:, "hour_cos"]  = np.cos(2 * np.pi * ts.dt.hour / 24).round(4)
    df.loc[:, "doy_sin"]   = np.sin(2 * np.pi * ts.dt.dayofyear / 365).round(4)
    df.loc[:, "doy_cos"]   = np.cos(2 * np.pi * ts.dt.dayofyear / 365).round(4)
    df.loc[:, "month_sin"] = np.sin(2 * np.pi * ts.dt.month / 12).round(4)
    df.loc[:, "month_cos"] = np.cos(2 * np.pi * ts.dt.month / 12).round(4)

    for h in [1, 3, 6]:
        df.loc[:, f"target_{h}h"] = p.shift(-h).round(1)

    df.loc[:, "danger_flag"] = (df["dp_3h"].abs() >= DANGER_THRESHOLD).astype(float)

    return df.dropna(subset=["dp_24h"]).reset_index(drop=True)


def update_features(data_dir: str = "grodno_data", force: bool = False) -> int:
    feat_path = os.path.join(data_dir, "features.csv")

    if not os.path.exists(feat_path):
        print(f"  [update] {feat_path} не найден — пропускаем")
        return 0

    df_existing = pd.read_csv(feat_path)
    df_existing["timestamp"] = pd.to_datetime(df_existing["timestamp"], format="mixed")
    df_existing = df_existing.sort_values("timestamp").reset_index(drop=True)

    now = pd.Timestamp.now()

    if df_existing["timestamp"].max() > now:
        df_existing = df_existing[df_existing["timestamp"] <= now].reset_index(drop=True)
        df_existing.to_csv(feat_path, index=False)

    last_ts = df_existing["timestamp"].iloc[-1]

    if not force:
        age_min = (now - last_ts).total_seconds() / 60
        if age_min < CACHE_MINUTES:
            print(f"  [update] Данные актуальны ({age_min:.0f} мин назад) — пропускаем")
            return 0

    print(f"  [update] Последняя запись: {last_ts:%Y-%m-%d %H:%M} — запрашиваем API...")

    try:
        df_raw  = _fetch_raw()
        df_feat = _build_features(df_raw)
    except Exception as e:
        print(f"  [update] Ошибка при получении данных: {e}")
        return 0

    df_to_add = df_feat[df_feat["timestamp"] > last_ts].copy()

    if len(df_to_add) == 0:
        print("  [update] Новых данных нет.")
        return 0

    df_to_add = df_to_add.reindex(columns=df_existing.columns)
    df_to_add = df_to_add.copy()
    df_to_add.loc[:, "timestamp"] = df_to_add["timestamp"].dt.strftime("%Y-%m-%dT%H:%M")
    df_to_add.to_csv(feat_path, mode="a", header=False, index=False)

    latest = df_feat["timestamp"].max().strftime("%Y-%m-%d %H:%M")
    print(f"  [update] Добавлено {len(df_to_add)} строк (до {latest})")
    return len(df_to_add)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Обновление features.csv из Open-Meteo Forecast API"
    )
    parser.add_argument("--force", action="store_true",
                        help="Игнорировать кэш и обновить принудительно")
    parser.add_argument("--data-dir", default="grodno_data",
                        help="Папка с данными (default: grodno_data)")
    args = parser.parse_args()

    n = update_features(data_dir=args.data_dir, force=args.force)
    print(f"  Итого: {'добавлено ' + str(n) + ' строк' if n > 0 else 'обновление не потребовалось'}.")
