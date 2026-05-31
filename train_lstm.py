import os, json, joblib, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)

CFG = {
    "data_path":    "grodno_data/features.csv",
    "out_dir":      "lstm_model",
    "feature_cols": [
        "pressure_msl", "surface_pressure",
        "temperature_2m", "dewpoint_2m", "apparent_temperature",
        "relative_humidity_2m",
        "wind_speed_10m", "wind_gusts_10m",
        "wind_dir_sin", "wind_dir_cos",
        "precipitation", "rain", "snowfall",
        "cloud_cover", "cloud_cover_low",
        "shortwave_radiation",
        "dp_1h", "dp_3h", "dp_6h", "dp_12h", "dp_24h",
        "ddp_1h",
        "p_ma3h", "p_ma6h", "p_ma12h", "p_ma24h",
        "p_anom6h", "p_anom24h",
        "dewpoint_deficit",
        "hour_sin", "hour_cos",
        "doy_sin",  "doy_cos",
        "month_sin","month_cos",
    ],
    "target_cols":      ["target_1h", "target_3h", "target_6h"],
    "window_size":      24,
    "hidden_size":      128,
    "num_layers":       2,
    "dropout":          0.2,
    "epochs":           50,
    "batch_size":       512,
    "lr":               1e-3,
    "weight_decay":     1e-5,
    "patience":         8,
    "train_ratio":      0.70,
    "val_ratio":        0.15,
    "danger_threshold": 4.0,
}


class PressureDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, window: int):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.window = window

    def __len__(self):
        return len(self.X) - self.window

    def __getitem__(self, idx):
        x_seq = self.X[idx : idx + self.window]
        y_val = self.y[idx + self.window - 1]
        return x_seq, y_val


class PressureLSTM(nn.Module):
    def __init__(self, n_features: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)


def split_data(df: pd.DataFrame, train_r: float, val_r: float):
    n = len(df)
    t1 = int(n * train_r)
    t2 = int(n * (train_r + val_r))
    return df.iloc[:t1], df.iloc[t1:t2], df.iloc[t2:]


def evaluate(model, loader, criterion, device, scaler_y):
    model.eval()
    losses, preds, trues = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            losses.append(criterion(pred, yb).item())
            p = scaler_y.inverse_transform(pred.cpu().numpy())
            t = scaler_y.inverse_transform(yb.cpu().numpy())
            preds.append(p)
            trues.append(t)

    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    mae  = mean_absolute_error(trues, preds)
    rmse = np.sqrt(mean_squared_error(trues, preds))
    return np.mean(losses), mae, rmse, preds, trues


def plot_loss(train_losses, val_losses, out_dir):
    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor("#0f0f11")
    ax.set_facecolor("#1a1a1f")
    ax.plot(train_losses, color="#5b8dee", label="Train loss")
    ax.plot(val_losses,   color="#ff6b6b", label="Val loss")
    ax.set_xlabel("Эпоха", color="#888"); ax.set_ylabel("MSE Loss", color="#888")
    ax.set_title("Кривые обучения LSTM", color="white")
    ax.tick_params(colors="#888"); ax.legend(facecolor="#1a1a1f", labelcolor="white")
    for sp in ax.spines.values(): sp.set_color("#333")
    ax.grid(color="#333", linewidth=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plots", "loss_curves.png"),
                dpi=120, facecolor="#0f0f11")
    plt.close()


def plot_predictions(preds, trues, timestamps, out_dir):
    horizons = ["1ч", "3ч", "6ч"]
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    fig.patch.set_facecolor("#0f0f11")

    show = min(720, len(preds))
    ts = timestamps[-show:] if timestamps is not None else range(show)

    for i, (ax, hz) in enumerate(zip(axes, horizons)):
        ax.set_facecolor("#1a1a1f")
        ax.plot(ts, trues[-show:, i], color="#5b8dee", lw=0.8, label="Реальное", alpha=0.9)
        ax.plot(ts, preds[-show:, i], color="#ff6b6b", lw=0.8, label=f"Прогноз +{hz}", alpha=0.8)
        mae_h = mean_absolute_error(trues[:, i], preds[:, i])
        ax.set_title(f"Прогноз +{hz}  |  MAE = {mae_h:.2f} гПа", color="white", fontsize=10)
        ax.set_ylabel("гПа", color="#888", fontsize=9)
        ax.tick_params(colors="#888", labelsize=7)
        ax.legend(facecolor="#1a1a1f", labelcolor="white", fontsize=8)
        for sp in ax.spines.values(): sp.set_color("#333")
        ax.grid(color="#333", linewidth=0.3)

    axes[-1].set_xlabel("Время", color="#888")
    fig.suptitle("Предсказания LSTM vs реальные значения (тестовая выборка)",
                 color="white", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plots", "predictions.png"),
                dpi=120, facecolor="#0f0f11", bbox_inches="tight")
    plt.close()


def plot_scatter(preds, trues, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.patch.set_facecolor("#0f0f11")
    horizons = ["+1ч", "+3ч", "+6ч"]
    for i, (ax, hz) in enumerate(zip(axes, horizons)):
        ax.set_facecolor("#1a1a1f")
        ax.scatter(trues[:, i], preds[:, i], alpha=0.15, s=2, color="#5b8dee")
        mn = min(trues[:, i].min(), preds[:, i].min())
        mx = max(trues[:, i].max(), preds[:, i].max())
        ax.plot([mn, mx], [mn, mx], color="#ffd93d", lw=1.2, label="Идеал")
        mae_h = mean_absolute_error(trues[:, i], preds[:, i])
        ax.set_title(f"Прогноз {hz}  MAE={mae_h:.2f} гПа", color="white", fontsize=10)
        ax.set_xlabel("Реальное", color="#888", fontsize=9)
        ax.set_ylabel("Предсказано", color="#888", fontsize=9)
        ax.tick_params(colors="#888", labelsize=8)
        ax.legend(facecolor="#1a1a1f", labelcolor="white", fontsize=8)
        for sp in ax.spines.values(): sp.set_color("#333")
        ax.grid(color="#333", linewidth=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plots", "scatter.png"),
                dpi=120, facecolor="#0f0f11")
    plt.close()


def main():
    out_dir = CFG["out_dir"]
    os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    print("\n[1/6] Загружаем данные...")
    df = pd.read_csv(CFG["data_path"], parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    missing_cols = [c for c in CFG["feature_cols"] + CFG["target_cols"]
                    if c not in df.columns]
    if missing_cols:
        print(f"[!] Отсутствуют колонки: {missing_cols}")
        return

    print(f"  Записей: {len(df):,}")
    print(f"  Период:  {df['timestamp'].min()} → {df['timestamp'].max()}")
    print(f"  Признаков: {len(CFG['feature_cols'])}")

    print("\n[2/6] Разбиваем данные (70/15/15)...")
    df_train, df_val, df_test = split_data(df, CFG["train_ratio"], CFG["val_ratio"])
    print(f"  Train: {len(df_train):,}  Val: {len(df_val):,}  Test: {len(df_test):,}")

    print("\n[3/6] Нормализуем признаки...")
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train = scaler_X.fit_transform(df_train[CFG["feature_cols"]].values)
    X_val   = scaler_X.transform(df_val[CFG["feature_cols"]].values)
    X_test  = scaler_X.transform(df_test[CFG["feature_cols"]].values)

    y_train = scaler_y.fit_transform(df_train[CFG["target_cols"]].values)
    y_val   = scaler_y.transform(df_val[CFG["target_cols"]].values)
    y_test  = scaler_y.transform(df_test[CFG["target_cols"]].values)

    joblib.dump(scaler_X, os.path.join(out_dir, "scaler_X.pkl"))
    joblib.dump(scaler_y, os.path.join(out_dir, "scaler_y.pkl"))

    print("\n[4/6] Создаём DataLoader...")
    W = CFG["window_size"]
    train_ds = PressureDataset(X_train, y_train, W)
    val_ds   = PressureDataset(X_val,   y_val,   W)
    test_ds  = PressureDataset(X_test,  y_test,  W)

    train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=CFG["batch_size"], shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=CFG["batch_size"], shuffle=False, num_workers=0)
    print(f"  Train batches: {len(train_loader)}  Val: {len(val_loader)}  Test: {len(test_loader)}")

    print("\n[5/6] Инициализируем модель...")
    model = PressureLSTM(
        n_features=len(CFG["feature_cols"]),
        hidden=CFG["hidden_size"],
        layers=CFG["num_layers"],
        dropout=CFG["dropout"],
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Параметров: {total_params:,}")
    print(f"  Архитектура: LSTM({len(CFG['feature_cols'])}→{CFG['hidden_size']}×{CFG['num_layers']}) → Dense(64) → Dense(3)")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(),
                                  lr=CFG["lr"],
                                  weight_decay=CFG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=3, factor=0.5
    )

    print(f"\n[6/6] Обучение ({CFG['epochs']} эпох, early stopping patience={CFG['patience']})...")
    print("-" * 65)
    print(f"{'Эпоха':>6} {'Train Loss':>12} {'Val Loss':>10} {'Val MAE':>10} {'Val RMSE':>10} {'LR':>10}")
    print("-" * 65)

    best_val_loss = float("inf")
    patience_cnt  = 0
    train_losses, val_losses = [], []

    for epoch in range(1, CFG["epochs"] + 1):
        model.train()
        batch_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(loss.item())

        train_loss = np.mean(batch_losses)

        val_loss, val_mae, val_rmse, _, _ = evaluate(
            model, val_loader, criterion, device, scaler_y
        )
        scheduler.step(val_loss)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        lr_now = optimizer.param_groups[0]["lr"]
        marker = " *" if val_loss < best_val_loss else ""
        print(f"{epoch:>6} {train_loss:>12.6f} {val_loss:>10.6f} "
              f"{val_mae:>9.3f}г {val_rmse:>9.3f}г {lr_now:>10.2e}{marker}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_cnt  = 0
            torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
        else:
            patience_cnt += 1
            if patience_cnt >= CFG["patience"]:
                print(f"\n  Early stopping на эпохе {epoch} (лучшая val loss: {best_val_loss:.6f})")
                break

    print("-" * 65)

    print("\n── Оцениваем на тестовой выборке...")
    model.load_state_dict(torch.load(os.path.join(out_dir, "model.pt"),
                                     map_location=device, weights_only=True))

    model.eval()
    preds_norm, trues_norm = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            pred = model(xb)
            preds_norm.append(pred.cpu().numpy())
            trues_norm.append(yb.numpy())

    preds_norm = np.concatenate(preds_norm)
    trues_norm = np.concatenate(trues_norm)

    preds_hpa = preds_norm * scaler_y.scale_ + scaler_y.mean_
    trues_hpa = trues_norm * scaler_y.scale_ + scaler_y.mean_

    print("\n" + "=" * 45)
    print("  МЕТРИКИ НА ТЕСТОВОЙ ВЫБОРКЕ")
    print("=" * 45)
    metrics = {}
    for i, col in enumerate(["target_1h", "target_3h", "target_6h"]):
        hz   = ["1ч", "3ч", "6ч"][i]
        mae  = mean_absolute_error(trues_hpa[:, i], preds_hpa[:, i])
        rmse = np.sqrt(mean_squared_error(trues_hpa[:, i], preds_hpa[:, i]))
        mape = np.mean(np.abs((trues_hpa[:, i] - preds_hpa[:, i]) /
                               trues_hpa[:, i])) * 100
        metrics[col] = {"MAE_hPa": round(mae, 3),
                        "RMSE_hPa": round(rmse, 3),
                        "MAPE_%": round(mape, 4)}
        print(f"  +{hz:3s}  MAE={mae:.3f} гПа  RMSE={rmse:.3f} гПа  MAPE={mape:.3f}%")
    print("=" * 45)

    baseline_mae = mean_absolute_error(
        trues_hpa[:, 2],
        preds_hpa[:, 2] * 0 + trues_hpa[:, 2].mean()
    )
    print(f"\n  Baseline (среднее значение): MAE = {baseline_mae:.3f} гПа")
    print(f"  Наш LSTM лучше baseline в {baseline_mae / metrics['target_6h']['MAE_hPa']:.1f}× раз")

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(out_dir, "feature_cols.json"), "w") as f:
        json.dump({"feature_cols": CFG["feature_cols"],
                   "target_cols":  CFG["target_cols"],
                   "window_size":  CFG["window_size"]}, f, indent=2)

    print("\nСтроим графики...")
    plot_loss(train_losses, val_losses, out_dir)

    ts = df_test["timestamp"].values[W:]
    plot_predictions(preds_hpa, trues_hpa, ts, out_dir)
    plot_scatter(preds_hpa, trues_hpa, out_dir)

    print(f"\nВсё готово! Файлы в папке '{out_dir}/':")
    print(f"  model.pt          — веса модели")
    print(f"  scaler_X.pkl      — нормализатор признаков")
    print(f"  scaler_y.pkl      — нормализатор таргетов")
    print(f"  feature_cols.json — список признаков")
    print(f"  metrics.json      — метрики качества")
    print(f"  plots/            — кривые обучения и прогнозы")


if __name__ == "__main__":
    main()
