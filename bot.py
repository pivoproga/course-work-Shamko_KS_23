import os, sys, json, logging, io, warnings
from datetime import datetime, timedelta
from dotenv import load_dotenv

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from telegram import Update, ReplyKeyboardMarkup
from telegram.ext import (
    Application, CommandHandler, MessageHandler,
    ContextTypes, filters
)

from predict import PressurePredictor, format_forecast, classify_danger
from update_data import update_features

warnings.filterwarnings("ignore")
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

DATA_PATH        = "grodno_data/features.csv"
SUBSCRIBERS_FILE = "subscribers.json"
CHECK_INTERVAL   = 300
ALERT_MIN_CODE   = "HIGH"
ALERT_CODES      = {"HIGH", "CRITICAL"}

log.info("Загружаем модель LSTM...")
predictor = PressurePredictor()
log.info("Модель готова.")


def load_subscribers() -> set:
    try:
        with open(SUBSCRIBERS_FILE) as f:
            return set(json.load(f).get("ids", []))
    except FileNotFoundError:
        return set()

def save_subscribers(subs: set):
    with open(SUBSCRIBERS_FILE, "w") as f:
        json.dump({"ids": list(subs)}, f)


def generate_chart(result: dict, hours_back: int = 24) -> io.BytesIO:
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed")
    df = df.sort_values("timestamp")

    current_ts = pd.to_datetime(result["timestamp"])
    df = df[df["timestamp"] <= current_ts].tail(hours_back).reset_index(drop=True)

    ts   = df["timestamp"].tolist()
    pres = df["pressure_msl"].tolist()

    current_pres = result["current_hpa"]

    if ts and ts[-1] < current_ts - timedelta(minutes=5):
        ts.append(current_ts)
        pres.append(current_pres)

    fcast = result["forecast"]
    fc_times = [current_ts + timedelta(hours=1),
                current_ts + timedelta(hours=3),
                current_ts + timedelta(hours=6)]
    fc_vals  = [fcast["+1h"]["hpa"],
                fcast["+3h"]["hpa"],
                fcast["+6h"]["hpa"]]

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#0f0f11")
    ax.set_facecolor("#1a1a1f")

    ax.plot(ts, pres, color="#5b8dee", lw=1.5, label="Реальное давление")

    ax.plot([current_ts] + fc_times,
            [current_pres] + fc_vals,
            "--", color="#ff6b6b", lw=1.4, label="Прогноз LSTM")
    ax.scatter(fc_times, fc_vals, color="#ff6b6b", s=60, zorder=5)

    for t, v, lbl in zip(fc_times, fc_vals, ["+1ч", "+3ч", "+6ч"]):
        ax.annotate(f"{lbl}\n{v:.1f}", xy=(t, v),
                    xytext=(0, 10), textcoords="offset points",
                    color="#ff6b6b", fontsize=7.5, ha="center")

    ax.axvline(current_ts, color="#ffd93d", lw=1, linestyle=":", alpha=0.7)
    ax.text(current_ts, ax.get_ylim()[0] if pres else 1000,
            " Сейчас", color="#ffd93d", fontsize=8, va="bottom")

    y_min, y_max = min(pres + fc_vals) - 2, max(pres + fc_vals) + 2
    ax.set_ylim(y_min, y_max)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=6))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=7.5)
    ax.set_ylabel("Давление (гПа)", color="#888", fontsize=9)
    ax.set_title(f"Атмосферное давление — Гродно\n"
                 f"{current_ts.strftime('%d.%m.%Y %H:%M')}",
                 color="white", fontsize=11)
    ax.tick_params(colors="#888")
    ax.legend(facecolor="#1a1a1f", labelcolor="white", fontsize=8,
              loc="upper left")
    for sp in ax.spines.values():
        sp.set_color("#333")
    ax.grid(color="#333", linewidth=0.4)

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, facecolor="#0f0f11")
    buf.seek(0)
    plt.close()
    return buf


KEYBOARD = ReplyKeyboardMarkup(
    [["📊 Статус", "📈 Прогноз"],
     ["🔔 Подписаться", "🔕 Отписаться"],
     ["❓ Помощь"]],
    resize_keyboard=True,
)


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    name = update.effective_user.first_name
    text = (
        f"👋 Привет, *{name}*!\n\n"
        "Я бот мониторинга атмосферного давления в *Гродно*.\n\n"
        "🤖 Использую LSTM-нейросеть для прогноза давления на *+1ч, +3ч, +6ч* "
        "и предупреждаю об опасных изменениях для метеочувствительных людей.\n\n"
        "📋 *Команды:*\n"
        "/status — текущее давление и прогноз\n"
        "/forecast — прогноз с графиком\n"
        "/subscribe — оповещения при опасных изменениях\n"
        "/unsubscribe — отменить оповещения\n"
        "/help — подробная справка\n\n"
        "⚡ Нажмите кнопку ниже или введите команду:"
    )
    await update.message.reply_text(text, parse_mode="Markdown",
                                    reply_markup=KEYBOARD)


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("⏳ Считаем прогноз...")
    try:
        result = predictor.predict_latest(DATA_PATH)
        text   = format_forecast(result)
        await update.message.reply_text(text, parse_mode="Markdown")
    except Exception as e:
        log.error(f"cmd_status: {e}")
        await update.message.reply_text("❌ Ошибка при получении прогноза.")


async def cmd_forecast(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("📊 Строим график, секунду...")
    try:
        result = predictor.predict_latest(DATA_PATH)
        chart  = generate_chart(result)
        text   = format_forecast(result)
        await update.message.reply_photo(
            photo=chart, caption=text, parse_mode="Markdown"
        )
    except Exception as e:
        log.error(f"cmd_forecast: {e}")
        await update.message.reply_text("❌ Ошибка при построении графика.")


async def cmd_subscribe(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    subs    = load_subscribers()
    if chat_id in subs:
        await update.message.reply_text(
            "✅ Вы уже подписаны на оповещения.\n"
            "Вы получите сообщение, когда изменение давления за 3ч достигнет ≥4 гПа."
        )
    else:
        subs.add(chat_id)
        save_subscribers(subs)
        await update.message.reply_text(
            "🔔 *Подписка оформлена!*\n\n"
            "Вы будете получать оповещения при:\n"
            "🟠 Опасном изменении давления (≥4 гПа за 3ч)\n"
            "🔴 Критическом изменении (≥6 гПа за 3ч)\n\n"
            "Для отмены: /unsubscribe",
            parse_mode="Markdown"
        )


async def cmd_unsubscribe(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    subs    = load_subscribers()
    if chat_id in subs:
        subs.discard(chat_id)
        save_subscribers(subs)
        await update.message.reply_text(
            "🔕 Вы отписаны от оповещений.\n"
            "Чтобы подписаться снова — /subscribe"
        )
    else:
        await update.message.reply_text("Вы не были подписаны.")


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        "ℹ️ *Справка по боту*\n\n"
        "*Как работает прогноз:*\n"
        "Бот использует LSTM-нейросеть, обученную на 5 годах метеоданных Гродно "
        "(2019–2023). Модель анализирует последние 24 часа и предсказывает давление "
        "через 1, 3 и 6 часов.\n\n"
        "*Уровни опасности (по Δ за 3ч):*\n"
        "🟢 НОРМА     — изменение < 2 гПа\n"
        "🟡 ВНИМАНИЕ  — 2–4 гПа\n"
        "🟠 ОПАСНО    — 4–6 гПа\n"
        "🔴 КРИТИЧНО  — ≥ 6 гПа\n\n"
        "*Что означает для здоровья:*\n"
        "При быстром падении давления (ОПАСНО/КРИТИЧНО) у метеочувствительных людей "
        "возможны головная боль, слабость, обострение хронических заболеваний.\n\n"
        "*Точность модели (тест 2023 г.):*\n"
        "• Прогноз +1ч: MAE = 0.32 гПа\n"
        "• Прогноз +3ч: MAE = 0.53 гПа\n"
        "• Прогноз +6ч: MAE = 0.92 гПа\n\n"
        "📡 Данные обновляются каждый час."
    )
    await update.message.reply_text(text, parse_mode="Markdown")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    txt = update.message.text
    if "Статус"        in txt: await cmd_status(update, context)
    elif "Прогноз"     in txt: await cmd_forecast(update, context)
    elif "Подписаться" in txt: await cmd_subscribe(update, context)
    elif "Отписаться"  in txt: await cmd_unsubscribe(update, context)
    elif "Помощь"      in txt: await cmd_help(update, context)


async def hourly_check(context: ContextTypes.DEFAULT_TYPE):
    try:
        update_features()
        result = predictor.predict_latest(DATA_PATH)
        code   = result["danger"]["code"]

        prev_code = context.bot_data.get("last_danger_code", "LOW")
        context.bot_data["last_danger_code"] = code

        log.info(f"Проверка давления: {code} (было {prev_code})")

        if code in ALERT_CODES and (code != prev_code or prev_code not in ALERT_CODES):
            subs = load_subscribers()
            if not subs:
                return

            chart = generate_chart(result)
            text  = (
                f"🚨 *ОПОВЕЩЕНИЕ — {result['danger']['name']}*\n\n"
                + format_forecast(result)
            )
            log.info(f"Отправляем оповещение {len(subs)} подписчикам...")
            for chat_id in subs:
                try:
                    chart.seek(0)
                    await context.bot.send_photo(
                        chat_id=chat_id,
                        photo=chart,
                        caption=text,
                        parse_mode="Markdown",
                    )
                except Exception as e:
                    log.warning(f"Не удалось отправить {chat_id}: {e}")

    except Exception as e:
        log.error(f"hourly_check ошибка: {e}")


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    if not token:
        print("=" * 55)
        print("ОШИБКА: переменная TELEGRAM_BOT_TOKEN не задана.")
        print("Установите токен от @BotFather:")
        print('  Windows: set TELEGRAM_BOT_TOKEN=ваш_токен')
        print('  Затем снова запустите: python bot.py')
        print("=" * 55)
        return

    app = Application.builder().token(token).build()

    app.add_handler(CommandHandler("start",       cmd_start))
    app.add_handler(CommandHandler("status",      cmd_status))
    app.add_handler(CommandHandler("forecast",    cmd_forecast))
    app.add_handler(CommandHandler("subscribe",   cmd_subscribe))
    app.add_handler(CommandHandler("unsubscribe", cmd_unsubscribe))
    app.add_handler(CommandHandler("help",        cmd_help))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    app.job_queue.run_repeating(hourly_check, interval=CHECK_INTERVAL, first=30)

    print("=" * 50)
    print("Бот запущен. Нажмите Ctrl+C для остановки.")
    print(f"   Проверка давления каждые {CHECK_INTERVAL//60} минут.")
    print("=" * 50)

    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
