# Система мониторинга атмосферного давления

Telegram-бот с LSTM-нейросетью для прогноза атмосферного давления в Гродно на +1ч, +3ч и +6ч вперёд. Оповещает метеочувствительных людей об опасных изменениях давления. Интегрируется с Home Assistant через REST API.

---

## Данные об авторе

| Поле | Значение |
|---|---|
| **ФИО** | Шамко Кирилл Сергеевич |
| **Логин** | Shamko_KS_23 |
| **Курс / Семестр** | 3 курс, 6 семестр |
| **Специальность** | Кибербезопасность |
| **Вид проекта** | Курсовая работа |

---

## Архитектура системы

```
Open-Meteo API → update_data.py → grodno_data/features.csv
                                           │
                              train_lstm.py (обучение один раз)
                                           │
                                    lstm_model/model.pt
                                           │
                    ┌──────────────────────┴──────────────────────┐
                    │                                             │
              bot.py (Telegram)                        api_server.py (REST)
                    │                                             │
              Пользователь                             Home Assistant
```

---

## Компоненты

- **`train_lstm.py`** — обучение LSTM-модели на 5 годах данных Гродно (2019–2023). Результат сохраняется в `lstm_model/`.
- **`predict.py`** — инференс: загружает модель и возвращает прогноз на +1ч/+3ч/+6ч.
- **`bot.py`** — Telegram-бот: команды `/status`, `/forecast`, `/subscribe`, `/unsubscribe`.
- **`api_server.py`** — Flask REST API для интеграции с Home Assistant (`GET /forecast`, `GET /health`).
- **`update_data.py`** — дообновляет `features.csv` свежими почасовыми данными с Open-Meteo.
- **`fetch_grodno_data.py`** — первичный сбор исторических данных (запускается один раз).

---

## Требования

- Python 3.10+
- pip
- GPU не обязателен (CUDA ускоряет обучение, инференс работает и на CPU)

---

## Как запустить

### 1. Клонируйте репозиторий

```bash
git clone https://github.com/Shamko-KS/pressure-monitor.git
cd pressure-monitor
```

### 2. Установите зависимости

```bash
pip install -r requirements.txt
```

> Для GPU (CUDA): установите PyTorch вручную с [pytorch.org](https://pytorch.org/get-started/locally/)

### 3. Настройте токен бота

Создайте файл `.env` в корне проекта:

```
TELEGRAM_BOT_TOKEN=ваш_токен_от_BotFather
```

Токен получить у [@BotFather](https://t.me/BotFather) в Telegram.

### 4. Загрузите актуальные данные о давлении

```bash
python update_data.py
```

### 5. Запустите Telegram-бот

```bash
python bot.py
```

> **Или двойной клик по `start.bat`** — скрипт выполнит шаги 4 и 5 автоматически.

---

## Дополнительно: REST API для Home Assistant

```bash
python api_server.py
```

Эндпоинты:
- `GET /forecast` — текущий прогноз (JSON)
- `GET /health` — проверка работоспособности
- `GET /history` — давление за последние 48ч

---

## Дополнительно: переобучение модели

Только если нужно обучить заново (занимает ~10–30 мин):

```bash
python fetch_grodno_data.py   # сбор исторических данных 2019–2023
python train_lstm.py          # обучение LSTM
```

---

## Точность модели (тестовая выборка 2023 г.)

| Горизонт | MAE |
|---|---|
| +1 час | 0.32 гПа |
| +3 часа | 0.53 гПа |
| +6 часов | 0.92 гПа |

---

## Команды Telegram-бота

| Команда | Описание |
|---|---|
| `/start` | Приветствие и инструкция |
| `/status` | Текущее давление и прогноз |
| `/forecast` | Прогноз с графиком |
| `/subscribe` | Подписаться на оповещения |
| `/unsubscribe` | Отписаться от оповещений |
| `/help` | Справка |
