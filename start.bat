@echo off
chcp 65001 > nul
echo ============================================================
echo  Система мониторинга атмосферного давления - Гродно
echo ============================================================

if not exist ".env" (
    echo ОШИБКА: файл .env не найден.
    echo Создайте файл .env и добавьте в него строку:
    echo   TELEGRAM_BOT_TOKEN=ваш_токен_от_BotFather
    pause
    exit /b 1
)

echo [1/2] Обновляем данные о давлении...
python update_data.py

echo [2/2] Запускаем Telegram-бот...
python bot.py

pause
