# Модуль «Планировщик» (`planner/`)

Агент интеграции с **Яндекс Календарём** (CalDAV) и **GigaChat-2** для системы `personalized_tutor`.

## Контракт (`contracts/planner.py`)
- `PlannerAgent.request(message: str) -> str` — принимает запрос на английском языке и возвращает JSON-строку.

## Настройка доступа к Яндекс Календарю (`.env`)
1. Включите двухфакторную аутентификацию (2FA) в [Яндекс ID](https://id.yandex.ru).
2. Перейдите в **Безопасность → Пароли приложений → Календарь** (CalDAV) и создайте пароль.
3. В корне репозитория создайте файл `.env`:
```env
GIGACHAT_AUTH_KEY=ваш_ключ_gigachat
YANDEX_CALDAV_URL=[https://caldav.yandex.ru](https://caldav.yandex.ru)
YANDEX_USER=ваш_логин@yandex.ru
YANDEX_APP_PASSWORD=пароль_приложения
```
