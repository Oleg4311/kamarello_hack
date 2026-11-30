# ShelfVision (kamarello_hack)

Прототип для хакатона Lenta Tech Life Hack: по видео торговых полок найти ценники, прочитать с них текст и выгрузить таблицу CSV/XLSX.

> **Что здесь настоящее.** Веб-интерфейс, очередь задач и выгрузка отчётов работают без ML. Распознавание выполняет отдельный worker и **только при наличии обученных весов детектора, которых в репозитории нет**. Локальное демо видео не анализирует: строки в нём синтетические.

[English summary](#english)

![Интерфейс в демо-режиме с синтетическими строками](docs/demo.png)

*Снимок локально запущенного демо: видео не анализировалось, все строки синтетические.*

## Команда

- **Олег Белий** ([Oleg4311](https://github.com/Oleg4311)) - full-stack разработчик, владелец репозитория.
- [Vladimir-Plat](https://github.com/Vladimir-Plat) - участник команды; по истории коммитов - скрипты подготовки данных, обучения и инференса детектора в `price_tag_detector/`.

Вклад участников виден в истории коммитов. Состояние на конец хакатона отмечено тегом [`hackathon`](https://github.com/Oleg4311/kamarello_hack/tree/hackathon).

## Что настоящее, а что заглушка

Имя файла `backend/app/services/mock_model.py` вводит в заблуждение: это единая точка входа worker'а, внутри которой есть и настоящий путь, и заглушки. Режим виден в метрике «Режим» в интерфейсе (`metrics.mode`).

| Условие | `metrics.mode` | Что в отчёте |
|---|---|---|
| `LENTA_USE_CV_DETECTOR=1` (по умолчанию), веса есть | `cv-detector-yolo11-tracking` | Результат YOLO-детекции, OCR и правил разбора по загруженному видео |
| `LENTA_USE_CV_DETECTOR=1`, весов нет или ничего не найдено | задача `failed` | Отчёта нет, подставных строк нет |
| `LENTA_USE_CV_DETECTOR=0`, в каталоге образцов есть CSV | `sample-csv-adapter` | **Не результат распознавания**: готовый CSV из `LENTA_SAMPLE_DATA_DIR`. Если имя видео не совпало ни с одним файлом, берётся **случайный** CSV |
| `LENTA_USE_CV_DETECTOR=0`, CSV нет | `generated-mock-adapter` | **Синтетика**: случайные товары, цены и координаты |

Дополнительно в настоящем режиме:

- если ни один найденный фрагмент не прошёл фильтр «похоже на ценник», в отчёт попадают до 20 лучших кандидатов с пометкой `rejected=no_price_tag_evidence` в `additional_info`;
- если OCR-движок не установлен или упал, строки остаются с координатами, но без текста;
- колонки `price1_qr`...`price4_qr`, `wholesale_level_*`, `action_*_qr` всегда пустые: разбор содержимого QR не реализован, заполняется только `qr_code_barcode`.

Метрик качества распознавания в репозитории нет, и этот README их не заявляет.

## Архитектура

```mermaid
flowchart LR
    U[Браузер] --> F[React + Vite]
    F -->|загрузка видео, опрос статуса| B[FastAPI: задачи и отчёты]
    W[Worker: локально или Colab] -->|опрос очереди, результат| B
    W --> D[YOLO11 + ByteTrack] --> O[PaddleOCR / EasyOCR] --> P[Правила разбора] --> Q[QR]
    B --> R[CSV / XLSX]
```

1. Frontend загружает видео в backend, тот создаёт задачу в статусе `queued`. Backend сам ML не запускает.
2. Worker опрашивает `/api/worker/jobs/next`, скачивает видео.
3. Детектор находит ценники и для каждого трека сохраняет лучший кадр (резкость, уверенность, площадь, пропорции, штраф за блики).
4. OCR читает кропы, правила извлекают название, цены, скидку, штрихкод (с проверкой контрольной суммы EAN), дату печати и другое.
5. Опционально результат уточняет локальная LLM (GGUF через `llama-cpp-python`), по умолчанию выключена.
6. Worker отправляет строки в backend, тот формирует CSV и XLSX.

| Каталог | Содержимое |
|---|---|
| `backend/` | API (`app/main.py`) и модули распознавания (`app/services/`), которые импортирует worker |
| `worker/` | Внешний обработчик задач |
| `frontend/` | Интерфейс на React и TypeScript |
| `price_tag_detector/` | Подготовка датасета, обучение и инференс детектора ([описание](price_tag_detector/README.md)) |
| `tests/`, `scripts/` | Тесты, локальное демо и smoke-проверка |

## Запуск демо

Одна команда (нужен Docker):

```bash
docker compose --profile demo up --build
```

Интерфейс: <http://localhost:5174>, документация API: <http://localhost:8765/docs>. Загрузите любой файл с расширением видео. **Видео не анализируется, все строки отчёта синтетические**, интерфейс это подписывает.

Без Docker (Python 3.10+, Node.js 20.19+ или 22.12+):

```bash
pip install -r backend/requirements.txt
npm ci --prefix frontend
python scripts/demo.py
```

Порты меняются так: `python scripts/demo.py --backend-port 8120 --frontend-port 3120`; для compose - переменными из [`.env.example`](.env.example) (`BACKEND_PORT`, `FRONTEND_PORT`, `VITE_API_URL`, `CORS_ORIGINS`).

Без `--profile demo` поднимаются только backend и frontend: задачи останутся в очереди, пока не подключится worker.

## Настоящее распознавание

Нужны обученные веса детектора ценников (`.pt`) и тяжёлые зависимости (torch, ultralytics, OCR-движки). Веса `.pt` - это pickle: загружайте только свои или из доверенного источника.

```bash
pip install -r worker/requirements.txt
export BACKEND_URL=http://localhost:8765
export LENTA_DETECTOR_MODEL_PATH=/path/to/best.pt
python worker/worker.py
```

**Без `BACKEND_URL` worker подключается к развёрнутому `https://kamarello-backend.onrender.com`.** Подробности: [`worker/README.md`](worker/README.md), все переменные - в [`.env.example`](.env.example).

## Развёртывание

Во время хакатона: frontend на Vercel (<https://kamarello-hack.vercel.app>), backend на Render (<https://kamarello-backend.onrender.com>). Бесплатный экземпляр может долго отвечать на первый запрос. Настройки описаны в [`DEPLOY.md`](DEPLOY.md). Слияние в `main` может автоматически запустить новое развёртывание.

## Тесты и CI

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest -q
npm run typecheck --prefix frontend && npm run build --prefix frontend
```

Тесты не обращаются к сети, не требуют torch, ultralytics, OCR-движков и весов и используют только синтетические данные. YOLO и OCR в них заменены заглушками, поэтому тесты **не проверяют качество распознавания**. CI выполняет эти проверки и поднимает демо через compose.

## Что сделано на хакатоне и после

**На хакатоне** (тег `hackathon`): интерфейс с историей обработок, FastAPI backend, внешний worker, цепочка YOLO11 + трекинг + OCR + правила + QR, опциональная LLM, скрипты обучения детектора, развёртывание на Vercel и Render.

**После хакатона** (доработки сделаны с помощью Claude Code):

- разбор OCR: названия заглавными буквами больше не искажаются заменой «О» на ноль; дата печати не читается как цена;
- добавлена зависимость `tabulate`: без неё результат OCR мог целиком отбрасываться;
- кропы по путям с кириллицей читаются и пишутся и на Windows;
- локальный запуск: разрешён CORS для порта 5174, история задач хранится рядом с файлами;
- backend: атомарный захват задач и запись истории, очистка имён файлов, 404 вместо ошибки для пропавшего отчёта, защита XLSX от формул и управляющих символов;
- worker переживает сбои сети и удаляет скачанные видео;
- интерфейс подписывает демо-режим, верно показывает время, принимает MKV/AVI без MIME-типа, не расползается из-за широкой таблицы;
- слишком большая загрузка корректно отклоняется и на Windows (раньше ошибка при удалении открытого файла);
- CSV в `backend/sample_data/` и демо-товары заменены выдуманными;
- демо одной командой, тесты, CI, закреплённые версии frontend, `SECURITY.md`, Dependabot.

## Ограничения

- Настоящее распознавание после доработок **не запускалось**: весов в репозитории нет, тяжёлые зависимости не устанавливались. Не проверены YOLO, PaddleOCR, EasyOCR, LLM и скрипты обучения.
- Развёрнутый backend сообщал `detector_model_exists: false` (проверка `/api/runtime`). Это ожидаемо: ML выполняет внешний worker, и без запущенного worker'а задачи остаются в очереди.
- Ветка DETR/DINOv2 в `price_tag_detector/` по статическому анализу нерабочая: `train.py` использует неимпортированный `DetrBackboneOutput`, а `infer.py` загружает веса в DETR с backbone ResNet-50.
- Правила разбора эвристические: цены ниже 10 и с пробелом между тысячами читаются неверно; цвет и дополнительная информация определяются по подстрокам.
- Выравнивание наклона и поиск QR перебором вариантов не оценивались по качеству и скорости.
- Нет аутентификации пользователей: история и отчёты доступны всем, кто знает адрес backend. См. [`SECURITY.md`](SECURITY.md).
- Задачи хранятся в JSON-файле, поддерживается один экземпляр backend; на Render без постоянного диска история теряется при перезапуске. Задача зависшего worker'а остаётся в `processing`.
- Этапы Sampling, Detection и OCR на шкале интерфейса переключаются по проценту прогресса, а не по реальным событиям.
- `backend/Dockerfile` умеет ставить OCR и LLM (`INSTALL_OCR`, `INSTALL_LLM`), но API их не использует.
- Примеры в `backend/sample_data/` **выдуманные**: сохранены только набор колонок и число строк, значения сгенерированы. Для оценки распознавания они непригодны. Прежние версии файлов остаются в истории Git.
- Лицензия не задана.

## English

Prototype built for the Lenta Tech Life Hack hackathon: shelf videos in, price-tag table (CSV/XLSX) out. React frontend, FastAPI job/report backend and an external worker running YOLO11 tracking, PaddleOCR/EasyOCR, rule-based parsing, QR reading and an optional local LLM.

- **Team:** Oleg Belii (Oleg4311, full-stack developer, repository owner) and Vladimir-Plat; see the commit history.
- **Demo:** `docker compose --profile demo up --build`, then open <http://localhost:5174>. The demo does **not** analyze video; all rows are synthetic.
- **Real recognition** needs trained detector weights, which are **not** in the repository. It was not run during the post-hackathon work, and no accuracy figures are claimed.
- **After the hackathon:** bug fixes, tests, CI and documentation, done with Claude Code. The `hackathon` tag marks the original state.
