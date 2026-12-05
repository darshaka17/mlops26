# Прогноз цены аренды объявлений Inside Airbnb

Курсовой проект MLOps: данные из S3, регрессия цены `price`, воспроизводимый `sklearn Pipeline`, batch-обучение в Docker и FastAPI для инференса. Источник — `s3://mlops26-course-bucket/prepared/listings.csv` в Yandex Object Storage. Данные не хранятся в Git.

## Структура

- `01_read_data.ipynb` — исходная работа с чтением данных.
- `01_training.ipynb` — чтение S3, разделение, обучение и оценка.
- `02_pipeline.ipynb` — сохранение и загрузка полного Pipeline.
- `model_utils.py` — общие функции данных, признаков, модели и метрик.
- `train.py`, `Dockerfile.train` — batch-обучение.
- `api.py`, `Dockerfile.api` — сервис прогнозирования.
- `compose.yaml` — последовательный запуск train и api с общим volume.

## Доступ к данным

Нужны ключи доступа к учебному бакету. Передайте их через переменные окружения `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. Дополнительно можно изменить `S3_ENDPOINT_URL` (по умолчанию `https://storage.yandexcloud.net`) и `AWS_DEFAULT_REGION` (по умолчанию `ru-central1`). Ключи нельзя записывать в репозиторий или ноутбуки.

В PowerShell, например, задайте переменные в текущей сессии из своего защищённого источника:

```powershell
$env:AWS_ACCESS_KEY_ID = "<ваш идентификатор>"
$env:AWS_SECRET_ACCESS_KEY = "<ваш секретный ключ>"
```

Локальная разработка: Python 3.11, `python -m pip install -r requirements.txt`. Запускайте ноутбуки из корня репозитория по порядку. `01_training.ipynb` и `02_pipeline.ipynb` обращаются к S3 без предварительного скачивания. Тренировочная и тестовая части разделяются по `listing_id`, чтобы снимки одного объявления не попали в обе выборки. Числовые пропуски заполняются медианой, категории кодируются OneHotEncoder только после подгонки на train. Метрики: MAE, RMSE, R².

## Docker

После установки Docker Desktop и настройки переменных окружения:

```powershell
docker compose up --build
```

Сервис `train` прочитает CSV из S3, обучит Pipeline, выведет метрики и завершится с кодом 0. `model.pkl` появится в именованном volume `model_artifacts`. Затем запустится `api` на порту 8000 и загрузит модель из того же volume. Файл модели в Git не добавляется. Отдельно запустить обучение: `docker compose up --build --abort-on-container-exit train`.

Пример HTTP-запроса из PowerShell:

```powershell
$body = @{
  latitude = 51.5111; longitude = -0.19825; accommodates = 2
  bathrooms = 1; bedrooms = 1; beds = 1; minimum_nights = 4
  neighbourhood_cleansed = "Kensington and Chelsea"
  property_type = "Entire rental unit"; room_type = "Entire home/apt"
} | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType 'application/json' -Body $body
```

Ответ: JSON с числовым полем `prediction` (прогноз цены в единицах исходного CSV).

## MLflow

Запустите `03_mlflow.ipynb` после настройки S3-переменных. Ноутбук проведёт два запуска с разным `max_leaf_nodes`, запишет параметры, тестовые метрики и обученный `model.pkl` как артефакт каждого запуска. Tracking хранится в локальном `mlflow.db`, который исключён из Git; сравнительная таблица сохранена в выводе ноутбука.

## Тесты

`python -m pytest -q` проверяет чтение и подготовку CSV с подставным S3-клиентом, преобразования и предсказания Pipeline, сохранение/загрузку модели и HTTP-эндпоинт через FastAPI TestClient. Реальные S3-ключи, Docker и полное обучение для тестов не нужны.

GitHub Actions запускает те же тесты при `push` и `pull_request` без S3-секретов и Docker.

## Streamlit

Для быстрой проверки двух графиков **без доступа к S3 и без обученной модели** установите зависимости и запустите приложение из корня репозитория:

~~~powershell
python -m pip install -r requirements.txt
streamlit run app.py
~~~

Страница сразу откроет две визуализации на [базовом](examples/demo_baseline.csv) и [новом](examples/demo_current.csv) синтетических CSV. Над графиками явно указано, что это учебные числа, а не реальные объявления и не прогнозы модели. Преподаватель может проверить также загрузку файлов: выберите эти CSV в двух полях страницы. После загрузки хотя бы одного файла приложение показывает загруженные данные вместо примера.

Запустите `streamlit run app.py` из корня проекта. Загрузите один или два CSV со столбцом `prediction` (числовой прогноз цены); дополнительные столбцы допускаются. Интерфейс показывает число объектов, среднее, медиану, P10/P90, минимум/максимум, гистограмму и график квантилей. При загрузке двух файлов выводится изменение медианного прогноза. Истинные цены и доступ к API для просмотра распределений не требуются.

Чтобы создать два CSV для демонстрации, сначала выполните `02_pipeline.ipynb` — он создаст локальный `model.pkl`. Затем запустите `python export_predictions.py` с настроенными S3-переменными. Скрипт возьмёт отложенные объявления из самого раннего и последнего снимков и создаст локальные `predictions_baseline.csv` и `predictions_current.csv`. Оба файла исключены из Git; загрузите их в Streamlit.
