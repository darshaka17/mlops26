# Airbnb MLOps — запуск в VS Code

Курсовой проект ML/DLOps. Ноутбук `01_read_data.ipynb` читает CSV из S3 и при ошибке доступа или сети переходит к локальной копии.

Обычная среда: **Windows, VS Code и окружение Conda `mlops26` с Python 3.11**.
Инструкция для Google Colab сохранена в [README_Colab.md](README_Colab.md).

## 1. Открыть проект

1. В VS Code откройте папку репозитория `mlops26` через **File → Open Folder**.
2. Установите расширения Microsoft **Python** (`ms-python.python`) и **Jupyter** (`ms-toolsai.jupyter`).
3. Откройте встроенный терминал PowerShell. Команды ниже выполняются из корня проекта.

## 2. Подготовить окружение

Если команда `conda` не распознаётся, подключите установленную Anaconda к текущему PowerShell:

```powershell
& "$env:USERPROFILE\anaconda3\Scripts\conda.exe" shell.powershell hook | Out-String | Invoke-Expression
```

Эта команда предполагает установку Anaconda в `%USERPROFILE%\anaconda3`. При другом расположении укажите фактический путь к `conda.exe`.

Если окружение `mlops26` ещё не создано, создайте его из файла проекта:

```powershell
conda env create -f environment.yml
```

Активируйте окружение, установите зависимости через pip и зарегистрируйте ядро ноутбука:

```powershell
conda activate mlops26
python -m pip install pandas boto3 ipykernel
python -m ipykernel install --user --name mlops26 --display-name "Python (mlops26)"
python --version
```

Ожидаемая версия — `Python 3.11.x`. При следующих запусках достаточно активировать готовое окружение и выбрать его ядро в ноутбуке.

## 3. Подготовить данные и ключи

Источник данных по материалам семинара: Inside Airbnb.
Учебная копия: `s3://mlops26-course-bucket/prepared/train.csv`.
S3 endpoint: `https://storage.yandexcloud.net`, регион: `ru-central1`.

Разместите файлы так:

```text
mlops26/
├── 01_read_data.ipynb
├── environment.yml
├── secretkeys.py
└── data/
    └── train.csv
```

Также поддерживается `train.csv` прямо в корне проекта. Ноутбук сначала выбирает этот файл, а при его отсутствии использует `data/train.csv`.

В локальном `secretkeys.py` должны быть переменные:

```python
access_key = "<идентификатор ключа доступа>"
secret_key = "<секретный ключ>"
```

Ноутбук импортирует их как `KEY_ID` и `ACCESS_KEY`. Реальные ключи храните только в `secretkeys.py`, который исключён из Git.

## 4. Запустить ноутбук в VS Code

1. Откройте `01_read_data.ipynb`.
2. Справа сверху нажмите **Select Kernel** и выберите ядро окружения `mlops26` — **Python (mlops26)** или соответствующий Python 3.11 из списка окружений.
3. Выполните первую ячейку. Путь `sys.executable` должен указывать на `anaconda3\envs\mlops26\python.exe` при стандартном расположении Anaconda.
4. Выполняйте ячейки сверху вниз кнопками запуска или командой **Run All**.

Python-код, включая `import` и вызовы функций, выполняйте в кодовых ячейках ноутбука. Команды установки окружения из раздела 2 выполняйте в терминале PowerShell.

Относительные пути считаются от рабочей папки ядра. Если локальные файлы не находятся, проверьте её отдельной ячейкой:

```python
from pathlib import Path

print(Path.cwd())
```

Рабочая папка должна быть корнем проекта `mlops26`, где лежат ноутбук и `secretkeys.py`.

## 5. Проверить чтение

В ноутбуке уже есть вызовы для обычного чтения и перехода к локальному CSV:

```python
df = read_data(S3_BUCKET, S3_KEY, LOCAL_PATH)
df_local = read_data(S3_BUCKET, S3_KEY + ".missing", LOCAL_PATH)
```

Первый вызов при доступном S3 возвращает удалённую таблицу. Второй намеренно обращается к отсутствующему объекту, выводит тип ошибки и читает локальный файл.

Для ручной проверки ошибок раскомментируйте по одному вызову:

```python
# read_data(S3_BUCKET, S3_KEY + ".missing")
# read_data(S3_BUCKET, S3_KEY + ".missing", "absent.csv")
```

Ожидаемые результаты: исходная ошибка S3 без запасного пути и `FileNotFoundError` при отсутствующем локальном файле. Ошибки разбора CSV также должны оставаться видимыми. После проверки закомментируйте вызовы обратно.

## Перед pull request

- Проверьте обычное чтение и переход к локальной копии.
- Очистите выводы ячеек и сохраните ноутбук.
- Добавляйте в коммит `01_read_data.ipynb`, `README.md`, `README_Colab.md` и `.gitignore`.
- CSV, `secretkeys.py` и `.ipynb_checkpoints/` исключены через `.gitignore` и остаются локально.
