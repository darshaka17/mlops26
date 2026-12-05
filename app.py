"""Local dashboard for comparing prediction distributions from CSV files."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

DEMO_DIR = Path(__file__).parent / "examples"


def parse_predictions(uploaded) -> pd.Series:
    frame = pd.read_csv(uploaded)
    if "prediction" not in frame.columns:
        raise ValueError("CSV должен содержать столбец prediction")
    values = pd.to_numeric(frame["prediction"], errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        raise ValueError("В столбце prediction нет числовых значений")
    return values


st.set_page_config(page_title="Анализ прогнозов цены", layout="wide")
st.title("Анализ прогнозов цены аренды")
st.write("Загрузите CSV со столбцом `prediction`. Можно сравнить базовую и новую выборки без доступа к S3 или API.")

baseline_file = st.file_uploader("Базовая выборка", type="csv", key="baseline")
current_file = st.file_uploader("Новая выборка", type="csv", key="current")

if baseline_file is None and current_file is None:
    st.info("Сейчас показан синтетический учебный пример. Это не прогнозы модели и не реальные объявления. Загрузите свои CSV, чтобы заменить пример.")
    sources = (
        ("Базовая", DEMO_DIR / "demo_baseline.csv"),
        ("Новая", DEMO_DIR / "demo_current.csv"),
    )
else:
    sources = (("Базовая", baseline_file), ("Новая", current_file))

samples = {}
for name, source in sources:
    if source is not None:
        try:
            samples[name] = parse_predictions(source)
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"{name}: {error}")

if samples:
    summary = pd.DataFrame({
        name: {
            "Объектов": len(values),
            "Среднее": values.mean(),
            "Медиана": values.median(),
            "P10": values.quantile(0.1),
            "P90": values.quantile(0.9),
            "Мин": values.min(),
            "Макс": values.max(),
        }
        for name, values in samples.items()
    }).T
    st.subheader("Сводка")
    st.dataframe(summary.round(2), use_container_width=True)

    combined = pd.concat(samples.values())
    bins = np.histogram_bin_edges(combined, bins="auto")
    if len(bins) > 101:
        bins = np.linspace(combined.min(), combined.max(), 101)
    if len(bins) < 2 or bins[0] == bins[-1]:
        center = float(combined.iloc[0])
        bins = np.array([center - 0.5, center + 0.5])

    left, right = st.columns(2)
    with left:
        st.subheader("Распределение прогнозов")
        fig, ax = plt.subplots()
        for name, values in samples.items():
            ax.hist(values, bins=bins, alpha=0.55, density=True, label=name)
        ax.set_xlabel("Прогноз цены")
        ax.set_ylabel("Плотность")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Квантили")
        fig, ax = plt.subplots()
        probabilities = np.linspace(0, 1, 101)
        for name, values in samples.items():
            ax.plot(probabilities, np.quantile(values, probabilities), label=name)
        ax.set_xlabel("Квантиль")
        ax.set_ylabel("Прогноз цены")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    if len(samples) == 2:
        change = samples["Новая"].median() - samples["Базовая"].median()
        st.metric("Изменение медианного прогноза", f"{change:+.2f}")
else:
    st.info("Загрузите хотя бы один CSV с прогнозами.")
