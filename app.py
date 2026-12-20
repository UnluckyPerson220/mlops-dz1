from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
BASE_EXAMPLE = ROOT / "examples" / "base_predictions.csv"
NEW_EXAMPLE = ROOT / "examples" / "new_predictions.csv"


def load_predictions(uploaded_file, fallback_path):
    if uploaded_file is not None:
        frame = pd.read_csv(uploaded_file)
        source = uploaded_file.name
    elif fallback_path.is_file():
        frame = pd.read_csv(fallback_path)
        source = fallback_path.name
    else:
        return None, None
    if "predicted_price" not in frame.columns:
        raise ValueError("В CSV нет колонки predicted_price")
    frame = frame.copy()
    frame["predicted_price"] = pd.to_numeric(frame["predicted_price"], errors="coerce")
    frame = frame.dropna(subset=["predicted_price"])
    return frame, source


def prediction_stats(frame):
    values = frame["predicted_price"]
    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std(ddof=0)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def histogram_chart(frame, title):
    chart_frame = frame[["predicted_price"]].copy()
    return (
        alt.Chart(chart_frame)
        .mark_bar()
        .encode(
            x=alt.X("predicted_price:Q", bin=alt.Bin(maxbins=30), title="predicted_price"),
            y=alt.Y("count()", title="число объектов"),
            tooltip=["count()"],
        )
        .properties(title=title, height=280)
    )


def comparison_chart(base_frame, new_frame):
    left = base_frame[["predicted_price"]].copy()
    left["sample"] = "base"
    right = new_frame[["predicted_price"]].copy()
    right["sample"] = "new"
    chart_frame = pd.concat([left, right], ignore_index=True)
    return (
        alt.Chart(chart_frame)
        .mark_boxplot()
        .encode(
            x=alt.X("sample:N", title="выборка"),
            y=alt.Y("predicted_price:Q", title="predicted_price"),
            color="sample:N",
        )
        .properties(title="Сравнение распределений", height=280)
    )


st.set_page_config(page_title="Анализ предсказаний", layout="wide")
st.title("Анализ предсказаний цены")
st.write("Загрузите CSV с колонкой predicted_price. API для этого не нужен.")

left_col, right_col = st.columns(2)
with left_col:
    base_file = st.file_uploader("Базовая выборка", type=["csv"], key="base")
with right_col:
    new_file = st.file_uploader("Новая выборка", type=["csv"], key="new")

try:
    base_frame, base_source = load_predictions(base_file, BASE_EXAMPLE)
    new_frame, new_source = load_predictions(new_file, NEW_EXAMPLE)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

if base_frame is None or new_frame is None:
    st.warning("Нужны два CSV: базовая и новая выборка.")
    st.stop()

st.write("Базовая выборка:", base_source)
st.write("Новая выборка:", new_source)

base_stats = prediction_stats(base_frame)
new_stats = prediction_stats(new_frame)

metric_cols = st.columns(4)
metric_cols[0].metric("Объектов в base", base_stats["count"])
metric_cols[1].metric("Объектов в new", new_stats["count"])
metric_cols[2].metric("Среднее base", f"{base_stats['mean']:.2f}")
metric_cols[3].metric("Среднее new", f"{new_stats['mean']:.2f}")

stats_table = pd.DataFrame(
    [
        {"sample": "base", **base_stats},
        {"sample": "new", **new_stats},
    ]
)
st.subheader("Статистики предсказаний")
st.dataframe(stats_table, use_container_width=True)

st.subheader("Распределение предсказаний")
hist_left, hist_right = st.columns(2)
with hist_left:
    st.altair_chart(histogram_chart(base_frame, "Базовая выборка"), use_container_width=True)
with hist_right:
    st.altair_chart(histogram_chart(new_frame, "Новая выборка"), use_container_width=True)

st.subheader("Сравнение базовой и новой выборок")
st.altair_chart(comparison_chart(base_frame, new_frame), use_container_width=True)
st.write(
    "Разница средних new и base:",
    f"{new_stats['mean'] - base_stats['mean']:.2f}",
)
st.write(
    "Разница медиан new и base:",
    f"{new_stats['median'] - base_stats['median']:.2f}",
)
