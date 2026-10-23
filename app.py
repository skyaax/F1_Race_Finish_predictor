"""Streamlit frontend for the F1 Race Finish Predictor."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

import util


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "f1_data.db"
CSV_PATH = BASE_DIR / "f1_data.csv"
MODEL_PATH = BASE_DIR / "model_f1.joblib"
FEATURE_COLUMNS = list(util.FEATURE_COLUMNS)

st.set_page_config(
    page_title="F1 Race Finish Predictor",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
        background-color: #111318;
        color: #f5f5f5;
    }
    [data-testid="stMetric"] {
        background-color: #1b1e24;
        border-left: 4px solid #e10600;
        padding: 12px;
        border-radius: 4px;
    }
    h1, h2, h3 { color: #f5f5f5; }
    .stButton > button {
        background-color: #e10600;
        color: white;
        border: 0;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_ml_data() -> pd.DataFrame:
    """Load the engineered model dataset once per session."""
    return pd.read_csv(CSV_PATH)


@st.cache_data
def load_race_data() -> pd.DataFrame:
    """Return a reusable joined view of the normalized race tables."""
    query = """
        SELECT
            r.race_id, r.season, r.round, r.race_name, r.race_date,
            d.driver_id, d.full_name,
            c.name AS constructor_name,
            rr.grid_position, rr.finish_position, rr.points, rr.status,
            qr.position AS qualifying_position,
            qr.q1, qr.q2, qr.q3
        FROM races AS r
        JOIN race_results AS rr ON rr.race_id = r.race_id
        JOIN drivers AS d ON d.driver_id = rr.driver_id
        LEFT JOIN constructors AS c ON c.constructor_id = rr.constructor_id
        LEFT JOIN qualifying_results AS qr
            ON qr.race_id = rr.race_id AND qr.driver_id = rr.driver_id
        ORDER BY r.season, r.round, rr.finish_position
    """
    with sqlite3.connect(DB_PATH) as connection:
        return pd.read_sql_query(query, connection)


@st.cache_data
def load_database_counts() -> dict[str, int]:
    """Load the headline entity counts from SQLite."""
    tables = {
        "Drivers": "drivers",
        "Teams": "constructors",
        "Circuits": "circuits",
        "Races": "races",
    }
    with sqlite3.connect(DB_PATH) as connection:
        return {
            label: int(
                pd.read_sql_query(f"SELECT COUNT(*) AS count FROM {table}", connection)
                .iloc[0]["count"]
            )
            for label, table in tables.items()
        }


@st.cache_resource
def load_model() -> Any:
    """Load the serialized estimator only when a prediction is requested."""
    return joblib.load(MODEL_PATH)


def _finite_value(value: Any, fallback: float = 0.0) -> float:
    """Convert nullable feature values to safe numeric widget defaults."""
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return fallback if pd.isna(numeric) else float(numeric)


def _safe_options(data: pd.DataFrame, column: str, fallback: list[Any]) -> list[Any]:
    if column not in data or data.empty:
        return fallback
    values = data[column].dropna().unique().tolist()
    return sorted(values) if values else fallback


def render_eda(race_data: pd.DataFrame, ml_data: pd.DataFrame) -> None:
    st.title("📊 Race Insights & EDA")
    st.caption("Historical performance across the 2021–2024 Formula 1 seasons.")

    try:
        counts = load_database_counts()
        metric_columns = st.columns(4)
        for column, (label, value) in zip(metric_columns, counts.items()):
            column.metric(label, f"{value:,}")
    except Exception as exc:
        st.warning(f"Database metrics are unavailable: {exc}")

    if race_data.empty:
        st.warning("No race data is available for the exploratory views.")
        return

    left, right = st.columns(2)
    with left:
        st.subheader("Qualifying vs. race finish")
        qualifying = race_data.dropna(subset=["grid_position", "finish_position"])
        if qualifying.empty:
            st.warning("There are no complete grid and finish records to plot.")
        else:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.scatterplot(
                data=qualifying,
                x="grid_position",
                y="finish_position",
                hue="season",
                palette="Reds",
                alpha=0.65,
                ax=ax,
            )
            ax.invert_xaxis()
            ax.invert_yaxis()
            ax.set(xlabel="Starting grid position", ylabel="Final classification")
            ax.grid(alpha=0.15)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with right:
        st.subheader("Average gained positions")
        gained = race_data.dropna(subset=["grid_position", "finish_position"])
        gained = gained[gained["grid_position"] > 0].copy()
        if gained.empty:
            st.warning("There are no valid grid positions for the overtaking chart.")
        else:
            gained["positions_gained"] = (
                gained["grid_position"] - gained["finish_position"]
            )
            overtakers = (
                gained.groupby("full_name")["positions_gained"]
                .mean()
                .sort_values()
            )
            fig, ax = plt.subplots(figsize=(8, 7))
            colors = ["#e10600" if value >= 0 else "#777b85" for value in overtakers]
            overtakers.plot.barh(color=colors, ax=ax)
            ax.axvline(0, color="white", linewidth=0.8)
            ax.set(xlabel="Mean positions gained (positive is better)", ylabel="")
            ax.grid(axis="x", alpha=0.15)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    st.subheader("Dominance analysis & title fights")
    title_data = race_data[
        (race_data["season"] == 2021)
        & race_data["full_name"].isin(["Lewis Hamilton", "Max Verstappen"])
    ].copy()
    if title_data.empty:
        st.warning("The 2021 Hamilton–Verstappen records are unavailable.")
    else:
        title_data["points"] = pd.to_numeric(title_data["points"], errors="coerce").fillna(0)
        title_data["cumulative_points"] = title_data.groupby("full_name")["points"].cumsum()
        fig, ax = plt.subplots(figsize=(12, 4.5))
        sns.lineplot(
            data=title_data,
            x="round",
            y="cumulative_points",
            hue="full_name",
            marker="o",
            palette={"Lewis Hamilton": "#00a19c", "Max Verstappen": "#3671c6"},
            ax=ax,
        )
        ax.set(xlabel="2021 championship round", ylabel="Cumulative points")
        ax.grid(alpha=0.15)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    points_view = st.radio(
        "Points view",
        ["2021 title fight", "Total points by driver (2021–2024)"],
        horizontal=True,
    )
    if points_view == "Total points by driver (2021–2024)":
        points = (
            race_data.groupby("full_name", as_index=False)["points"]
            .sum()
            .sort_values("points", ascending=False)
        )
        fig, ax = plt.subplots(figsize=(11, 5))
        sns.barplot(data=points, x="points", y="full_name", color="#e10600", ax=ax)
        ax.set(xlabel="Total points", ylabel="")
        ax.grid(axis="x", alpha=0.15)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with st.expander("🔍 View Raw ML-Ready Data"):
        if ml_data.empty:
            st.warning("The engineered CSV is empty.")
        else:
            st.dataframe(ml_data, width="stretch", hide_index=True)


def render_predictor(race_data: pd.DataFrame, ml_data: pd.DataFrame) -> None:
    st.title("🔮 Live Race Finish Predictor")
    st.caption("Resolve historical features automatically, or simulate a hypothetical race.")

    drivers = _safe_options(race_data, "full_name", _safe_options(ml_data, "full_name", []))
    tracks = _safe_options(race_data, "race_name", _safe_options(ml_data, "race_name", []))
    seasons = [2021, 2022, 2023, 2024]
    if not drivers or not tracks:
        st.warning("Driver and track choices cannot be loaded from the project data.")
        return

    with st.form("prediction_form"):
        first, second, third = st.columns(3)
        driver_name = first.selectbox("Driver", drivers)
        track_name = second.selectbox("Track", tracks)
        season = third.selectbox("Season", seasons, index=len(seasons) - 1)
        grid_position = st.slider("Starting grid position", 1, 20, 5)
        manual = st.toggle("Enable Manual Feature Overrides", value=False)

        try:
            automatic_features = util.build_features(
                driver_name=driver_name,
                track_name=track_name,
                season=int(season),
                grid_position=grid_position,
                df=ml_data,
            )
        except Exception as exc:
            automatic_features = pd.DataFrame()
            st.warning(f"Historical feature resolution failed: {exc}")

        if not automatic_features.empty:
            st.caption("Resolved feature vector")
            st.dataframe(automatic_features, width="stretch", hide_index=True)

        values: dict[str, float] = {}
        if manual:
            st.markdown("#### Manual feature overrides")
            widget_columns = st.columns(4)
            limits = {
                "q2_seconds": (0.0, 120.0, 0.1),
                "q3_seconds": (0.0, 120.0, 0.1),
                "driver_form_last5": (0.0, 25.0, 0.1),
                "constructor_form_last5": (0.0, 25.0, 0.1),
                "circuit_avg_finish": (0.0, 25.0, 0.1),
                "circuit_avg_points": (0.0, 30.0, 0.1),
                "circuit_avg_gained_positions": (-20.0, 20.0, 0.1),
            }
            for index, (name, (minimum, maximum, step)) in enumerate(limits.items()):
                default = _finite_value(
                    automatic_features[name].iloc[0]
                    if name in automatic_features
                    else 0.0
                )
                values[name] = widget_columns[index % 4].number_input(
                    name.replace("_", " ").title(),
                    min_value=minimum,
                    max_value=maximum,
                    value=min(max(default, minimum), maximum),
                    step=step,
                    key=f"manual_{name}",
                )

        submitted = st.form_submit_button("🏁 Calculate Predicted Finish", width="stretch")

    if not submitted:
        return
    if automatic_features.empty:
        st.error("Prediction cannot run until a valid feature vector is resolved.")
        return

    try:
        feature_kwargs = values if manual else {}
        features = util.build_features(
            driver_name=driver_name,
            track_name=track_name,
            season=int(season),
            grid_position=grid_position,
            df=ml_data,
            **feature_kwargs,
        )
        prediction = float(load_model().predict(features)[0])
        predicted_position = max(1, int(round(prediction)))
        st.success(f"Predicted finish: **P{predicted_position}**")
        result_left, result_right = st.columns(2)
        result_left.metric("Raw regression score", f"{prediction:.2f}")
        result_right.metric("Rounded classification", f"P{predicted_position}")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")


def main() -> None:
    with st.sidebar:
        st.header("🏎️ F1 Race Control")
        mode = st.radio(
            "Navigate",
            ["📊 Race Insights & EDA", "🔮 Race Finish Predictor"],
        )
        st.caption("Historical data: 2021–2024")

    try:
        race_data = load_race_data()
    except Exception as exc:
        race_data = pd.DataFrame()
        st.warning(f"Could not load SQLite data: {exc}")

    try:
        ml_data = load_ml_data()
    except Exception as exc:
        ml_data = pd.DataFrame()
        st.warning(f"Could not load engineered CSV data: {exc}")

    if mode == "📊 Race Insights & EDA":
        render_eda(race_data, ml_data)
    else:
        render_predictor(race_data, ml_data)


if __name__ == "__main__":
    main()
