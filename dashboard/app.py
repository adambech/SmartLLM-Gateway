from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

try:
    from dashboard.data import (
        DashboardMetrics,
        calculate_metrics,
        load_request_logs,
    )
except ModuleNotFoundError:
    from data import (  # type: ignore[no-redef]
        DashboardMetrics,
        calculate_metrics,
        load_request_logs,
    )

from smartllm_gateway.core.config import settings

STATUS_LABELS = {
    "cache_hit": "Cache hit",
    "cache_miss": "Cache miss",
    "cache_disabled": "Cache disabled",
}
STATUS_COLORS = {
    "Cache hit": "#0f766e",
    "Cache miss": "#2563eb",
    "Cache disabled": "#b45309",
}
MODEL_COLORS = {
    "cheap": "#0f766e",
    "expensive": "#b45309",
}


@st.cache_data(ttl=30, show_spinner=False)
def load_all_logs(database_path: str) -> pd.DataFrame:
    return load_request_logs(Path(database_path))


@st.cache_data(ttl=30, show_spinner=False)
def load_filtered_logs(
    database_path: str,
    start_date: date,
    end_date: date,
    statuses: tuple[str, ...],
    models: tuple[str, ...],
) -> pd.DataFrame:
    return load_request_logs(
        Path(database_path),
        start_date=start_date,
        end_date=end_date,
        statuses=statuses or None,
        models=models or None,
    )


def status_label(value: object) -> object:
    if isinstance(value, str):
        return STATUS_LABELS.get(value, value)

    return value


def truncate_query(value: object, limit: int = 110) -> str:
    if not isinstance(value, str):
        return "-"

    if len(value) <= limit:
        return value

    return value[: limit - 3].rstrip() + "..."


def format_cost(value: object) -> str:
    if pd.isna(value):
        return "-"

    return f"${float(value):,.8f}"


def format_latency(value: object) -> str:
    if pd.isna(value):
        return "-"

    return f"{float(value):,.1f}"


def format_token_count(value: object) -> str:
    if pd.isna(value):
        return "-"

    return f"{int(value):,}"


def style_figure(
    figure,
    *,
    title: str,
    x_title: str,
    y_title: str,
    height: int = 330,
):
    figure.update_layout(
        title=title,
        template="plotly_white",
        height=height,
        margin={"l": 24, "r": 24, "t": 56, "b": 24},
        xaxis_title=x_title,
        yaxis_title=y_title,
        showlegend=False,
    )

    return figure


def render_kpis(metrics: DashboardMetrics) -> None:
    columns = st.columns(4)

    with columns[0]:
        st.metric("Total requests", f"{metrics.total_requests:,}")
        st.caption("Requests matching the current filters.")

    with columns[1]:
        st.metric(
            "Cache-hit rate",
            (
                f"{metrics.cache_hit_rate:.1%}"
                if metrics.cache_hit_rate is not None
                else "N/A"
            ),
        )
        st.caption(
            f"{metrics.cache_hits:,} cache hits of {metrics.total_requests:,} requests."
        )

    with columns[2]:
        if metrics.estimated_cost_records == 0:
            st.metric("Estimated cost", "N/A")
            st.caption("No estimated-cost measurements in this selection.")
        else:
            st.metric(
                "Estimated cost",
                format_cost(metrics.total_estimated_cost),
            )
            st.caption(
                "Approximate cost; not a provider invoice. "
                f"{metrics.estimated_cost_records:,} records with cost data."
            )

    with columns[3]:
        st.metric(
            "Average model latency",
            (
                f"{metrics.average_latency_ms:,.1f} ms"
                if metrics.average_latency_ms is not None
                else "N/A"
            ),
        )
        st.caption(
            "Excludes cache hits and NULL latency. "
            f"{metrics.latency_records:,} measured executions."
        )


def render_volume_chart(logs: pd.DataFrame) -> None:
    volume = (
        logs.assign(date=logs["created_at"].dt.floor("D"))
        .groupby("date", as_index=False)
        .size()
        .rename(columns={"size": "requests"})
    )

    figure = px.line(
        volume,
        x="date",
        y="requests",
        markers=True,
    )
    figure.update_traces(line_color="#2563eb")

    st.plotly_chart(
        style_figure(
            figure,
            title="Request volume over time",
            x_title="Date",
            y_title="Requests",
        ),
        width="stretch",
    )


def render_status_chart(logs: pd.DataFrame) -> None:
    counts = logs["status"].value_counts().rename_axis("status")
    status_frame = counts.reset_index(name="requests")
    status_frame["label"] = status_frame["status"].map(status_label)
    status_order = {
        "cache_hit": 0,
        "cache_miss": 1,
        "cache_disabled": 2,
    }
    status_frame["sort_order"] = status_frame["status"].map(status_order).fillna(99)
    status_frame = status_frame.sort_values("sort_order")

    figure = px.bar(
        status_frame,
        x="label",
        y="requests",
        color="label",
        color_discrete_map=STATUS_COLORS,
    )

    st.plotly_chart(
        style_figure(
            figure,
            title="Request status distribution",
            x_title="Status",
            y_title="Requests",
        ),
        width="stretch",
    )


def render_model_chart(logs: pd.DataFrame) -> None:
    model_logs = logs.dropna(subset=["selected_model"])

    if model_logs.empty:
        st.info("No model executions in the current selection.")
        return

    model_frame = (
        model_logs["selected_model"]
        .value_counts()
        .rename_axis("model")
        .reset_index(name="requests")
    )

    figure = px.bar(
        model_frame,
        x="model",
        y="requests",
        color="model",
        color_discrete_map=MODEL_COLORS,
    )

    st.plotly_chart(
        style_figure(
            figure,
            title="Cheap vs. expensive model usage",
            x_title="Model",
            y_title="Requests",
        ),
        width="stretch",
    )


def render_cost_chart(logs: pd.DataFrame) -> None:
    cost_logs = logs.dropna(subset=["estimated_cost"])

    if cost_logs.empty:
        st.info("No estimated-cost data in the current selection.")
        return

    cost_frame = (
        cost_logs.assign(date=cost_logs["created_at"].dt.floor("D"))
        .groupby("date", as_index=False)["estimated_cost"]
        .sum()
    )

    figure = px.line(
        cost_frame,
        x="date",
        y="estimated_cost",
        markers=True,
    )
    figure.update_traces(line_color="#b45309")
    figure.update_yaxes(tickformat=".8f", tickprefix="$")

    st.plotly_chart(
        style_figure(
            figure,
            title="Estimated cost over time (approximate)",
            x_title="Date",
            y_title="Estimated cost (USD)",
        ),
        width="stretch",
    )


def render_latency_chart(logs: pd.DataFrame) -> None:
    latency_logs = logs.loc[
        (logs["status"] != "cache_hit") & logs["latency_ms"].notna(),
        "latency_ms",
    ]

    if latency_logs.empty:
        st.info("No model latency data in the current selection.")
        return

    latency_frame = latency_logs.to_frame(name="latency_ms")
    mean_latency = float(latency_logs.mean())

    figure = px.histogram(
        latency_frame,
        x="latency_ms",
        nbins=20,
        color_discrete_sequence=["#0f766e"],
    )
    figure.add_vline(
        x=mean_latency,
        line_dash="dash",
        line_color="#334155",
        annotation_text=f"Mean {mean_latency:,.1f} ms",
        annotation_position="top right",
    )

    st.plotly_chart(
        style_figure(
            figure,
            title="Model latency distribution",
            x_title="Latency (ms)",
            y_title="Requests",
        ),
        width="stretch",
    )

    st.caption(
        "Latency from mock providers is simulated and does not represent "
        "real provider performance."
    )


def render_charts(logs: pd.DataFrame) -> None:
    st.subheader("Request analytics")

    first_row = st.columns((2, 1))

    with first_row[0]:
        render_volume_chart(logs)

    with first_row[1]:
        render_status_chart(logs)

    second_row = st.columns((1, 1))

    with second_row[0]:
        render_cost_chart(logs)

    with second_row[1]:
        render_model_chart(logs)

    render_latency_chart(logs)


def render_history(logs: pd.DataFrame) -> None:
    st.subheader("Request history")

    search = st.text_input(
        "Search queries",
        placeholder="Filter by text in the query",
        width="stretch",
    )

    history = logs

    if search:
        history = history[
            history["query"].str.contains(
                search,
                case=False,
                regex=False,
                na=False,
            )
        ]

    if history.empty:
        st.info("No requests match the current search and filters.")
        return

    history = history.sort_values("created_at", ascending=False)

    display = pd.DataFrame(
        {
            "Timestamp (UTC)": history["created_at"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "Query": history["query"].map(truncate_query),
            "Status": history["status"].map(status_label),
            "Model": history["selected_model"].fillna("-"),
            "Routing reason": history["routing_reason"].fillna("-"),
            "Input tokens": history["input_tokens"].map(format_token_count),
            "Output tokens": history["output_tokens"].map(format_token_count),
            "Latency (ms)": history["latency_ms"].map(format_latency),
            "Estimated cost": history["estimated_cost"].map(format_cost),
        }
    )

    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
    )

    with st.expander("View full query text"):
        full_queries = history[["created_at", "query"]].copy()
        full_queries["created_at"] = full_queries["created_at"].dt.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        st.dataframe(
            full_queries,
            width="stretch",
            hide_index=True,
        )


def default_date_range(logs: pd.DataFrame) -> tuple[date, date]:
    if logs.empty or logs["created_at"].dropna().empty:
        today = date.today()
        return today - timedelta(days=7), today

    minimum = logs["created_at"].min().date()
    maximum = logs["created_at"].max().date()

    return minimum, maximum


def parse_date_range(
    value: date | tuple[date, ...],
) -> tuple[date, date]:
    if isinstance(value, tuple):
        if len(value) == 2:
            return value[0], value[1]

        if len(value) == 1:
            return value[0], value[0]

        today = date.today()
        return today, today

    return value, value


def render_sidebar(
    logs: pd.DataFrame,
) -> tuple[date, date, list[str], list[str]]:
    database_path = Path(settings.telemetry_database_path)
    available_statuses = set(logs["status"].dropna().unique())
    status_options = [
        status for status in STATUS_LABELS if status in available_statuses
    ]
    status_options.extend(sorted(available_statuses - set(STATUS_LABELS)))
    model_options = sorted(logs["selected_model"].dropna().unique())

    minimum_date, maximum_date = default_date_range(logs)

    with st.sidebar:
        st.header("Filters")

        if st.button("Refresh data", width="stretch"):
            st.cache_data.clear()
            st.rerun()

        st.caption(f"Telemetry database: `{database_path}`")

        selected_dates = st.date_input(
            "Date range",
            value=(minimum_date, maximum_date),
            min_value=minimum_date,
            max_value=maximum_date,
        )
        start_date, end_date = parse_date_range(selected_dates)

        selected_statuses = st.multiselect(
            "Request status",
            options=status_options,
            format_func=status_label,
        )

        selected_models = st.multiselect(
            "Model",
            options=model_options,
        )
        st.caption(
            "Cache hits have no selected model and are excluded when a "
            "model filter is active."
        )

        st.divider()
        st.caption(
            "Estimated cost is approximate. Latency from mock providers is simulated."
        )

    return start_date, end_date, selected_statuses, selected_models


def main() -> None:
    st.set_page_config(
        page_title="SmartLLM Gateway Observability",
        layout="wide",
    )

    st.title("SmartLLM Gateway Observability")
    st.caption(
        "Read-only view of request telemetry across caching, routing, "
        "mock model execution, and approximate inference cost."
    )

    database_path = Path(settings.telemetry_database_path)
    all_logs = load_all_logs(str(database_path))

    if not database_path.exists():
        st.warning(
            f"Telemetry database not found at `{database_path}`. "
            "The dashboard is showing an empty state."
        )

    start_date, end_date, selected_statuses, selected_models = render_sidebar(all_logs)

    logs = load_filtered_logs(
        str(database_path),
        start_date,
        end_date,
        tuple(selected_statuses),
        tuple(selected_models),
    )

    render_kpis(calculate_metrics(logs))

    if logs.empty:
        st.info("No requests match the current filters.")
        return

    render_charts(logs)
    render_history(logs)


if __name__ == "__main__":
    main()
