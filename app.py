"""Streamlit interface for package forecasts and historical backtesting."""
import altair as alt
import pandas as pd
import streamlit as st

from data_pipeline import ACCESS, SECTORS, TRADES, load_history, split_history
from forecasting import MODELS, TARGETS, fit_and_evaluate, predict

st.set_page_config(page_title="Construction Estimator", layout="wide")


@st.cache_resource(show_spinner="Training models on demo history…")
def prepare():
    projects, packages, history = load_history()
    train, calibration, test = split_history(history)
    fitted, scores, predictions = fit_and_evaluate(train, calibration, test)
    return projects, packages, (train, calibration, test), fitted, scores, predictions


projects, packages, splits, fitted, scores, predictions = prepare()

st.title("Construction Estimator")
st.caption("Specialist contracting · Synthetic historical data")
estimate_tab, evaluation_tab, data_tab = st.tabs(["Estimate", "Model evaluation", "Project data"])

with estimate_tab:
    inputs, results = st.columns([1, 1.55], gap="large")
    with inputs:
        st.subheader("Work package")
        trade = st.selectbox("Trade", tuple(TRADES))
        material, unit, _, _ = TRADES[trade]
        scope_unit = "linear m of joints" if trade == "Firestopping" else "m² of installation"
        scope = st.number_input(f"Planned scope ({scope_unit})", 40, 850, 300)
        sector = st.selectbox("Project sector", SECTORS)
        access = st.selectbox("Site access", ACCESS)
        complexity = st.slider("Complexity", 1, 5, 3, help="1 is routine and 5 is highly complex.")
        repetition = st.slider("Similar installation zones", 1, 12, 4)
        model = st.selectbox("Forecast model", MODELS, index=2)
    with results:
        st.subheader("Package forecast")
        frame = pd.DataFrame([dict(
            scope=scope, sector=sector, access=access, complexity=complexity, repetition=repetition,
        )])
        labour_card, material_card = st.columns(2)
        for target, label, units, card in [
            ("labour_hours", "Labour", "h", labour_card),
            ("material_qty", material, unit, material_card),
        ]:
            estimate, low, high = predict(*fitted[trade, target, model], frame)
            baseline, _, _ = predict(*fitted[trade, target, MODELS[0]], frame)
            card.metric(label, f"{estimate[0]:,.1f} {units}", border=True)
            card.write(f"Planning range · **{low[0]:,.1f}–{high[0]:,.1f} {units}**")
            card.caption(f"Historical rate estimate · {baseline[0]:,.1f} {units}")
        st.caption("Ranges target 80% coverage using errors from earlier completed projects. Check observed coverage in Model evaluation.")
        st.info("Demo assumptions cover three trades. Validate quantities against takeoffs and calibrate with your own job history before using estimates for bids or procurement.")

with evaluation_tab:
    st.subheader("Forecast accuracy on later projects")
    filters = st.columns(3)
    eval_trade = filters[0].selectbox("Trade", tuple(TRADES), key="evaluation_trade")
    target = filters[1].selectbox("Forecast target", tuple(TARGETS), format_func=TARGETS.get)
    chart_model = filters[2].selectbox("Chart model", MODELS, index=2)
    eval_unit = "h" if target == "labour_hours" else TRADES[eval_trade][1]
    comparison = scores.loc[(scores["trade"] == eval_trade) & (scores["target"] == target),
                            ["Model", "MAE", "WAPE", "Range coverage"]].copy()
    comparison["MAE"] = comparison["MAE"].map(lambda value: f"{value:,.2f} {eval_unit}")
    for column in ["WAPE", "Range coverage"]:
        comparison[column] = comparison[column].map(lambda value: f"{value:.1%}")
    st.dataframe(comparison, hide_index=True)
    st.caption("MAE is the average absolute error. WAPE divides total absolute error by total actual usage. Range coverage is the share of actuals inside the reported range.")
    plotted = predictions.loc[
        (predictions["trade"] == eval_trade) & (predictions["target"] == target)
        & (predictions["Model"] == chart_model)
    ]
    maximum = float(plotted[["Actual", "Predicted"]].max().max()) * 1.04
    scale = alt.Scale(domain=[0, maximum])
    x = alt.X("Actual:Q", title=f"Actual ({eval_unit})", scale=scale)
    y = alt.Y("Predicted:Q", title=f"Predicted ({eval_unit})", scale=scale)
    reference = pd.DataFrame({"Actual": [0, maximum], "Predicted": [0, maximum]})
    diagonal = alt.Chart(reference).mark_line(color="#73776D", strokeDash=[5, 5]).encode(x=x, y=y)
    dots = alt.Chart(plotted).mark_circle(color="#326553", size=65, opacity=0.72).encode(
        x=x, y=y, tooltip=["Work package", "Actual", "Predicted", "Low", "High"],
    )
    st.altair_chart((diagonal + dots).properties(
        title="Actual vs. predicted", height=340, description="Scatterplot with an equality reference line.",
    ))
    st.download_button("Download held-out predictions", plotted.to_csv(index=False), "held_out_predictions.csv", "text/csv")

with data_tab:
    st.subheader("Historical records")
    st.write(f"{len(projects):,} projects · {len(packages):,} work packages")
    st.dataframe(pd.DataFrame([
        {
            "Period": label, "First completion": split["completed_on"].min().date(),
            "Last completion": split["completed_on"].max().date(),
            "Projects": split["project_id"].nunique(), "Packages": len(split),
        }
        for label, split in zip(("Training", "Range calibration", "Final evaluation"), splits)
    ]), hide_index=True)
    table = st.radio("Table", ["Work packages", "Projects"], horizontal=True)
    displayed = packages if table == "Work packages" else projects
    st.dataframe(displayed, hide_index=True)
    st.download_button("Download table", displayed.to_csv(index=False), f"{table.lower().replace(' ', '_')}.csv", "text/csv")
