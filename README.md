# AI-Driven Construction Labour and Material Estimating

A Streamlit prototype for estimating installation labour and primary material quantities for drywall, floor tiling and firestopping packages.

## Demo

[Watch or download the MP4 walkthrough](docs/media/walkthrough.mp4?raw=true). The captioned walkthrough uses captures of the running app to show a trade change, a scope update, and the evaluation and historical data tabs.

### Package estimate

![Package inputs, predicted labour hours and material quantity, and planning ranges](docs/media/estimate.jpg)

### Model evaluation

![Held-out MAE, WAPE, and an actual-versus-predicted chart](docs/media/model-evaluation.jpg)

### Project data

![Training, calibration, and evaluation periods and the historical work-packages table](docs/media/project-data.jpg)

## Run locally

Use Python 3.11 or 3.12. Run these commands from this folder.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The demo CSVs are included. Run `python data_pipeline.py` to regenerate both tables with seed 42.

## What the app does

- **Estimate** uses scope, trade, sector, access, complexity and repetition to forecast labour hours and material quantities. It shows a historical-rate comparison and a planning range.
- **Model evaluation** shows MAE, WAPE and observed range coverage for all three models, plus a model-specific actual-versus-predicted chart and downloadable holdout predictions.
- **Project data** shows the date splits and the two source tables with CSV downloads.

## Data and evaluation

`data/projects.csv` has one row per project with a unique project ID, completion date and sector. `data/work_packages.csv` has one row per package with its project ID, trade, planned inputs and actual quantities. Planned scope is installed area in square metres for drywall and tiling, and joint length in linear metres for firestopping. Material outputs are board and tile area in square metres and sealant volume in litres.

Projects are split chronologically by completion date. The earliest 108 projects train the models, the next 36 calibrate planning ranges, and the newest 36 evaluate performance. Every work package from a project shares its split. The historical baseline divides total actual usage by total planned scope in training, per trade and target. Random Forest and Gradient Boosting independently learn usage per unit of planned scope. Multiplying each predicted rate by planned scope gives labour hours or material quantity.

MAE is mean absolute error in the target unit. WAPE is total absolute error divided by total absolute actual usage. Scores are calculated per trade and target. The planning range uses the 80% order statistic of absolute calibration errors per unit of scope, scaled to the new package. The lower bound is clipped at zero. Observed coverage on the final holdout is displayed separately. Coverage can vary with project mix and time, and packages from the same project can share errors.

## Limitations

The included history is synthetic. Relationships and noise come from the data generator, so the demo scores describe a simulated backtest only. A real rollout needs clean package-level actuals, as-of records of the inputs available when the estimate was made, and a backtest on later projects for the same trades and units. The prototype forecasts quantities and work hours. Prices, labour rates, finish schedules, waste policy changes and purchase pack sizes need separate inputs for job costing or procurement.
