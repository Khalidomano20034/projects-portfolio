# Madinah Ethical AI Competition — Crowd Forecasting (80 / 456 teams)

Our team's solution for the **Madinah Ethical AI Competition**, a Kaggle community competition. The task was to predict crowd counts around **Masjid Al-Ghamama** from real CCTV camera counts (cameras A–H). The final leaderboard qualified teams for an in-person hackathon in Madinah.

**Result:** ranked **80th of 456 teams**.

## Files
| File | Description |
|------|-------------|
| [`madinah_crowd_forecasting.ipynb`](madinah_crowd_forecasting.ipynb) | Full Kaggle notebook. It writes the modules below, trains the models, runs diagnostics and builds the final submission blends. |
| [`src/madinah_crowd_solution.py`](src/madinah_crowd_solution.py) | Base module: data loading, prayer-time warping, reference curves, forecast features, cross-camera models, gap utilities |
| [`src/gap2.py`](src/gap2.py) | `GapModel2`, a LightGBM model that fills missing camera gaps. It was trained on simulated gaps that follow the real gap-length distribution. |
| [`src/v18_master.py`](src/v18_master.py) | v18 master pipeline (forecast, hidden and hidden-future rows) |

## Approach
1. **No leakage.** Each prediction only uses data up to its own time (`raw_panel.loc[:now]`).
2. **Camera scale alignment.** The pipeline detects that camera A reads about 18% high on test days compared with cameras E and F, and corrects for it.
3. **Prayer-time alignment.** The model detects early or late prayer surges and dips (e.g. Jumu'ah) from the last 24 minutes of the main cameras, and shifts its reference curves to match.
4. **Forecast models.** LightGBM + XGBoost + level/headroom models, with camera ID as a feature.
5. **Hidden-camera models.** Partner-camera ratio models (LightGBM + XGBoost) plus a Huber regression model for inflow/outflow.
6. **Missing gaps.** A 3-seed `GapModel2` blended with cross-camera estimates.
7. **Later versions (v20 / v21).** These use an Anscombe (square-root) transform for count data and add CatBoost, followed by weighted blends of the submissions.

## Run
1. Upload the notebook to Kaggle.
2. Attach the competition dataset. The notebook finds `train.csv` automatically.
3. Run all cells.

**Libraries:** pandas, numpy, scikit-learn, LightGBM, XGBoost, CatBoost (optional).

![Leaderboard](../images/madinah-ethical-ai-leaderboard.png)
