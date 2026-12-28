# Sales Forecasting

Forecasts sales for each store and item, and measures how much external data improves the forecast.

**Built with:** Python, pandas, CatBoost, Upgini, Google Colab

## Approach

1. Sampled 19,000 rows of store-item sales, starting in 2013.
2. Split by time: trained on data before 2017 and tested on 2017, so the model never sees the future.
3. Used Upgini to add external features matched by date, such as financial market indicators.
4. Compared CatBoost with and without those features.

## Results

Mean absolute percentage error (MAPE, lower is better):

| Data | Baseline | With external features | Improvement |
|---|---|---|---|
| Training (cross-validation) | 28.8% | 22.5% | 21.8% |
| **2017 test period** | 24.7% | **20.4%** | **17.3%** |

## Known issue

The last cell of the notebook reports a SMAPE of 1.3%. **That number isn't valid.** The enriched table used in that cell still contains the `target` column, so the model was given the answer. The MAPE results above come from a separate step that takes the target separately.

To fix it, drop `target` from both enriched tables before fitting and predicting.

## Run it

Open `Saleforecasting.ipynb` in Google Colab and run the cells in order. It downloads the data itself. Upgini's free trial limits how many rows can be enriched.
