# NFLX Next-Day Prediction from News Sentiment

Tests whether daily news sentiment (scored with VADER) helps predict Netflix (NFLX) stock moves the next trading day.

## What changed in this version

The original notebook regressed the raw closing price on sentiment and got R² = -15.8. That result came from several problems, all fixed here:

| Problem in original | Fix |
|---|---|
| Predicted the price level, which is non-stationary (about $0.38 in 2007 to $100+ later), so the test years were far outside the training range | Predict the **next-day return** (regression) and **next-day direction** (classification) |
| VADER run on a whole day of concatenated text, so compound scores saturate near ±1 | Score **each headline separately**, then average per day, with extra features (positive/negative share, spread) |
| Inner join on dates dropped all weekend and holiday news | News is mapped to the **next trading day** and averaged |
| Same-day sentiment matched to same-day close (possible leakage) | Features at day *t* predict the return on day *t+1* |
| "Directional accuracy" compared changes in the predictions, with no baseline | Real up/down classifier, compared with an **always-majority baseline** and **TimeSeriesSplit** cross-validation |
| No check on whether sentiment adds value | **Ablation** against price-only features, plus correlation of sentiment with next-day return |
| yfinance MultiIndex columns and `auto_adjust` default change | Handled explicitly |

## Pipeline

1. Load daily news text from `Twitter_Dataset_converted.pkl` (column `articles`, date index).
2. Split each day's text into headlines and score each with VADER. Aggregate to daily mean compound, std, mean neg/neu/pos, and the share of positive and negative headlines.
3. Download NFLX daily closes with `yfinance`.
4. Align news to trading days and forward-fill gaps.
5. Build features: daily sentiment, 3-day averages, a 1-day lag, the previous return and 5-day volatility.
6. Chronological 80/20 train/test split (no shuffling). Scalers are fit on training data only.
7. Models: Ridge regression for next-day return, logistic regression for next-day direction.
8. Evaluate against baselines and plot the predicted next-day price against the actual one.

## Setup

```bash
pip install vaderSentiment yfinance scikit-learn pandas numpy matplotlib
```

Place `Twitter_Dataset_converted.pkl` in the same folder as the notebook. The file isn't in the GitHub repo, so add it yourself or upload it to Colab. Then open `Sentiment_Analysis_fixed.ipynb` and run all cells.

The pickle should be a pandas DataFrame with a date index and an `articles` column of text. If the headlines inside each row use a particular delimiter, adjust the regex in `split_items`.

## Outputs

- `nflx_sentiment_price_merged.csv`: the aligned feature table
- `nflx_prediction_plot.png`: predicted vs actual next-day close, with daily sentiment underneath

## Reading the results

| Metric | Meaning |
|---|---|
| Return R² | 0 means no better than predicting the average return. Near zero is expected for daily returns. |
| Directional accuracy vs baseline | Only meaningful if it clearly beats the majority-class baseline. |
| TimeSeriesSplit CV accuracy | A more honest estimate than a single split. |
| Price-only accuracy | If it matches the full model, sentiment adds little. |

Daily stock direction is very hard to predict. Accuracy of roughly 50-55% is a realistic outcome, and a result near the baseline is a valid finding.

## Limitations and next steps

- VADER is a general-purpose lexicon, not trained on financial text. Try **FinBERT** or the Loughran-McDonald lexicon.
- The news is not specific to Netflix. Filtering for NFLX-relevant headlines should give a cleaner signal.
- Only a single stock and one 80/20 split are used. Walk-forward validation and several tickers would make the conclusions stronger.
- No transaction costs or trading simulation are included. This is not investment advice.
