
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "Data"

def load_raw_data():
    prices = pd.read_csv(DATA_DIR /"prices_daily.csv", parse_dates=["date"])
    earnings = pd.read_csv(DATA_DIR /"earnings_events.csv", parse_dates=["earnings_date"])
    financials = pd.read_csv(DATA_DIR /"quarterly_financials_long.csv", parse_dates=["quarter_end"])

    return prices, earnings, financials


def calc_earnings_features(earnings, prices):
    earnings.loc[:,'adjusted_earnings_date'] = earnings['earnings_date'].apply(lambda date: date - pd.to_timedelta(1, 'd') if date.hour <16 else date)
    earnings_sorted = earnings.sort_values("adjusted_earnings_date")
    prices_sorted = prices.sort_values("date").reset_index(drop=True).reset_index()
    # Rename price columns to avoid clashes
    aligned = pd.merge_asof(
        earnings_sorted,
        prices_sorted,
        by="ticker",
        left_on="adjusted_earnings_date",
        right_on="date",
        direction="forward",
        suffixes = ('_earnings', '_OHLCV')
    )
    aligned = aligned.rename({'date': 'date_after_report', 'index' : 'orig_index'}, axis=1)

    df_joined_after = aligned.dropna(subset='eps_actual')[['earnings_date','adjusted_earnings_date', 'date_after_report', 'ticker', 'orig_index', 'Adj Close', 'eps_estimate', 'eps_actual', 'eps_surprise_pct']]
    df_joined_after.loc[:, 'earnings-trading timedelta'] = (df_joined_after['date_after_report'] - df_joined_after['earnings_date']).dt.total_seconds() / 3600
    hour_passed_thresh = 66
    df_joined_after =df_joined_after[df_joined_after['earnings-trading timedelta'] <= hour_passed_thresh]

    df_joined_after_before = pd.merge_asof(
        df_joined_after,
        prices_sorted[['date','ticker', 'Adj Close']],
        by="ticker",
        left_on='adjusted_earnings_date',
        right_on='date',
        direction="backward",

        suffixes= ('_after_report', '_before_report')
    ).rename({'date' : 'date_before_report'}, axis=1)

    df_joined_after_before.loc[:, 'Y raw'] = df_joined_after_before['Adj Close_after_report'] - df_joined_after_before['Adj Close_before_report']
    df_joined_after_before.loc[:, 'Y pct'] = (df_joined_after_before['Adj Close_after_report'] - df_joined_after_before['Adj Close_before_report']) /df_joined_after_before['Adj Close_before_report']
    return df_joined_after_before


    # Example: loop over all tickers (comment out if too many windows)
    # for t in sorted(prices["ticker"].unique()):
    #     plot_ticker_with_earnings(t, prices, earnings)
