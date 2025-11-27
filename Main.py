from LoadData import load_raw_data, calc_earnings_features
from ExploreData import plot_ticker_with_earnings, scatter_XY

if __name__ == "__main__":
    prices, earnings, financials = load_raw_data()

    df_joined_after_before = calc_earnings_features(earnings, prices)
    scatter_XY(df_joined_after_before)
