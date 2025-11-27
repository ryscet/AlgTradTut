import matplotlib.pyplot as plt


def scatter_XY(df_joined_after_before):

    fig, axes = plt.subplots(2)

    axes[0].scatter(df_joined_after_before['eps_surprise_pct'], df_joined_after_before['Y raw'], alpha = 0.2)
    axes[1].scatter(df_joined_after_before['eps_surprise_pct'], df_joined_after_before['Y pct'],  alpha = 0.2)

    plt.show()


def calc_financials_features(financials):
    pass

# -----------------------------
# 2. PLOTTING FUNCTION
# -----------------------------
def plot_ticker_with_earnings(ticker, prices_df, earnings_df):
    """
    Plot Adjusted Close price for a single ticker with vertical dashed lines
    marking earnings report dates. Automatically restricts the x-axis to the
    available date range for the ticker's price data.
    """

    # Filter daily price data
    p = prices_df[prices_df["ticker"] == ticker].copy()
    if p.empty:
        print(f"No price data for {ticker}")
        return

    p = p.sort_values("date")

    # Restrict earnings to the ticker AND to dates within the price range
    start_date = p["date"].min()
    end_date   = p["date"].max()

    e = earnings_df[
        (earnings_df["ticker"] == ticker) &
        (earnings_df["earnings_date"] >= start_date) &
        (earnings_df["earnings_date"] <= end_date)
    ].sort_values("earnings_date")

    # --- PLOT ---
    fig, ax = plt.subplots(figsize=(12, 5))

    # Plot Adjusted Close
    ax.plot(p["date"], p["Adj Close"], label="Adj Close", linewidth=1.2)

    # Plot earnings events
    for dt in e["earnings_date"]:
        ax.axvline(dt, linestyle="--", color="gray", alpha=0.4)

    # Title & labels
    ax.set_title(f"{ticker} — Price with Earnings Events", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Adjusted Close Price")

    # Ensure the x-axis is restricted exactly to the available price dates
    ax.set_xlim(start_date, end_date)

    plt.tight_layout()
    plt.show()

