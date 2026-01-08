# data.py
import pandas as pd
import yfinance as yf

def download_yahoo(symbol: str, start: str, interval: str = "1d") -> pd.DataFrame:
    """
    Returns a DataFrame with at least a 'Close' column.
    Works for equities (AAPL) and FX (EURUSD=X).
    """
    df = yf.download(
        symbol,
        start=start,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    if df is None or df.empty:
        raise ValueError(f"No data returned for symbol={symbol}")

    # yfinance sometimes returns multi-index columns; normalize
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    if "Close" not in df.columns:
        raise ValueError(f"'Close' not found for symbol={symbol}. Columns={df.columns.tolist()}")

    df = df.dropna(subset=["Close"]).copy()
    return df
