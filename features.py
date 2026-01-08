# features.py
import numpy as np
import pandas as pd

def month_end_prices(close_daily: pd.Series, rule: str = "ME") -> pd.Series:
    return close_daily.resample(rule).last().dropna()

def compute_er(prices: pd.Series, window: int) -> pd.Series:
    """
    Efficiency Ratio (Kaufman):
    ER = |P_t - P_{t-w}| / sum_{i=1..w} |P_{t-i} - P_{t-i-1}|
    Range ~ [0,1]. Higher => straighter trend.
    """
    delta = (prices - prices.shift(window)).abs()
    noise = prices.diff().abs().rolling(window).sum()
    return (delta / noise).replace([np.inf, -np.inf], np.nan)

def variance_ratio(returns: pd.Series, q: int) -> pd.Series:
    """
    Rolling variance ratio:
    VR(q) = Var(sum_{i=1..q} r_{t-i}) / (q * Var(r_t))
    - VR > 1 suggests trending
    - VR < 1 suggests mean reversion
    """
    r = returns.dropna()
    if len(r) < q + 5:
        return pd.Series(index=returns.index, dtype=float)

    agg = returns.rolling(q).sum()
    vr = (agg.rolling(24).var()) / (q * returns.rolling(24).var())
    return vr

def monthly_features(close_daily: pd.Series, rule: str = "ME") -> pd.DataFrame:
    """
    Daily close -> month-end prices -> monthly features.
    Features are designed for monthly rebalancing.
    """
    px = month_end_prices(close_daily, rule=rule)
    ret = np.log(px).diff()

    df = pd.DataFrame({"px": px, "ret": ret})

    # Core features (recommended)
    # Classic momentum: 12-1 and 3-1 (skip most recent month)
    df["mom_12_1"] = df["px"].shift(1) / df["px"].shift(13) - 1
    df["mom_6_1"]  = df["px"].shift(1) / df["px"].shift(7)  - 1
    df["mom_3_1"]  = df["px"].shift(1) / df["px"].shift(4)  - 1

    # Volatility (monthly returns)
    df["vol_3m"] = df["ret"].rolling(3).std()
    df["vol_6m"] = df["ret"].rolling(6).std()

    # Drawdown / trend quality
    roll_max = df["px"].rolling(12).max()
    df["dd_12m"] = df["px"] / roll_max - 1

    # Optional diagnostics (NOT primary labeling)
    df["ac1"] = df["ret"].rolling(24).apply(lambda x: pd.Series(x).autocorr(lag=1), raw=False)
    df["er_6m"] = compute_er(df["px"], window=6)
    df["vr_3"] = variance_ratio(df["ret"], q=3)

    # Keep rows with core features present
    core = ["mom_12_1", "mom_6_1", "mom_3_1", "vol_3m", "vol_6m", "dd_12m", "ret"]
    df = df.dropna(subset=core).copy()
    return df

