# main.py
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import Config
from data import download_yahoo
from features import monthly_features
from model import (
    fit_hmm,
    add_forward_return,
    label_states_by_forward_returns,
    state_confidence
)
from utils import stable_regime, recent_confirm


def run_symbol(symbol: str, cfg: Config, out_dir: str) -> dict:
    df_daily = download_yahoo(symbol, start=cfg.start, interval=cfg.interval)
    close = df_daily["Close"]

    df = monthly_features(close, rule=cfg.resample_rule)

    if len(df) < cfg.min_months:
        return {"symbol": symbol, "status": "skip", "reason": f"only {len(df)} monthly rows"}

    # Core features for HMM
    feature_cols = ["mom_12_1", "mom_6_1", "mom_3_1", "vol_3m", "vol_6m", "dd_12m"]
    X = df[feature_cols].values

    # Scale features
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    hmm = fit_hmm(
        Xs,
        n_states=cfg.n_states,
        n_iter=cfg.n_iter,
        random_state=cfg.random_state,
        cov_type=cfg.cov_type,
    )

    states = hmm.predict(Xs)
    conf = state_confidence(hmm, Xs, states)

    out = df.copy()
    out["state"] = states
    out["state_conf"] = conf

    # Forward returns for labeling
    out = add_forward_return(out, ret_col="ret", horizon_months=cfg.fwd_horizon_months)

    mapping, state_fwd_means = label_states_by_forward_returns(
        out.dropna(subset=["fwd_h"]),
        state_col="state"
    )
    out["regime"] = out["state"].map(mapping)

    # Lookbacks
    lookback = cfg.stability_lookback
    last_regimes = out["regime"].dropna().iloc[-lookback:].tolist()

    # Reporting regime (majority vote)
    final_reg = stable_regime(last_regimes, votes_needed=cfg.stability_votes)

    # Recent confirmation for monthly rebalance selection
    recent_ok = recent_confirm(last_regimes, target=cfg.keep_only, n=cfg.recent_confirm_n)

    last_asof = out.index[-1].date().isoformat()
    last_conf = float(out["state_conf"].iloc[-1])

    # Trade eligibility (selection)
    is_keep = (recent_ok and (last_conf >= cfg.conf_floor))
    if cfg.require_majority_for_keep:
        is_keep = is_keep and (last_regimes.count(cfg.keep_only) >= cfg.stability_votes)

    # Save per-symbol file
    out_path = os.path.join(out_dir, f"{symbol}_regimes.csv")
    out.reset_index().rename(columns={"index": "date"}).to_csv(out_path, index=False)

    # Diagnostics
    diag = (
        out.dropna(subset=["fwd_h"])
           .groupby("regime")
           .agg(
                count=("regime", "size"),
                mean_fwd=("fwd_h", "mean"),
                hit_rate=("fwd_h", lambda x: float((x > 0).mean())),
                mean_ac1=("ac1", "mean"),
                mean_er=("er_6m", "mean"),
                mean_vr=("vr_3", "mean"),
           )
           .reset_index()
    )

    return {
        "symbol": symbol,
        "status": "ok",
        "last_asof": last_asof,
        "final_regime": final_reg,
        "last_state_conf": last_conf,
        "last_regimes": last_regimes,
        "recent_regimes": last_regimes[-cfg.recent_confirm_n:] if len(last_regimes) >= cfg.recent_confirm_n else last_regimes,
        "recent_ok": recent_ok,
        "is_keep": is_keep,
        "state_fwd_means": state_fwd_means.to_dict(),
        "out_path": out_path,
        "diag": diag,
    }


def main():
    cfg = Config()
    out_dir = "outputs"
    os.makedirs(out_dir, exist_ok=True)

    symbols = [
        "AAPL", "MSFT", "NVDA", "META", "AMZN",
        "GOOGL", "TSLA", "AVGO", "JPM", "LLY",
    ]

    rows = []
    kept = []

    for sym in symbols:
        print(f"\n=== {sym} ===")
        try:
            res = run_symbol(sym, cfg, out_dir)
        except Exception as e:
            print("ERROR:", e)
            rows.append({"symbol": sym, "status": "error", "reason": str(e)})
            continue

        if res["status"] != "ok":
            print("SKIP:", res.get("reason"))
            rows.append({"symbol": sym, "status": res["status"], "reason": res.get("reason", "")})
            continue

        print("Last regimes:", res["last_regimes"])
        print("Recent regimes:", res["recent_regimes"], "| recent_ok:", res["recent_ok"])
        print("Final regime:", res["final_regime"], "| conf(last):", round(res["last_state_conf"], 4))
        print("Keep:", res["is_keep"])
        print("Saved:", res["out_path"])

        rows.append({
            "symbol": sym,
            "last_asof": res["last_asof"],
            "regime": res["final_regime"],          # reporting
            "confidence": res["last_state_conf"],   # state posterior
            "recent_ok": res["recent_ok"],
            "keep": res["is_keep"],
        })

        if res["is_keep"]:
            kept.append(sym)

        diag_path = os.path.join(out_dir, f"{sym}_diag.csv")
        res["diag"].to_csv(diag_path, index=False)

    summary = pd.DataFrame(rows)
    summary_path = os.path.join(out_dir, "regime_summary.csv")
    summary.to_csv(summary_path, index=False)
    print("\nSaved:", summary_path)

    kept_path = os.path.join(out_dir, "kept_symbols.txt")
    with open(kept_path, "w") as f:
        for s in kept:
            f.write(s + "\n")
    print("Saved:", kept_path)
    print("\nKept symbols:", kept)


if __name__ == "__main__":
    main()

