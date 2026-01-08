# config.py
from dataclasses import dataclass

@dataclass
class Config:
    # Data
    start: str = "2005-01-01"
    interval: str = "1d"

    # HMM
    n_states: int = 3
    random_state: int = 42
    n_iter: int = 500
    cov_type: str = "diag"

    # Monthly logic
    resample_rule: str = "ME"   # Month End
    min_months: int = 120       # require enough monthly points

    # Forward-return labeling
    fwd_horizon_months: int = 1 # label regimes by next 3-month forward return

    # Stability (reporting)
    stability_lookback: int = 5 # look at last 5 labeled months
    stability_votes: int = 2    # 3-of-5 vote needed to call stable

    # Selection rule (trading)
    keep_only: str = "momentum"
    recent_confirm_n: int = 1   # require last 2 months to be keep_only
    conf_floor: float = 0.80    # minimum state posterior for last month
    require_majority_for_keep: bool = True  # also require lookback vote majority
