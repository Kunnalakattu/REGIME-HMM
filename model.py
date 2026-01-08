# model.py
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

def fit_hmm(X: np.ndarray, n_states: int, n_iter: int, random_state: int, cov_type: str = "full") -> GaussianHMM:
    hmm = GaussianHMM(
        n_components=n_states,
        covariance_type=cov_type,
        n_iter=n_iter,
        random_state=random_state,
    )
    hmm.fit(X)
    return hmm

def add_forward_return(df: pd.DataFrame, ret_col: str, horizon_months: int) -> pd.DataFrame:
    """
    Forward log-return over next 'horizon_months' months:
    fwd_h(t) = ret(t+1) + ... + ret(t+h)
    """
    out = df.copy()
    out["fwd_h"] = out[ret_col].shift(-1).rolling(horizon_months).sum()
    return out

def label_states_by_forward_returns(df_with_states: pd.DataFrame, state_col: str = "state") -> tuple[dict, pd.Series]:
    """
    Label each hidden state by its mean forward return:
    - highest mean fwd => momentum
    - lowest mean fwd  => mean_reversion
    - middle => noise
    """
    stats = df_with_states.groupby(state_col)["fwd_h"].mean().dropna()
    ordered = stats.sort_values()

    mean_rev_state = ordered.index[0]
    mom_state = ordered.index[-1]
    noise_states = [s for s in ordered.index if s not in (mean_rev_state, mom_state)]

    mapping = {mom_state: "momentum", mean_rev_state: "mean_reversion"}
    if noise_states:
        mapping[noise_states[0]] = "noise"

    return mapping, stats

def state_confidence(hmm: GaussianHMM, X: np.ndarray, states: np.ndarray) -> np.ndarray:
    """
    Confidence for each time t = P(state_t | x_t) for the chosen state.
    hmm.predict_proba returns gamma_tk.
    """
    gamma = hmm.predict_proba(X)
    conf = gamma[np.arange(len(states)), states]
    return conf
