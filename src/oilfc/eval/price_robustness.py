"""Robustness tests of the price study (protocol v3, `price_inference`), on the forecasts of
`oilfc.eval.price_study`. Nothing is refitted and nothing here carries a claim.

- log-return squared error as a second loss;
- non-overlapping origins (every h-th origin), for every possible starting offset;
- Clark-West for the linear models, which nest no_change (a zero coefficient vector gives it back);
- SPA against no_change and the model confidence set across all models.
"""

import numpy as np
import pandas as pd

from oilfc.eval.mcs import model_confidence_set
from oilfc.eval.price_study import MODELS
from oilfc.eval.spa import spa_pvalue
from oilfc.eval.stat_tests import dm_fixed_m_better_p, dm_hln

NESTED_LINEAR = ("ar_direct", "ridge")


def clark_west_p(actual, base, model, m: int) -> float:
    """One-sided p that a model nesting `base` predicts better in population (Clark and West 2007).

    The squared error of the larger model is reduced by the squared gap between the two forecasts, the
    noise it pays for estimating parameters that are zero under the null. A small p can therefore come
    with a higher raw MSE. The long-run variance is the fixed-m one of the primary test (bandwidth `m`).
    NaN if the two forecasts are identical.
    """
    actual, base, model = (np.asarray(a, dtype=float) for a in (actual, base, model))
    adjusted = (actual - model) ** 2 - (base - model) ** 2
    return dm_fixed_m_better_p((actual - base) ** 2, adjusted, m)


def non_overlapping_ratios(study: pd.DataFrame, model: str, h: int) -> np.ndarray:
    """MSE ratio to no_change on every h-th origin, one value per starting offset 0 .. h-1."""
    se_base = ((study["no_change"] - study["actual"]) ** 2).to_numpy()
    se = ((study[model] - study["actual"]) ** 2).to_numpy()
    return np.array([se[k::h].mean() / se_base[k::h].mean() for k in range(h)])


def robustness_cell(study: pd.DataFrame, h: int, m: int, models=MODELS[1:]) -> pd.DataFrame:
    """One row per model other than no_change for one asset and horizon.

    m: the fixed-smoothing bandwidth of the cell (the one of the primary table). `p_logret` is the
    one-sided fixed-m p on squared log-return errors. `p_non_overlap` is the Harvey-corrected one-sided p
    on the first offset only. `hln_undefined` is True when the rectangular variance estimate is not
    positive, which protocol v3 counts as a non-rejection.
    """
    log_actual = np.log(study["actual"] / study["price"])
    log_base = np.log(study["no_change"] / study["price"])
    se_base_log = ((log_base - log_actual) ** 2).to_numpy()
    se_base = ((study["no_change"] - study["actual"]) ** 2).to_numpy()
    rows = []
    for model in models:
        se_log = ((np.log(study[model] / study["price"]) - log_actual) ** 2).to_numpy()
        se = ((study[model] - study["actual"]) ** 2).to_numpy()
        offsets = non_overlapping_ratios(study, model, h)
        stat, p_two = dm_hln(se_base[::h], se[::h], 1)
        full_stat, _ = dm_hln(se_base, se, h)
        rows.append(
            {
                "model": model,
                "h": h,
                "n": len(study),
                "mse_logret_ratio": float(se_log.mean() / se_base_log.mean()),
                "p_logret": dm_fixed_m_better_p(se_base_log, se_log, m),
                "n_non_overlap": len(se[::h]),
                "non_overlap_ratio": float(offsets[0]),
                "non_overlap_ratio_min": float(offsets.min()),
                "non_overlap_ratio_max": float(offsets.max()),
                "p_non_overlap": p_two / 2 if stat > 0 else 1 - p_two / 2,
                "p_clark_west": clark_west_p(study["actual"], study["no_change"], study[model], m)
                if model in NESTED_LINEAR
                else float("nan"),
                "hln_undefined": not np.isfinite(full_stat),
            }
        )
    return pd.DataFrame(rows)


def across_models(
    study: pd.DataFrame, h: int, reps: int = 1000, seed: int = 0, models=MODELS[1:]
) -> pd.DataFrame:
    """SPA p against no_change and the 90 percent model confidence set on squared price errors.

    The bootstrap block length is h. `spa_p` is the same in every row of a cell: a small value means at
    least one model beats no_change.
    """
    losses = pd.DataFrame(
        {model: (study[model] - study["actual"]) ** 2 for model in ("no_change", *models)},
        index=study.index,
    )
    # A model whose weight was always 0 is no_change itself, and the bootstrap cannot compare identical
    # series: compare each distinct one and give its copies the same result.
    same = {m: next(k for k in losses if losses[k].equals(losses[m])) for m in losses}
    distinct = losses[list(dict.fromkeys(same.values()))]
    spa = spa_pvalue(
        distinct["no_change"],
        distinct.drop(columns="no_change"),
        block_size=h,
        reps=reps,
        seed=seed,
    )
    mcs = model_confidence_set(distinct, block_size=h, reps=reps, seed=seed)
    out = (
        mcs.loc[list(same.values())].set_axis(list(same), axis=0).rename_axis("model").reset_index()
    )
    out.insert(1, "h", h)
    out["spa_p"] = spa
    return out
