"""Original FinSight research implementations.

Requires notebook-specific dependencies.
Not an independently executable public API.
"""


# Original notebook cell 3
# Dependencies: np, pd, vix_q25, vix_q75
def classify_vix(vix):

    if pd.isna(vix):

        return np.nan

    if vix <= vix_q25:

        return "Low Vol"

    elif vix <= vix_q75:

        return "Normal Vol"

    else:

        return "High Vol"


# Original notebook cell 3
# Dependencies: np, pd, vix_q75
def classify_market_regime(row):

    if (
        pd.isna(row["SPY_MA_200"])
        or
        pd.isna(row["VIX"])
    ):

        return np.nan


    bull = (
        row["SPY_Price"]
        >
        row["SPY_MA_200"]
    )


    high_vol = (
        row["VIX"]
        >
        vix_q75
    )


    if bull and not high_vol:

        return "Bull / Low Vol"

    elif bull and high_vol:

        return "Bull / High Vol"

    elif not bull and not high_vol:

        return "Bear / Low Vol"

    else:

        return "Bear / High Vol"


# Original notebook cell 353
# Dependencies: vix_high_threshold, vix_low_threshold
def classify_vix_regime(vix):

    if vix <= vix_low_threshold:

        return "Low VIX"

    elif vix <= vix_high_threshold:

        return "Medium VIX"

    else:

        return "High VIX"
