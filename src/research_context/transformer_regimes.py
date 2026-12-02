"""Original FinSight research implementations.

Requires notebook-specific dependencies.
Not an independently executable public API.
"""


# Original notebook cell 573
# Dependencies: vix_high_threshold, vix_low_threshold
def classify_vix_regime(vix):

    if vix <= vix_low_threshold:

        return "Low VIX"

    elif vix >= vix_high_threshold:

        return "High VIX"

    else:

        return "Medium VIX"
