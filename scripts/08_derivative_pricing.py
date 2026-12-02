"""FinSight experiment: 08_derivative_pricing.
Exported from the executed research notebook.
Requires the original sequential experiment context.
"""


# Notebook cell 627
# =============================================================================
# 08.1 -- BLACK-SCHOLES: INPUT SETUP AND BASELINE PRICING
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

print("=" * 80)
print("08.1 -- BLACK-SCHOLES INPUT SETUP AND BASELINE PRICING")
print("=" * 80)


# =============================================================================
# 1. IDENTIFY SPY PRICE DATA FROM EXISTING NOTEBOOK STATE
# =============================================================================

# We reuse the existing master dataset.
# No new data source is introduced.

if "master_df" in globals():

    option_df = master_df.copy()

elif "df" in globals() and isinstance(df, pd.DataFrame):

    option_df = df.copy()

else:

    raise NameError(
        "Existing master dataset was not found. "
        "Expected 'master_df' or 'df'."
    )


print("\nAvailable columns:")
print(option_df.columns.tolist())


# =============================================================================
# 2. IDENTIFY SPY CLOSE PRICE
# =============================================================================

possible_price_columns = [
    "SPY_Close",
    "SPY close",
    "SPY_Close_Price",
    "Close_SPY",
    "SPY"
]

spy_col = None

for col in possible_price_columns:

    if col in option_df.columns:

        spy_col = col
        break


if spy_col is None:

    # Search more flexibly
    spy_candidates = [
        col for col in option_df.columns
        if "SPY" in str(col).upper()
        and "CLOSE" in str(col).upper()
    ]

    if len(spy_candidates) > 0:

        spy_col = spy_candidates[0]


if spy_col is None:

    raise ValueError(
        "Could not identify the SPY closing-price column."
    )


print(
    f"\nUsing SPY price column: {spy_col}"
)


# =============================================================================
# 3. IDENTIFY RISK-FREE RATE
# =============================================================================

possible_rf_columns = [
    "RF",
    "Risk_Free_Rate",
    "RiskFreeRate",
    "3M_TBill",
    "DGS3MO",
    "Treasury_3M",
    "US_3M",
    "Tbill_3M"
]

rf_col = None

for col in possible_rf_columns:

    if col in option_df.columns:

        rf_col = col
        break


if rf_col is not None:

    print(
        f"Using risk-free rate column: {rf_col}"
    )

else:

    print(
        "\nNo explicit risk-free-rate column detected."
    )

    print(
        "A configurable annual risk-free rate will be used."
    )


# =============================================================================
# 4. SPOT PRICE
# =============================================================================

spot_series = (
    pd.to_numeric(
        option_df[spy_col],
        errors="coerce"
    )
    .dropna()
)


if len(spot_series) == 0:

    raise ValueError(
        "SPY price series contains no valid observations."
    )


S0 = float(
    spot_series.iloc[-1]
)


print("\n" + "=" * 80)
print("SPOT PRICE")
print("=" * 80)

print(
    f"Latest available SPY price: ${S0:.4f}"
)


# =============================================================================
# 5. OPTION PARAMETERS
# =============================================================================

# Baseline ATM European option
K = S0

# One year to maturity
T = 1.0

# Annual risk-free rate
# If your dataset contains a 3-month Treasury series, use its latest value.
if rf_col is not None:

    rf_series = (
        pd.to_numeric(
            option_df[rf_col],
            errors="coerce"
        )
        .dropna()
    )

    if len(rf_series) > 0:

        r_raw = float(
            rf_series.iloc[-1]
        )

        # Automatically convert percentage values such as 5.25
        # to decimal form 0.0525.
        if abs(r_raw) > 1:

            r = r_raw / 100.0

        else:

            r = r_raw

    else:

        r = 0.05

else:

    r = 0.05


print("\n" + "=" * 80)
print("OPTION PARAMETERS")
print("=" * 80)

print(
    f"Spot price (S0):       ${S0:.4f}"
)

print(
    f"Strike price (K):      ${K:.4f}"
)

print(
    f"Time to maturity (T):  {T:.2f} years"
)

print(
    f"Risk-free rate (r):    {r:.4%}"
)


# =============================================================================
# 6. HISTORICAL VOLATILITY
# =============================================================================

# Use SPY daily log returns.
spy_returns = np.log(
    spot_series / spot_series.shift(1)
).dropna()


historical_volatility = (
    spy_returns.std(ddof=1)
    *
    np.sqrt(252)
)


sigma = float(
    historical_volatility
)


print("\n" + "=" * 80)
print("VOLATILITY INPUT")
print("=" * 80)

print(
    f"Annualized historical volatility: "
    f"{sigma:.4%}"
)


# =============================================================================
# 7. BLACK-SCHOLES FUNCTION
# =============================================================================

def black_scholes_price(
    S,
    K,
    T,
    r,
    sigma
):

    if T <= 0:

        call = max(
            S - K,
            0
        )

        put = max(
            K - S,
            0
        )

        return call, put


    if sigma <= 0:

        discounted_strike = (
            K * np.exp(-r * T)
        )

        call = max(
            S - discounted_strike,
            0
        )

        put = max(
            discounted_strike - S,
            0
        )

        return call, put


    d1 = (
        np.log(S / K)
        +
        (
            r
            +
            0.5 * sigma**2
        ) * T
    ) / (
        sigma * np.sqrt(T)
    )


    d2 = (
        d1
        -
        sigma * np.sqrt(T)
    )


    call = (
        S * norm.cdf(d1)
        -
        K
        * np.exp(-r * T)
        * norm.cdf(d2)
    )


    put = (
        K
        * np.exp(-r * T)
        * norm.cdf(-d2)
        -
        S
        * norm.cdf(-d1)
    )


    return call, put


# =============================================================================
# 8. BASELINE BLACK-SCHOLES PRICE
# =============================================================================

call_price, put_price = black_scholes_price(
    S=S0,
    K=K,
    T=T,
    r=r,
    sigma=sigma
)


print("\n" + "=" * 80)
print("BASELINE BLACK-SCHOLES PRICES")
print("=" * 80)

print(
    f"European Call Price: ${call_price:.6f}"
)

print(
    f"European Put Price:  ${put_price:.6f}"
)


# =============================================================================
# 9. PUT-CALL PARITY CHECK
# =============================================================================

put_call_left = (
    call_price
    - put_price
)

put_call_right = (
    S0
    -
    K * np.exp(-r * T)
)


parity_error = (
    put_call_left
    -
    put_call_right
)


print("\n" + "=" * 80)
print("PUT-CALL PARITY CHECK")
print("=" * 80)

print(
    f"C - P:                  "
    f"{put_call_left:.8f}"
)

print(
    f"S - K exp(-rT):         "
    f"{put_call_right:.8f}"
)

print(
    f"Parity error:           "
    f"{parity_error:.10f}"
)


# =============================================================================
# 10. SAVE BASELINE RESULTS
# =============================================================================

black_scholes_baseline = pd.DataFrame({

    "Underlying": ["SPY"],

    "Spot_Price": [S0],

    "Strike": [K],

    "Time_to_Maturity": [T],

    "Risk_Free_Rate": [r],

    "Historical_Volatility": [sigma],

    "Call_Price": [call_price],

    "Put_Price": [put_price],

    "Put_Call_Parity_Error": [parity_error]
})


black_scholes_baseline.to_csv(
    "08_1_black_scholes_baseline.csv",
    index=False
)


print("\nSaved:")
print(
    "08_1_black_scholes_baseline.csv"
)


# =============================================================================
# 11. FINAL STATUS
# =============================================================================

print("\n" + "=" * 80)
print("08.1 COMPLETE")
print("=" * 80)

print(
    """
Black-Scholes baseline setup is complete.

Inputs:
    • SPY spot price
    • ATM strike
    • 1-year maturity
    • risk-free rate
    • annualized historical volatility

Outputs:
    • European call price
    • European put price
    • put-call parity verification

Next section:
    08.2 -- Black-Scholes Greeks and sensitivity analysis
"""
)


# Notebook cell 628
# =============================================================================
# 08.2 -- BLACK-SCHOLES GREEKS AND SENSITIVITY ANALYSIS
# =============================================================================

print("=" * 80)
print("08.2 -- BLACK-SCHOLES GREEKS AND SENSITIVITY ANALYSIS")
print("=" * 80)

# =============================================================================
# 1. BLACK-SCHOLES GREEKS
# =============================================================================

def black_scholes_greeks(
    S,
    K,
    T,
    r,
    sigma
):

    d1 = (
        np.log(S / K)
        +
        (r + 0.5 * sigma**2) * T
    ) / (
        sigma * np.sqrt(T)
    )

    d2 = (
        d1
        -
        sigma * np.sqrt(T)
    )

    pdf_d1 = norm.pdf(d1)

    # -----------------------------
    # Call Greeks
    # -----------------------------

    call_delta = norm.cdf(d1)

    call_gamma = (
        pdf_d1
        /
        (S * sigma * np.sqrt(T))
    )

    call_vega = (
        S
        * pdf_d1
        * np.sqrt(T)
    )

    call_theta = (
        -(
            S
            * pdf_d1
            * sigma
            /
            (2 * np.sqrt(T))
        )
        -
        r
        * K
        * np.exp(-r * T)
        * norm.cdf(d2)
    )

    call_rho = (
        K
        * T
        * np.exp(-r * T)
        * norm.cdf(d2)
    )

    # -----------------------------
    # Put Greeks
    # -----------------------------

    put_delta = (
        norm.cdf(d1) - 1
    )

    put_gamma = call_gamma

    put_vega = call_vega

    put_theta = (
        -(
            S
            * pdf_d1
            * sigma
            /
            (2 * np.sqrt(T))
        )
        +
        r
        * K
        * np.exp(-r * T)
        * norm.cdf(-d2)
    )

    put_rho = (
        -K
        * T
        * np.exp(-r * T)
        * norm.cdf(-d2)
    )

    return {
        "Call_Delta": call_delta,
        "Call_Gamma": call_gamma,
        "Call_Vega": call_vega,
        "Call_Theta": call_theta,
        "Call_Rho": call_rho,

        "Put_Delta": put_delta,
        "Put_Gamma": put_gamma,
        "Put_Vega": put_vega,
        "Put_Theta": put_theta,
        "Put_Rho": put_rho
    }


greeks = black_scholes_greeks(
    S=S0,
    K=K,
    T=T,
    r=r,
    sigma=sigma
)


# =============================================================================
# 2. DISPLAY GREEKS
# =============================================================================

print("\n" + "=" * 80)
print("BASELINE BLACK-SCHOLES GREEKS")
print("=" * 80)

for name, value in greeks.items():

    print(
        f"{name:<20}: {value:.8f}"
    )


# =============================================================================
# 3. SAVE GREEKS
# =============================================================================

greeks_df = pd.DataFrame({

    "Underlying": ["SPY"],

    "Spot_Price": [S0],

    "Strike": [K],

    "Maturity": [T],

    "Risk_Free_Rate": [r],

    "Volatility": [sigma],

    **{
        key: [value]
        for key, value in greeks.items()
    }
})


greeks_df.to_csv(
    "08_2_black_scholes_greeks.csv",
    index=False
)


print(
    "\nSaved: 08_2_black_scholes_greeks.csv"
)


# =============================================================================
# 4. VOLATILITY SENSITIVITY
# =============================================================================

volatility_grid = np.linspace(
    max(0.05, sigma * 0.5),
    sigma * 1.8,
    30
)

volatility_results = []

for vol in volatility_grid:

    call, put = black_scholes_price(
        S=S0,
        K=K,
        T=T,
        r=r,
        sigma=vol
    )

    volatility_results.append({

        "Volatility": vol,

        "Call_Price": call,

        "Put_Price": put
    })


volatility_df = pd.DataFrame(
    volatility_results
)


# =============================================================================
# 5. STRIKE SENSITIVITY
# =============================================================================

strike_grid = np.linspace(
    S0 * 0.80,
    S0 * 1.20,
    41
)

strike_results = []

for strike in strike_grid:

    call, put = black_scholes_price(
        S=S0,
        K=strike,
        T=T,
        r=r,
        sigma=sigma
    )

    strike_results.append({

        "Strike": strike,

        "Call_Price": call,

        "Put_Price": put
    })


strike_df = pd.DataFrame(
    strike_results
)


# =============================================================================
# 6. MATURITY SENSITIVITY
# =============================================================================

maturity_grid = np.linspace(
    0.05,
    2.0,
    40
)

maturity_results = []

for maturity in maturity_grid:

    call, put = black_scholes_price(
        S=S0,
        K=K,
        T=maturity,
        r=r,
        sigma=sigma
    )

    maturity_results.append({

        "Maturity": maturity,

        "Call_Price": call,

        "Put_Price": put
    })


maturity_df = pd.DataFrame(
    maturity_results
)


# =============================================================================
# 7. UNDERLYING PRICE SENSITIVITY
# =============================================================================

spot_grid = np.linspace(
    S0 * 0.80,
    S0 * 1.20,
    41
)

spot_results = []

for spot in spot_grid:

    call, put = black_scholes_price(
        S=spot,
        K=K,
        T=T,
        r=r,
        sigma=sigma
    )

    spot_results.append({

        "Spot_Price": spot,

        "Call_Price": call,

        "Put_Price": put
    })


spot_df = pd.DataFrame(
    spot_results
)


# =============================================================================
# 8. SAVE SENSITIVITY TABLES
# =============================================================================

volatility_df.to_csv(
    "08_2_volatility_sensitivity.csv",
    index=False
)

strike_df.to_csv(
    "08_2_strike_sensitivity.csv",
    index=False
)

maturity_df.to_csv(
    "08_2_maturity_sensitivity.csv",
    index=False
)

spot_df.to_csv(
    "08_2_spot_sensitivity.csv",
    index=False
)


print("\nSaved sensitivity files:")
print("08_2_volatility_sensitivity.csv")
print("08_2_strike_sensitivity.csv")
print("08_2_maturity_sensitivity.csv")
print("08_2_spot_sensitivity.csv")


# =============================================================================
# 9. VOLATILITY SENSITIVITY PLOT
# =============================================================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    volatility_df["Volatility"],
    volatility_df["Call_Price"],
    label="Call"
)

plt.plot(
    volatility_df["Volatility"],
    volatility_df["Put_Price"],
    label="Put"
)

plt.xlabel(
    "Annualized Volatility"
)

plt.ylabel(
    "Option Price"
)

plt.title(
    "Black-Scholes Price Sensitivity to Volatility"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "08_2_volatility_sensitivity.png",
    dpi=300
)

plt.show()


# =============================================================================
# 10. STRIKE SENSITIVITY PLOT
# =============================================================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    strike_df["Strike"],
    strike_df["Call_Price"],
    label="Call"
)

plt.plot(
    strike_df["Strike"],
    strike_df["Put_Price"],
    label="Put"
)

plt.axvline(
    K,
    linestyle="--",
    label="ATM Strike"
)

plt.xlabel(
    "Strike Price"
)

plt.ylabel(
    "Option Price"
)

plt.title(
    "Black-Scholes Price Sensitivity to Strike"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "08_2_strike_sensitivity.png",
    dpi=300
)

plt.show()


# =============================================================================
# 11. MATURITY SENSITIVITY PLOT
# =============================================================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    maturity_df["Maturity"],
    maturity_df["Call_Price"],
    label="Call"
)

plt.plot(
    maturity_df["Maturity"],
    maturity_df["Put_Price"],
    label="Put"
)

plt.xlabel(
    "Time to Maturity (Years)"
)

plt.ylabel(
    "Option Price"
)

plt.title(
    "Black-Scholes Price Sensitivity to Time to Maturity"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "08_2_maturity_sensitivity.png",
    dpi=300
)

plt.show()


# =============================================================================
# 12. UNDERLYING PRICE SENSITIVITY PLOT
# =============================================================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    spot_df["Spot_Price"],
    spot_df["Call_Price"],
    label="Call"
)

plt.plot(
    spot_df["Spot_Price"],
    spot_df["Put_Price"],
    label="Put"
)

plt.axvline(
    S0,
    linestyle="--",
    label="Current SPY"
)

plt.xlabel(
    "Underlying SPY Price"
)

plt.ylabel(
    "Option Price"
)

plt.title(
    "Black-Scholes Price Sensitivity to Underlying Price"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "08_2_spot_sensitivity.png",
    dpi=300
)

plt.show()


# =============================================================================
# 13. FINAL STATUS
# =============================================================================

print("\n" + "=" * 80)
print("08.2 COMPLETE")
print("=" * 80)

print("""
Calculated:

• Call Greeks
• Put Greeks
• Volatility sensitivity
• Strike sensitivity
• Maturity sensitivity
• Underlying-price sensitivity

The results have been saved as CSV and PNG files.

Next:
08.3 -- Black-Scholes validation and scenario analysis
""")


# Notebook cell 629
# =============================================================================
# 08.3 -- BLACK-SCHOLES VALIDATION AND SCENARIO ANALYSIS
# =============================================================================

print("=" * 80)
print("08.3 -- BLACK-SCHOLES VALIDATION AND SCENARIO ANALYSIS")
print("=" * 80)


# =============================================================================
# 1. BASELINE PRICES
# =============================================================================

baseline_call, baseline_put = black_scholes_price(
    S=S0,
    K=K,
    T=T,
    r=r,
    sigma=sigma
)

print("\n" + "=" * 80)
print("BASELINE")
print("=" * 80)

print(f"Spot price:       ${S0:.4f}")
print(f"Strike price:     ${K:.4f}")
print(f"Maturity:         {T:.2f} years")
print(f"Risk-free rate:   {r:.4%}")
print(f"Volatility:       {sigma:.4%}")

print(f"\nCall price:       ${baseline_call:.6f}")
print(f"Put price:        ${baseline_put:.6f}")


# =============================================================================
# 2. SCENARIO ANALYSIS
# =============================================================================

scenarios = [
    {
        "Scenario": "Base Case",
        "Spot_Multiplier": 1.00,
        "Volatility_Multiplier": 1.00,
        "Maturity": 1.00
    },
    {
        "Scenario": "Bull Market",
        "Spot_Multiplier": 1.10,
        "Volatility_Multiplier": 0.90,
        "Maturity": 1.00
    },
    {
        "Scenario": "Bear Market",
        "Spot_Multiplier": 0.90,
        "Volatility_Multiplier": 1.10,
        "Maturity": 1.00
    },
    {
        "Scenario": "High Volatility",
        "Spot_Multiplier": 1.00,
        "Volatility_Multiplier": 1.50,
        "Maturity": 1.00
    },
    {
        "Scenario": "Low Volatility",
        "Spot_Multiplier": 1.00,
        "Volatility_Multiplier": 0.50,
        "Maturity": 1.00
    },
    {
        "Scenario": "Short Maturity",
        "Spot_Multiplier": 1.00,
        "Volatility_Multiplier": 1.00,
        "Maturity": 0.25
    },
    {
        "Scenario": "Long Maturity",
        "Spot_Multiplier": 1.00,
        "Volatility_Multiplier": 1.00,
        "Maturity": 2.00
    }
]


scenario_results = []

for scenario in scenarios:

    scenario_S = (
        S0 * scenario["Spot_Multiplier"]
    )

    scenario_sigma = (
        sigma * scenario["Volatility_Multiplier"]
    )

    scenario_T = scenario["Maturity"]

    call_price, put_price = black_scholes_price(
        S=scenario_S,
        K=K,
        T=scenario_T,
        r=r,
        sigma=scenario_sigma
    )

    scenario_results.append({

        "Scenario": scenario["Scenario"],

        "Spot": scenario_S,

        "Strike": K,

        "Maturity": scenario_T,

        "Volatility": scenario_sigma,

        "Call_Price": call_price,

        "Put_Price": put_price,

        "Call_Change_Pct": (
            (call_price / baseline_call) - 1
        ) * 100,

        "Put_Change_Pct": (
            (put_price / baseline_put) - 1
        ) * 100
    })


scenario_df = pd.DataFrame(
    scenario_results
)


# =============================================================================
# 3. DISPLAY SCENARIOS
# =============================================================================

print("\n" + "=" * 80)
print("BLACK-SCHOLES SCENARIO ANALYSIS")
print("=" * 80)

print(
    scenario_df[
        [
            "Scenario",
            "Spot",
            "Maturity",
            "Volatility",
            "Call_Price",
            "Put_Price",
            "Call_Change_Pct",
            "Put_Change_Pct"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# =============================================================================
# 4. PUT-CALL PARITY VALIDATION
# =============================================================================

scenario_df["Parity_LHS"] = (
    scenario_df["Call_Price"]
    -
    scenario_df["Put_Price"]
)

scenario_df["Parity_RHS"] = (
    scenario_df["Spot"]
    -
    K * np.exp(-r * scenario_df["Maturity"])
)

scenario_df["Parity_Error"] = (
    scenario_df["Parity_LHS"]
    -
    scenario_df["Parity_RHS"]
)


print("\n" + "=" * 80)
print("PUT-CALL PARITY VALIDATION")
print("=" * 80)

print(
    scenario_df[
        [
            "Scenario",
            "Parity_LHS",
            "Parity_RHS",
            "Parity_Error"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.10f}"
    )
)


max_parity_error = (
    scenario_df["Parity_Error"]
    .abs()
    .max()
)

print(
    f"\nMaximum absolute parity error: "
    f"{max_parity_error:.12f}"
)


# =============================================================================
# 5. ECONOMIC MONOTONICITY TESTS
# =============================================================================

print("\n" + "=" * 80)
print("ECONOMIC MONOTONICITY VALIDATION")
print("=" * 80)


# Higher spot should increase call price
bull_call = scenario_df.loc[
    scenario_df["Scenario"] == "Bull Market",
    "Call_Price"
].iloc[0]

bear_call = scenario_df.loc[
    scenario_df["Scenario"] == "Bear Market",
    "Call_Price"
].iloc[0]


spot_test = bull_call > bear_call


# Higher volatility should increase both option prices
high_vol_call = scenario_df.loc[
    scenario_df["Scenario"] == "High Volatility",
    "Call_Price"
].iloc[0]

low_vol_call = scenario_df.loc[
    scenario_df["Scenario"] == "Low Volatility",
    "Call_Price"
].iloc[0]

high_vol_put = scenario_df.loc[
    scenario_df["Scenario"] == "High Volatility",
    "Put_Price"
].iloc[0]

low_vol_put = scenario_df.loc[
    scenario_df["Scenario"] == "Low Volatility",
    "Put_Price"
].iloc[0]


volatility_test = (
    high_vol_call > low_vol_call
    and
    high_vol_put > low_vol_put
)


# Longer maturity should increase ATM option values
long_call = scenario_df.loc[
    scenario_df["Scenario"] == "Long Maturity",
    "Call_Price"
].iloc[0]

short_call = scenario_df.loc[
    scenario_df["Scenario"] == "Short Maturity",
    "Call_Price"
].iloc[0]


maturity_test = long_call > short_call


print(
    f"Higher underlying --> higher call value: "
    f"{'PASS' if spot_test else 'FAIL'}"
)

print(
    f"Higher volatility --> higher option values: "
    f"{'PASS' if volatility_test else 'FAIL'}"
)

print(
    f"Longer maturity --> higher ATM call value: "
    f"{'PASS' if maturity_test else 'FAIL'}"
)


# =============================================================================
# 6. OVERALL VALIDATION
# =============================================================================

overall_validation = (
    max_parity_error < 1e-8
    and spot_test
    and volatility_test
    and maturity_test
)

print("\n" + "=" * 80)
print("OVERALL BLACK-SCHOLES VALIDATION")
print("=" * 80)

if overall_validation:
    print("STATUS: PASS")
    print(
        "The Black-Scholes implementation satisfies "
        "the numerical and economic validation checks."
    )
else:
    print("STATUS: REVIEW REQUIRED")
    print(
        "One or more validation checks failed."
    )


# =============================================================================
# 7. SAVE RESULTS
# =============================================================================

scenario_df.to_csv(
    "08_3_black_scholes_scenario_analysis.csv",
    index=False
)

print(
    "\nSaved: 08_3_black_scholes_scenario_analysis.csv"
)


# =============================================================================
# 8. SCENARIO PRICE PLOT
# =============================================================================

plot_df = scenario_df[
    [
        "Scenario",
        "Call_Price",
        "Put_Price"
    ]
].copy()


x = np.arange(
    len(plot_df)
)

width = 0.35


plt.figure(
    figsize=(12, 6)
)

plt.bar(
    x - width / 2,
    plot_df["Call_Price"],
    width,
    label="Call"
)

plt.bar(
    x + width / 2,
    plot_df["Put_Price"],
    width,
    label="Put"
)

plt.xticks(
    x,
    plot_df["Scenario"],
    rotation=30,
    ha="right"
)

plt.ylabel(
    "Option Price ($)"
)

plt.title(
    "Black-Scholes Option Prices Under Alternative Market Scenarios"
)

plt.legend()

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "08_3_black_scholes_scenario_analysis.png",
    dpi=300
)

plt.show()


# =============================================================================
# 9. FINAL STATUS
# =============================================================================

print("\n" + "=" * 80)
print("08.3 COMPLETE")
print("=" * 80)

print("""
Black-Scholes validation is complete.

Validated:
    • Put-call parity
    • Underlying-price sensitivity
    • Volatility sensitivity
    • Maturity sensitivity
    • Economic monotonicity

Saved:
    • 08_3_black_scholes_scenario_analysis.csv
    • 08_3_black_scholes_scenario_analysis.png

Next section:
    08.4 -- Monte Carlo option pricing
""")


# Notebook cell 630
# =============================================================================
# 08.4 -- MONTE CARLO OPTION PRICING
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

print("=" * 80)
print("08.4 -- MONTE CARLO OPTION PRICING")
print("=" * 80)

# -----------------------------------------------------------------------------
# 1. BASELINE BLACK-SCHOLES INPUTS
# -----------------------------------------------------------------------------

print("\nUsing baseline Black-Scholes inputs.")

print(f"Spot price (S0):       ${S0:.4f}")
print(f"Strike price (K):      ${K:.4f}")
print(f"Time to maturity (T):  {T:.2f} years")
print(f"Risk-free rate (r):    {r:.4%}")
print(f"Volatility (sigma):    {sigma:.4%}")


# -----------------------------------------------------------------------------
# 2. RECALCULATE BASELINE BLACK-SCHOLES PRICES
# -----------------------------------------------------------------------------

d1 = (
    np.log(S0 / K)
    + (r + 0.5 * sigma**2) * T
) / (sigma * np.sqrt(T))

d2 = d1 - sigma * np.sqrt(T)

baseline_call_bs = (
    S0 * norm.cdf(d1)
    - K * np.exp(-r * T) * norm.cdf(d2)
)

baseline_put_bs = (
    K * np.exp(-r * T) * norm.cdf(-d2)
    - S0 * norm.cdf(-d1)
)

print("\n" + "=" * 80)
print("BASELINE BLACK-SCHOLES PRICES")
print("=" * 80)

print(f"European Call: ${baseline_call_bs:.6f}")
print(f"European Put:  ${baseline_put_bs:.6f}")


# -----------------------------------------------------------------------------
# 3. MONTE CARLO SETTINGS
# -----------------------------------------------------------------------------

N_SIMULATIONS = 100_000
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)

print("\n" + "=" * 80)
print("MONTE CARLO SETTINGS")
print("=" * 80)

print(f"Simulations: {N_SIMULATIONS:,}")
print(f"Random seed: {RANDOM_SEED}")


# -----------------------------------------------------------------------------
# 4. SIMULATE TERMINAL PRICE
# -----------------------------------------------------------------------------

Z = np.random.standard_normal(N_SIMULATIONS)

ST = S0 * np.exp(
    (r - 0.5 * sigma**2) * T
    + sigma * np.sqrt(T) * Z
)

print("\nTerminal-price simulation complete.")

print(f"Mean simulated S_T:   ${np.mean(ST):.4f}")
print(f"Median simulated S_T: ${np.median(ST):.4f}")
print(f"Std simulated S_T:    ${np.std(ST):.4f}")


# -----------------------------------------------------------------------------
# 5. OPTION PAYOFFS
# -----------------------------------------------------------------------------

call_payoffs = np.maximum(ST - K, 0)
put_payoffs = np.maximum(K - ST, 0)

discount_factor = np.exp(-r * T)

mc_call = discount_factor * np.mean(call_payoffs)
mc_put = discount_factor * np.mean(put_payoffs)

call_se = (
    discount_factor
    * np.std(call_payoffs, ddof=1)
    / np.sqrt(N_SIMULATIONS)
)

put_se = (
    discount_factor
    * np.std(put_payoffs, ddof=1)
    / np.sqrt(N_SIMULATIONS)
)

call_ci = (
    mc_call - 1.96 * call_se,
    mc_call + 1.96 * call_se
)

put_ci = (
    mc_put - 1.96 * put_se,
    mc_put + 1.96 * put_se
)


# -----------------------------------------------------------------------------
# 6. DISPLAY MONTE CARLO RESULTS
# -----------------------------------------------------------------------------

print("\n" + "=" * 80)
print("MONTE CARLO OPTION PRICES")
print("=" * 80)

print("\nEuropean Call:")
print(f"Monte Carlo Price: ${mc_call:.6f}")
print(f"Standard Error:    ${call_se:.6f}")
print(f"95% CI:            [${call_ci[0]:.6f}, ${call_ci[1]:.6f}]")

print("\nEuropean Put:")
print(f"Monte Carlo Price: ${mc_put:.6f}")
print(f"Standard Error:    ${put_se:.6f}")
print(f"95% CI:            [${put_ci[0]:.6f}, ${put_ci[1]:.6f}]")


# -----------------------------------------------------------------------------
# 7. CORRECT MC VS BASELINE BS COMPARISON
# -----------------------------------------------------------------------------

call_diff = mc_call - baseline_call_bs
put_diff = mc_put - baseline_put_bs

call_error_pct = (
    abs(call_diff) / baseline_call_bs * 100
)

put_error_pct = (
    abs(put_diff) / baseline_put_bs * 100
)

print("\n" + "=" * 80)
print("MONTE CARLO VS BASELINE BLACK-SCHOLES")
print("=" * 80)

print("\nCALL")
print(f"Black-Scholes price: ${baseline_call_bs:.6f}")
print(f"Monte Carlo price:   ${mc_call:.6f}")
print(f"Difference:          ${call_diff:.6f}")
print(f"Absolute error:      {call_error_pct:.4f}%")

print("\nPUT")
print(f"Black-Scholes price: ${baseline_put_bs:.6f}")
print(f"Monte Carlo price:   ${mc_put:.6f}")
print(f"Difference:          ${put_diff:.6f}")
print(f"Absolute error:      {put_error_pct:.4f}%")


# -----------------------------------------------------------------------------
# 8. VALIDATION
# -----------------------------------------------------------------------------

call_inside_ci = (
    call_ci[0] <= baseline_call_bs <= call_ci[1]
)

put_inside_ci = (
    put_ci[0] <= baseline_put_bs <= put_ci[1]
)

print("\n" + "=" * 80)
print("MONTE CARLO VALIDATION")
print("=" * 80)

print(
    f"Black-Scholes Call inside MC 95% CI: "
    f"{'PASS' if call_inside_ci else 'FAIL'}"
)

print(
    f"Black-Scholes Put inside MC 95% CI:  "
    f"{'PASS' if put_inside_ci else 'FAIL'}"
)


# -----------------------------------------------------------------------------
# 9. SAVE RESULTS
# -----------------------------------------------------------------------------

mc_results = pd.DataFrame({
    "Option": ["Call", "Put"],
    "Black_Scholes_Price": [
        baseline_call_bs,
        baseline_put_bs
    ],
    "Monte_Carlo_Price": [
        mc_call,
        mc_put
    ],
    "Standard_Error": [
        call_se,
        put_se
    ],
    "CI_95_Lower": [
        call_ci[0],
        put_ci[0]
    ],
    "CI_95_Upper": [
        call_ci[1],
        put_ci[1]
    ],
    "Difference": [
        call_diff,
        put_diff
    ],
    "Absolute_Error_Pct": [
        call_error_pct,
        put_error_pct
    ],
    "Simulations": [
        N_SIMULATIONS,
        N_SIMULATIONS
    ]
})

mc_results.to_csv(
    "08_4_monte_carlo_option_pricing.csv",
    index=False
)


# -----------------------------------------------------------------------------
# 10. TERMINAL PRICE DISTRIBUTION
# -----------------------------------------------------------------------------

plt.figure(figsize=(12, 6))

plt.hist(
    ST,
    bins=100,
    density=True,
    alpha=0.7
)

plt.axvline(
    K,
    linestyle="--",
    linewidth=2,
    label="Strike Price"
)

plt.axvline(
    np.mean(ST),
    linestyle="--",
    linewidth=2,
    label="Mean Terminal Price"
)

plt.title(
    "Monte Carlo Simulation -- Terminal SPY Price Distribution"
)

plt.xlabel("Terminal SPY Price")
plt.ylabel("Density")
plt.legend()
plt.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    "08_4_monte_carlo_terminal_price_distribution.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# -----------------------------------------------------------------------------
# 11. MC VS BLACK-SCHOLES PLOT
# -----------------------------------------------------------------------------

plt.figure(figsize=(9, 6))

options = ["Call", "Put"]

bs_values = [
    baseline_call_bs,
    baseline_put_bs
]

mc_values = [
    mc_call,
    mc_put
]

x = np.arange(len(options))
width = 0.35

plt.bar(
    x - width / 2,
    bs_values,
    width,
    label="Black-Scholes"
)

plt.bar(
    x + width / 2,
    mc_values,
    width,
    label="Monte Carlo"
)

plt.xticks(x, options)
plt.ylabel("Option Price ($)")
plt.title("Monte Carlo vs Black-Scholes Option Prices")
plt.legend()
plt.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    "08_4_monte_carlo_vs_black_scholes.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# -----------------------------------------------------------------------------
# 12. COMPLETE
# -----------------------------------------------------------------------------

print("\n" + "=" * 80)
print("08.4 COMPLETE")
print("=" * 80)

print("\nSaved:")
print("08_4_monte_carlo_option_pricing.csv")
print("08_4_monte_carlo_terminal_price_distribution.png")
print("08_4_monte_carlo_vs_black_scholes.png")

print("\nNext section:")
print("08.5 -- Monte Carlo vs Black-Scholes Validation")


# Notebook cell 631
# ================================================================================
# 08.5 -- MONTE CARLO CONVERGENCE ANALYSIS
# ================================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

print("=" * 80)
print("08.5 -- MONTE CARLO CONVERGENCE ANALYSIS")
print("=" * 80)

# ------------------------------------------------------------------------------
# 1. USE EXISTING BLACK-SCHOLES INPUTS
# ------------------------------------------------------------------------------

print("\nUsing baseline Black-Scholes inputs already defined in notebook.")

print(f"Spot price (S0):       ${S0:.4f}")
print(f"Strike price (K):      ${K:.4f}")
print(f"Time to maturity (T):  {T:.2f} years")
print(f"Risk-free rate (r):    {r:.4%}")
print(f"Volatility (sigma):    {sigma:.4%}")

# ------------------------------------------------------------------------------
# 2. BLACK-SCHOLES BASELINE
# ------------------------------------------------------------------------------

def black_scholes_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (
        sigma * np.sqrt(T)
    )
    d2 = d1 - sigma * np.sqrt(T)

    return (
        S * norm.cdf(d1)
        - K * np.exp(-r * T) * norm.cdf(d2)
    )


def black_scholes_put(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (
        sigma * np.sqrt(T)
    )
    d2 = d1 - sigma * np.sqrt(T)

    return (
        K * np.exp(-r * T) * norm.cdf(-d2)
        - S * norm.cdf(-d1)
    )


bs_call = black_scholes_call(S0, K, T, r, sigma)
bs_put = black_scholes_put(S0, K, T, r, sigma)

print("\n" + "=" * 80)
print("BLACK-SCHOLES REFERENCE PRICES")
print("=" * 80)

print(f"European Call: ${bs_call:.6f}")
print(f"European Put:  ${bs_put:.6f}")

# ------------------------------------------------------------------------------
# 3. CONVERGENCE SETTINGS
# ------------------------------------------------------------------------------

simulation_sizes = np.array([
    1_000,
    5_000,
    10_000,
    25_000,
    50_000,
    100_000,
    250_000
])

max_simulations = int(simulation_sizes.max())
random_seed = 42

print("\n" + "=" * 80)
print("MONTE CARLO CONVERGENCE SETTINGS")
print("=" * 80)

print(f"Simulation sizes: {simulation_sizes.tolist()}")
print(f"Maximum simulations: {max_simulations:,}")
print(f"Random seed: {random_seed}")

# ------------------------------------------------------------------------------
# 4. GENERATE ONE LARGE SAMPLE
# ------------------------------------------------------------------------------
# Using one common set of random draws and cumulative prefixes makes the
# convergence analysis reproducible and avoids unnecessary repeated simulation.

rng = np.random.default_rng(random_seed)

Z = rng.standard_normal(max_simulations)

terminal_prices = (
    S0
    * np.exp(
        (r - 0.5 * sigma**2) * T
        + sigma * np.sqrt(T) * Z
    )
)

call_payoffs = np.maximum(terminal_prices - K, 0)
put_payoffs = np.maximum(K - terminal_prices, 0)

# ------------------------------------------------------------------------------
# 5. CALCULATE CONVERGENCE
# ------------------------------------------------------------------------------

results = []

for n in simulation_sizes:

    call_sample = call_payoffs[:n]
    put_sample = put_payoffs[:n]

    discount_factor = np.exp(-r * T)

    call_price = discount_factor * np.mean(call_sample)
    put_price = discount_factor * np.mean(put_sample)

    # Standard error of Monte Carlo estimator
    call_se = discount_factor * np.std(call_sample, ddof=1) / np.sqrt(n)
    put_se = discount_factor * np.std(put_sample, ddof=1) / np.sqrt(n)

    # 95% confidence intervals
    call_ci_low = call_price - 1.96 * call_se
    call_ci_high = call_price + 1.96 * call_se

    put_ci_low = put_price - 1.96 * put_se
    put_ci_high = put_price + 1.96 * put_se

    # Absolute percentage error relative to Black–Scholes
    call_error_pct = abs(call_price - bs_call) / bs_call * 100
    put_error_pct = abs(put_price - bs_put) / bs_put * 100

    results.append({
        "Simulations": n,

        "Call_MC_Price": call_price,
        "Call_Standard_Error": call_se,
        "Call_CI_Lower": call_ci_low,
        "Call_CI_Upper": call_ci_high,
        "Call_Absolute_Error_Pct": call_error_pct,

        "Put_MC_Price": put_price,
        "Put_Standard_Error": put_se,
        "Put_CI_Lower": put_ci_low,
        "Put_CI_Upper": put_ci_high,
        "Put_Absolute_Error_Pct": put_error_pct
    })

convergence_df = pd.DataFrame(results)

# ------------------------------------------------------------------------------
# 6. DISPLAY RESULTS
# ------------------------------------------------------------------------------

print("\n" + "=" * 80)
print("MONTE CARLO CONVERGENCE RESULTS")
print("=" * 80)

display(
    convergence_df[
        [
            "Simulations",
            "Call_MC_Price",
            "Call_Standard_Error",
            "Call_Absolute_Error_Pct",
            "Put_MC_Price",
            "Put_Standard_Error",
            "Put_Absolute_Error_Pct"
        ]
    ].round(6)
)

# ------------------------------------------------------------------------------
# 7. FINAL CONVERGENCE RESULT
# ------------------------------------------------------------------------------

final_row = convergence_df.iloc[-1]

print("\n" + "=" * 80)
print("FINAL CONVERGENCE RESULT")
print("=" * 80)

print(f"Simulations: {int(final_row['Simulations']):,}")

print("\nCALL")
print(f"Black–Scholes price: ${bs_call:.6f}")
print(f"Monte Carlo price:    ${final_row['Call_MC_Price']:.6f}")
print(f"Standard error:       ${final_row['Call_Standard_Error']:.6f}")
print(f"Absolute error:       {final_row['Call_Absolute_Error_Pct']:.4f}%")

print("\nPUT")
print(f"Black–Scholes price: ${bs_put:.6f}")
print(f"Monte Carlo price:    ${final_row['Put_MC_Price']:.6f}")
print(f"Standard error:       ${final_row['Put_Standard_Error']:.6f}")
print(f"Absolute error:       {final_row['Put_Absolute_Error_Pct']:.4f}%")

# ------------------------------------------------------------------------------
# 8. CONVERGENCE PLOT -- CALL
# ------------------------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    convergence_df["Simulations"],
    convergence_df["Call_MC_Price"],
    marker="o",
    label="Monte Carlo Call"
)

plt.axhline(
    bs_call,
    linestyle="--",
    label=f"Black-Scholes Call = ${bs_call:.4f}"
)

plt.fill_between(
    convergence_df["Simulations"],
    convergence_df["Call_CI_Lower"],
    convergence_df["Call_CI_Upper"],
    alpha=0.2,
    label="95% Confidence Interval"
)

plt.xscale("log")
plt.xlabel("Number of Simulations")
plt.ylabel("Call Option Price ($)")
plt.title("Monte Carlo Convergence -- European Call")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "08_5_monte_carlo_call_convergence.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ------------------------------------------------------------------------------
# 9. CONVERGENCE PLOT -- PUT
# ------------------------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    convergence_df["Simulations"],
    convergence_df["Put_MC_Price"],
    marker="o",
    label="Monte Carlo Put"
)

plt.axhline(
    bs_put,
    linestyle="--",
    label=f"Black–Scholes Put = ${bs_put:.4f}"
)

plt.fill_between(
    convergence_df["Simulations"],
    convergence_df["Put_CI_Lower"],
    convergence_df["Put_CI_Upper"],
    alpha=0.2,
    label="95% Confidence Interval"
)

plt.xscale("log")
plt.xlabel("Number of Simulations")
plt.ylabel("Put Option Price ($)")
plt.title("Monte Carlo Convergence -- European Put")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "08_5_monte_carlo_put_convergence.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ------------------------------------------------------------------------------
# 10. ERROR CONVERGENCE PLOT
# ------------------------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    convergence_df["Simulations"],
    convergence_df["Call_Absolute_Error_Pct"],
    marker="o",
    label="Call Absolute Error"
)

plt.plot(
    convergence_df["Simulations"],
    convergence_df["Put_Absolute_Error_Pct"],
    marker="o",
    label="Put Absolute Error"
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Number of Simulations")
plt.ylabel("Absolute Error (%)")
plt.title("Monte Carlo Pricing Error vs Number of Simulations")

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "08_5_monte_carlo_error_convergence.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ------------------------------------------------------------------------------
# 11. SAVE RESULTS
# ------------------------------------------------------------------------------

convergence_df.to_csv(
    "08_5_monte_carlo_convergence.csv",
    index=False
)

print("\n" + "=" * 80)
print("08.5 COMPLETE")
print("=" * 80)

print("\nSaved:")
print("08_5_monte_carlo_convergence.csv")
print("08_5_monte_carlo_call_convergence.png")
print("08_5_monte_carlo_put_convergence.png")
print("08_5_monte_carlo_error_convergence.png")

print("\nMonte Carlo convergence analysis is complete.")
print("The estimator should converge toward the Black–Scholes analytical prices")
print("as the number of simulations increases.")


# Notebook cell 632
# ================================================================================
# 08.6 -- MONTE CARLO SENSITIVITY AND RISK ANALYSIS
# ================================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 80)
print("08.6 -- MONTE CARLO SENSITIVITY AND RISK ANALYSIS")
print("=" * 80)

# ------------------------------------------------------------------------------
# 1. BASELINE INPUTS
# ------------------------------------------------------------------------------

print("\nUsing baseline Black-Scholes / Monte Carlo inputs.")

print(f"Spot price (S0):       ${S0:.4f}")
print(f"Strike price (K):      ${K:.4f}")
print(f"Time to maturity (T):  {T:.2f} years")
print(f"Risk-free rate (r):    {r:.4%}")
print(f"Volatility (sigma):    {sigma:.4%}")

# Number of simulations for sensitivity analysis
N_SENSITIVITY = 100_000
RANDOM_SEED = 42

# ------------------------------------------------------------------------------
# 2. MONTE CARLO PRICING FUNCTION
# ------------------------------------------------------------------------------

def monte_carlo_option_price(
    S,
    K,
    T,
    r,
    sigma,
    n_simulations=100_000,
    seed=42
):
    """
    Price European call and put options using Monte Carlo simulation.
    """

    rng = np.random.default_rng(seed)

    Z = rng.standard_normal(n_simulations)

    ST = S * np.exp(
        (r - 0.5 * sigma**2) * T
        + sigma * np.sqrt(T) * Z
    )

    discount_factor = np.exp(-r * T)

    call_payoff = np.maximum(ST - K, 0)
    put_payoff = np.maximum(K - ST, 0)

    call_price = discount_factor * np.mean(call_payoff)
    put_price = discount_factor * np.mean(put_payoff)

    return call_price, put_price


# ------------------------------------------------------------------------------
# 3. BASELINE MONTE CARLO PRICE
# ------------------------------------------------------------------------------

baseline_call_mc, baseline_put_mc = monte_carlo_option_price(
    S0,
    K,
    T,
    r,
    sigma,
    N_SENSITIVITY,
    RANDOM_SEED
)

print("\n" + "=" * 80)
print("BASELINE MONTE CARLO PRICES")
print("=" * 80)

print(f"Call: ${baseline_call_mc:.6f}")
print(f"Put:  ${baseline_put_mc:.6f}")

# ==============================================================================
# 4. VOLATILITY SENSITIVITY
# ==============================================================================

volatility_grid = np.array([
    0.08,
    0.10,
    0.12,
    0.15,
    0.171458,
    0.20,
    0.25,
    0.30
])

volatility_results = []

for vol in volatility_grid:

    call_price, put_price = monte_carlo_option_price(
        S0,
        K,
        T,
        r,
        vol,
        N_SENSITIVITY,
        RANDOM_SEED
    )

    volatility_results.append({
        "Volatility": vol,
        "Call_MC_Price": call_price,
        "Put_MC_Price": put_price
    })

volatility_df = pd.DataFrame(volatility_results)

print("\n" + "=" * 80)
print("MONTE CARLO VOLATILITY SENSITIVITY")
print("=" * 80)

print(
    volatility_df.to_string(
        index=False,
        formatters={
            "Volatility": "{:.4%}".format,
            "Call_MC_Price": "${:.6f}".format,
            "Put_MC_Price": "${:.6f}".format
        }
    )
)

# ------------------------------------------------------------------------------
# Volatility plot
# ------------------------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    volatility_df["Volatility"] * 100,
    volatility_df["Call_MC_Price"],
    marker="o",
    label="Call"
)

plt.plot(
    volatility_df["Volatility"] * 100,
    volatility_df["Put_MC_Price"],
    marker="o",
    label="Put"
)

plt.axvline(
    sigma * 100,
    linestyle="--",
    label=f"Baseline Volatility = {sigma:.2%}"
)

plt.xlabel("Annualized Volatility (%)")
plt.ylabel("Monte Carlo Option Price ($)")
plt.title("Monte Carlo Option Price Sensitivity to Volatility")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "08_6_monte_carlo_volatility_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==============================================================================
# 5. MATURITY SENSITIVITY
# ==============================================================================

maturity_grid = np.array([
    0.25,
    0.50,
    0.75,
    1.00,
    1.25,
    1.50,
    2.00
])

maturity_results = []

for maturity in maturity_grid:

    call_price, put_price = monte_carlo_option_price(
        S0,
        K,
        maturity,
        r,
        sigma,
        N_SENSITIVITY,
        RANDOM_SEED
    )

    maturity_results.append({
        "Maturity_Years": maturity,
        "Call_MC_Price": call_price,
        "Put_MC_Price": put_price
    })

maturity_df = pd.DataFrame(maturity_results)

print("\n" + "=" * 80)
print("MONTE CARLO MATURITY SENSITIVITY")
print("=" * 80)

print(
    maturity_df.to_string(
        index=False,
        formatters={
            "Maturity_Years": "{:.2f}".format,
            "Call_MC_Price": "${:.6f}".format,
            "Put_MC_Price": "${:.6f}".format
        }
    )
)

# ------------------------------------------------------------------------------
# Maturity plot
# ------------------------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    maturity_df["Maturity_Years"],
    maturity_df["Call_MC_Price"],
    marker="o",
    label="Call"
)

plt.plot(
    maturity_df["Maturity_Years"],
    maturity_df["Put_MC_Price"],
    marker="o",
    label="Put"
)

plt.axvline(
    T,
    linestyle="--",
    label=f"Baseline Maturity = {T:.2f} year"
)

plt.xlabel("Time to Maturity (Years)")
plt.ylabel("Monte Carlo Option Price ($)")
plt.title("Monte Carlo Option Price Sensitivity to Maturity")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "08_6_monte_carlo_maturity_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==============================================================================
# 6. SPOT PRICE SENSITIVITY
# ==============================================================================

spot_grid = np.array([
    0.80 * S0,
    0.90 * S0,
    0.95 * S0,
    1.00 * S0,
    1.05 * S0,
    1.10 * S0,
    1.20 * S0
])

spot_results = []

for spot in spot_grid:

    call_price, put_price = monte_carlo_option_price(
        spot,
        K,
        T,
        r,
        sigma,
        N_SENSITIVITY,
        RANDOM_SEED
    )

    spot_results.append({
        "Spot_Price": spot,
        "Call_MC_Price": call_price,
        "Put_MC_Price": put_price
    })

spot_df = pd.DataFrame(spot_results)

print("\n" + "=" * 80)
print("MONTE CARLO SPOT-PRICE SENSITIVITY")
print("=" * 80)

print(
    spot_df.to_string(
        index=False,
        formatters={
            "Spot_Price": "${:.4f}".format,
            "Call_MC_Price": "${:.6f}".format,
            "Put_MC_Price": "${:.6f}".format
        }
    )
)

# ------------------------------------------------------------------------------
# Spot plot
# ------------------------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    spot_df["Spot_Price"],
    spot_df["Call_MC_Price"],
    marker="o",
    label="Call"
)

plt.plot(
    spot_df["Spot_Price"],
    spot_df["Put_MC_Price"],
    marker="o",
    label="Put"
)

plt.axvline(
    S0,
    linestyle="--",
    label=f"Current SPY = ${S0:.2f}"
)

plt.axvline(
    K,
    linestyle=":",
    label=f"Strike = ${K:.2f}"
)

plt.xlabel("Underlying SPY Price ($)")
plt.ylabel("Monte Carlo Option Price ($)")
plt.title("Monte Carlo Option Price Sensitivity to Underlying Price")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "08_6_monte_carlo_spot_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==============================================================================
# 7. ECONOMIC MONOTONICITY CHECK
# ==============================================================================

print("\n" + "=" * 80)
print("MONTE CARLO ECONOMIC MONOTONICITY CHECK")
print("=" * 80)

call_spot_pass = np.all(
    np.diff(spot_df["Call_MC_Price"]) >= 0
)

put_spot_pass = np.all(
    np.diff(spot_df["Put_MC_Price"]) <= 0
)

call_vol_pass = np.all(
    np.diff(volatility_df["Call_MC_Price"]) >= 0
)

put_vol_pass = np.all(
    np.diff(volatility_df["Put_MC_Price"]) >= 0
)

call_maturity_pass = np.all(
    np.diff(maturity_df["Call_MC_Price"]) >= 0
)

put_maturity_pass = np.all(
    np.diff(maturity_df["Put_MC_Price"]) >= 0
)

print(
    "Higher underlying --> higher call value: "
    + ("PASS" if call_spot_pass else "CHECK")
)

print(
    "Higher underlying --> lower put value: "
    + ("PASS" if put_spot_pass else "CHECK")
)

print(
    "Higher volatility --> higher call value: "
    + ("PASS" if call_vol_pass else "CHECK")
)

print(
    "Higher volatility --> higher put value: "
    + ("PASS" if put_vol_pass else "CHECK")
)

print(
    "Longer maturity --> higher call value: "
    + ("PASS" if call_maturity_pass else "CHECK")
)

print(
    "Longer maturity --> higher put value: "
    + ("PASS" if put_maturity_pass else "CHECK")
)

# ==============================================================================
# 8. SAVE RESULTS
# ==============================================================================

volatility_df.to_csv(
    "08_6_monte_carlo_volatility_sensitivity.csv",
    index=False
)

maturity_df.to_csv(
    "08_6_monte_carlo_maturity_sensitivity.csv",
    index=False
)

spot_df.to_csv(
    "08_6_monte_carlo_spot_sensitivity.csv",
    index=False
)

# ==============================================================================
# 9. FINAL SUMMARY
# ==============================================================================

print("\n" + "=" * 80)
print("08.6 COMPLETE")
print("=" * 80)

print("\nSaved:")
print("08_6_monte_carlo_volatility_sensitivity.csv")
print("08_6_monte_carlo_maturity_sensitivity.csv")
print("08_6_monte_carlo_spot_sensitivity.csv")

print("\nSaved plots:")
print("08_6_monte_carlo_volatility_sensitivity.png")
print("08_6_monte_carlo_maturity_sensitivity.png")
print("08_6_monte_carlo_spot_sensitivity.png")

print("\nMonte Carlo sensitivity and risk analysis is complete.")


# Notebook cell 633
# ================================================================================
# 08.7 -- MONTE CARLO FINAL VALIDATION AND INTERPRETATION
# ================================================================================

import numpy as np
import pandas as pd
import os

print("=" * 80)
print("08.7 -- MONTE CARLO FINAL VALIDATION AND INTERPRETATION")
print("=" * 80)

# ==============================================================================
# 1. BASELINE INPUTS
# ==============================================================================

print("\n" + "=" * 80)
print("BASELINE PARAMETERS")
print("=" * 80)

print(f"Spot price (S0):       ${S0:.4f}")
print(f"Strike price (K):      ${K:.4f}")
print(f"Time to maturity (T):  {T:.2f} years")
print(f"Risk-free rate (r):    {r:.4%}")
print(f"Volatility (sigma):    {sigma:.4%}")

# ==============================================================================
# 2. BLACK-SCHOLES REFERENCE
# ==============================================================================

bs_call = black_scholes_call(S0, K, T, r, sigma)
bs_put = black_scholes_put(S0, K, T, r, sigma)

print("\n" + "=" * 80)
print("BLACK-SCHOLES REFERENCE PRICES")
print("=" * 80)

print(f"European Call: ${bs_call:.6f}")
print(f"European Put:  ${bs_put:.6f}")

# ==============================================================================
# 3. FINAL MONTE CARLO SIMULATION
# ==============================================================================

N_FINAL = 250_000
SEED_FINAL = 42

rng = np.random.default_rng(SEED_FINAL)

Z = rng.standard_normal(N_FINAL)

ST = S0 * np.exp(
    (r - 0.5 * sigma**2) * T
    + sigma * np.sqrt(T) * Z
)

discount_factor = np.exp(-r * T)

call_payoff = np.maximum(ST - K, 0)
put_payoff = np.maximum(K - ST, 0)

call_discounted = discount_factor * call_payoff
put_discounted = discount_factor * put_payoff

mc_call = np.mean(call_discounted)
mc_put = np.mean(put_discounted)

call_se = np.std(call_discounted, ddof=1) / np.sqrt(N_FINAL)
put_se = np.std(put_discounted, ddof=1) / np.sqrt(N_FINAL)

call_ci = (
    mc_call - 1.96 * call_se,
    mc_call + 1.96 * call_se
)

put_ci = (
    mc_put - 1.96 * put_se,
    mc_put + 1.96 * put_se
)

# ==============================================================================
# 4. FINAL MONTE CARLO RESULTS
# ==============================================================================

print("\n" + "=" * 80)
print("FINAL MONTE CARLO RESULTS")
print("=" * 80)

print(f"Simulations: {N_FINAL:,}")

print("\nCALL")
print(f"Monte Carlo price: ${mc_call:.6f}")
print(f"Standard error:    ${call_se:.6f}")
print(
    f"95% CI:            "
    f"[${call_ci[0]:.6f}, ${call_ci[1]:.6f}]"
)

print("\nPUT")
print(f"Monte Carlo price: ${mc_put:.6f}")
print(f"Standard error:    ${put_se:.6f}")
print(
    f"95% CI:            "
    f"[${put_ci[0]:.6f}, ${put_ci[1]:.6f}]"
)

# ==============================================================================
# 5. COMPARISON WITH BLACK-SCHOLES
# ==============================================================================

call_difference = mc_call - bs_call
put_difference = mc_put - bs_put

call_error_pct = abs(call_difference) / bs_call * 100
put_error_pct = abs(put_difference) / bs_put * 100

print("\n" + "=" * 80)
print("MONTE CARLO VS BLACK-SCHOLES")
print("=" * 80)

print("\nCALL")
print(f"Black-Scholes price: ${bs_call:.6f}")
print(f"Monte Carlo price:   ${mc_call:.6f}")
print(f"Difference:          ${call_difference:.6f}")
print(f"Absolute error:      {call_error_pct:.4f}%")

print("\nPUT")
print(f"Black-Scholes price: ${bs_put:.6f}")
print(f"Monte Carlo price:   ${mc_put:.6f}")
print(f"Difference:          ${put_difference:.6f}")
print(f"Absolute error:      {put_error_pct:.4f}%")

# ==============================================================================
# 6. CONFIDENCE INTERVAL VALIDATION
# ==============================================================================

call_inside_ci = (
    call_ci[0] <= bs_call <= call_ci[1]
)

put_inside_ci = (
    put_ci[0] <= bs_put <= put_ci[1]
)

print("\n" + "=" * 80)
print("CONFIDENCE INTERVAL VALIDATION")
print("=" * 80)

print(
    "Black-Scholes Call inside Monte Carlo 95% CI: "
    + ("PASS" if call_inside_ci else "CHECK")
)

print(
    "Black-Scholes Put inside Monte Carlo 95% CI: "
    + ("PASS" if put_inside_ci else "CHECK")
)

# ==============================================================================
# 7. PUT-CALL PARITY VALIDATION
# ==============================================================================

mc_parity_lhs = mc_call - mc_put
mc_parity_rhs = S0 - K * np.exp(-r * T)

mc_parity_error = mc_parity_lhs - mc_parity_rhs

print("\n" + "=" * 80)
print("MONTE CARLO PUT-CALL PARITY CHECK")
print("=" * 80)

print(f"Monte Carlo C - P:       {mc_parity_lhs:.8f}")
print(f"S - K exp(-rT):          {mc_parity_rhs:.8f}")
print(f"Parity difference:       {mc_parity_error:.8f}")

# Monte Carlo parity will not be exactly zero because of simulation noise.
parity_pass = abs(mc_parity_error) < 0.50

print(
    "Monte Carlo parity consistency: "
    + ("PASS" if parity_pass else "CHECK")
)

# ==============================================================================
# 8. OVERALL VALIDATION
# ==============================================================================

overall_pass = (
    call_inside_ci
    and put_inside_ci
    and parity_pass
)

print("\n" + "=" * 80)
print("OVERALL MONTE CARLO VALIDATION")
print("=" * 80)

print(
    "STATUS: "
    + ("PASS" if overall_pass else "CHECK")
)

if overall_pass:
    print(
        "The Monte Carlo pricing implementation is "
        "consistent with the Black-Scholes analytical benchmark."
    )
else:
    print(
        "Monte Carlo validation requires further inspection."
    )

# ==============================================================================
# 9. SAVE FINAL VALIDATION RESULTS
# ==============================================================================

validation_df = pd.DataFrame({
    "Option": ["Call", "Put"],
    "Black_Scholes_Price": [bs_call, bs_put],
    "Monte_Carlo_Price": [mc_call, mc_put],
    "Standard_Error": [call_se, put_se],
    "CI_Lower": [call_ci[0], put_ci[0]],
    "CI_Upper": [call_ci[1], put_ci[1]],
    "Difference": [call_difference, put_difference],
    "Absolute_Error_Pct": [call_error_pct, put_error_pct],
    "BS_Inside_95CI": [call_inside_ci, put_inside_ci]
})

validation_df.to_csv(
    "08_7_monte_carlo_final_validation.csv",
    index=False
)

print("\nSaved:")
print("08_7_monte_carlo_final_validation.csv")

print("\n" + "=" * 80)
print("08.7 COMPLETE")
print("=" * 80)
