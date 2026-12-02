"""Analytical and simulation-based option pricing."""


import numpy as np
from scipy.stats import norm


# Original notebook cell 627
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


# Original notebook cell 628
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


# Original notebook cell 631
def black_scholes_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (
        sigma * np.sqrt(T)
    )
    d2 = d1 - sigma * np.sqrt(T)

    return (
        S * norm.cdf(d1)
        - K * np.exp(-r * T) * norm.cdf(d2)
    )


# Original notebook cell 631
def black_scholes_put(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (
        sigma * np.sqrt(T)
    )
    d2 = d1 - sigma * np.sqrt(T)

    return (
        K * np.exp(-r * T) * norm.cdf(-d2)
        - S * norm.cdf(-d1)
    )


# Original notebook cell 632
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
