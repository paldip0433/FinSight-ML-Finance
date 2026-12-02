"""Portfolio performance and optimization utilities."""


import numpy as np
import pandas as pd


# Original notebook cell 634
def portfolio_performance(weights, returns, covariance):

    expected_return = np.dot(
        weights,
        returns
    )

    volatility = np.sqrt(
        np.dot(
            weights.T,
            np.dot(covariance, weights)
        )
    )

    sharpe = (
        expected_return / volatility
        if volatility > 0
        else np.nan
    )

    return expected_return, volatility, sharpe


# Original notebook cell 637
def portfolio_return(weights, mu):
    return np.dot(weights, mu)


# Original notebook cell 637
def portfolio_volatility(weights, cov):
    return np.sqrt(np.dot(weights.T, np.dot(cov, weights)))


# Original notebook cell 637
def calculate_max_drawdown(returns_series):

    wealth = (1 + returns_series).cumprod()

    running_max = wealth.cummax()

    drawdown = wealth / running_max - 1

    return drawdown.min()


# Original notebook cell 638
def wf_portfolio_return(
    weights,
    mean_returns
):

    return np.dot(
        weights,
        mean_returns
    )


# Original notebook cell 638
def wf_portfolio_volatility(
    weights,
    covariance
):

    variance = np.dot(
        weights.T,
        np.dot(
            covariance,
            weights
        )
    )

    return np.sqrt(
        max(variance, 0)
    )


# Original notebook cell 646
def calculate_rl_performance(
    history,
    risk_free_rate=0.05
):

    returns = (
        history[
            "Net_Return"
        ]
        .astype(float)
        .dropna()
    )


    if len(returns) == 0:

        raise ValueError(
            "No valid returns available."
        )


    # --------------------------------------------------------
    # Total return
    # --------------------------------------------------------

    total_return = (
        history[
            "Portfolio_Value"
        ].iloc[-1]
        - 1.0
    )


    n = len(returns)


    # --------------------------------------------------------
    # Annualized return
    # --------------------------------------------------------

    if (
        1.0 + total_return
    ) > 0:

        annualized_return = (
            (1.0 + total_return)
            ** (252 / n)
            - 1.0
        )

    else:

        annualized_return = -1.0


    # --------------------------------------------------------
    # Annualized volatility
    # --------------------------------------------------------

    annualized_volatility = (
        returns.std(ddof=1)
        * np.sqrt(252)
    )


    # --------------------------------------------------------
    # Sharpe ratio
    # --------------------------------------------------------

    if annualized_volatility > 0:

        sharpe = (
            annualized_return
            - risk_free_rate
        ) / annualized_volatility

    else:

        sharpe = np.nan


    # --------------------------------------------------------
    # Maximum drawdown
    # --------------------------------------------------------

    wealth = (
        history[
            "Portfolio_Value"
        ]
    )


    running_max = (
        wealth.cummax()
    )


    drawdown = (
        wealth
        / running_max
        - 1.0
    )


    maximum_drawdown = (
        drawdown.min()
    )


    return {

        "Total_Return":
            total_return,

        "Annualized_Return":
            annualized_return,

        "Annualized_Volatility":
            annualized_volatility,

        "Sharpe_Ratio":
            sharpe,

        "Maximum_Drawdown":
            maximum_drawdown
    }
