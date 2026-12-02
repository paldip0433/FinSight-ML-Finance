"""Original FinSight research implementations.

Requires notebook-specific dependencies.
Not an independently executable public API.
"""


# Original notebook cell 637
# Dependencies: RF, portfolio_return, portfolio_volatility
def portfolio_sharpe(weights, mu, cov, rf=RF):
    vol = portfolio_volatility(weights, cov)

    if vol == 0:
        return -999

    return (portfolio_return(weights, mu) - rf) / vol


# Original notebook cell 637
# Dependencies: RF, TRADING_DAYS, calculate_max_drawdown, np
def calculate_metrics(returns_series):

    total_return = (1 + returns_series).prod() - 1

    annualized_return = (
        (1 + total_return)
        ** (TRADING_DAYS / len(returns_series))
        - 1
    )

    annualized_volatility = (
        returns_series.std() * np.sqrt(TRADING_DAYS)
    )

    sharpe = (
        (annualized_return - RF) / annualized_volatility
        if annualized_volatility > 0
        else np.nan
    )

    maximum_drawdown = calculate_max_drawdown(returns_series)

    return {
        'Total_Return': total_return,
        'Annualized_Return': annualized_return,
        'Annualized_Volatility': annualized_volatility,
        'Sharpe_Ratio': sharpe,
        'Maximum_Drawdown': maximum_drawdown
    }


# Original notebook cell 639
# Dependencies: RF, TRADING_DAYS, np, pd
def performance_metrics(
    returns,
    rf=RF
):

    returns = (
        pd.Series(
            returns
        )
        .astype(float)
        .dropna()
    )


    n = len(returns)


    total_return = (
        (1 + returns).prod()
        - 1
    )


    annualized_return = (
        (1 + total_return)
        ** (
            TRADING_DAYS
            / n
        )
        - 1
    )


    annualized_volatility = (
        returns.std(ddof=1)
        * np.sqrt(TRADING_DAYS)
    )


    daily_rf = (
        (1 + rf)
        ** (1 / TRADING_DAYS)
        - 1
    )


    if returns.std(ddof=1) > 0:

        sharpe = (
            (
                returns.mean()
                - daily_rf
            )
            / returns.std(ddof=1)
        ) * np.sqrt(
            TRADING_DAYS
        )

    else:

        sharpe = np.nan


    wealth = (
        1 + returns
    ).cumprod()


    running_max = (
        wealth.cummax()
    )


    drawdown = (
        wealth
        / running_max
        - 1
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
