"""Trading performance and statistical evaluation."""


import numpy as np
import pandas as pd


# Original notebook cell 618
def annualized_return(returns):

    returns = np.asarray(
        returns.dropna()
    )

    n = len(returns)

    if n == 0:
        return np.nan

    cumulative = np.prod(
        1 + returns
    )

    return cumulative ** (
        252 / n
    ) - 1


# Original notebook cell 618
def annualized_volatility(returns):

    return (
        returns.std(
            ddof=1
        )
        *
        np.sqrt(252)
    )


# Original notebook cell 618
def sharpe_ratio(returns):

    vol = annualized_volatility(
        returns
    )

    if vol == 0:
        return np.nan

    return (
        annualized_return(
            returns
        )
        /
        vol
    )


# Original notebook cell 618
def maximum_drawdown(returns):

    wealth = (
        1 + returns
    ).cumprod()

    running_max = (
        wealth.cummax()
    )

    drawdown = (
        wealth / running_max
    ) - 1

    return drawdown.min()


# Original notebook cell 618
def total_return(returns):

    return (
        np.prod(
            1 + returns.dropna()
        )
        - 1
    )


# Original notebook cell 618
def win_rate(returns):

    returns = returns.dropna()

    if len(returns) == 0:
        return np.nan

    return (
        returns > 0
    ).mean()


# Original notebook cell 619
def calculate_metrics(returns):

    returns = pd.Series(
        returns
    ).dropna()

    if len(returns) == 0:
        return {
            "Total_Return": np.nan,
            "Annualized_Return": np.nan,
            "Volatility": np.nan,
            "Sharpe": np.nan,
            "Max_Drawdown": np.nan
        }

    wealth = (
        1 + returns
    ).cumprod()

    total_return = (
        wealth.iloc[-1] - 1
    )

    annualized_return = (
        (1 + total_return)
        **
        (252 / len(returns))
        - 1
    )

    volatility = (
        returns.std(ddof=1)
        * np.sqrt(252)
    )

    sharpe = (
        annualized_return / volatility
        if volatility > 0
        else np.nan
    )

    running_max = wealth.cummax()

    drawdown = (
        wealth / running_max
    ) - 1

    max_drawdown = drawdown.min()

    return {
        "Total_Return":
            total_return,

        "Annualized_Return":
            annualized_return,

        "Volatility":
            volatility,

        "Sharpe":
            sharpe,

        "Max_Drawdown":
            max_drawdown
    }


# Original notebook cell 620
def regime_metrics(returns):

    returns = pd.Series(
        returns
    ).dropna()

    if len(returns) == 0:

        return {

            "Observations": 0,
            "Total_Return": np.nan,
            "Annualized_Return": np.nan,
            "Volatility": np.nan,
            "Sharpe": np.nan,
            "Max_Drawdown": np.nan,
            "Win_Rate": np.nan
        }


    wealth = (
        1 + returns
    ).cumprod()


    total_return = (
        wealth.iloc[-1] - 1
    )


    annualized_return = (
        (1 + total_return)
        **
        (252 / len(returns))
        - 1
    )


    volatility = (
        returns.std(
            ddof=1
        )
        *
        np.sqrt(252)
    )


    sharpe = (

        annualized_return
        /
        volatility

        if volatility > 0

        else np.nan
    )


    running_max = (
        wealth.cummax()
    )


    drawdown = (
        wealth
        /
        running_max
    ) - 1


    max_drawdown = (
        drawdown.min()
    )


    win_rate = (
        returns > 0
    ).mean()


    return {

        "Observations":
            len(returns),

        "Total_Return":
            total_return,

        "Annualized_Return":
            annualized_return,

        "Volatility":
            volatility,

        "Sharpe":
            sharpe,

        "Max_Drawdown":
            max_drawdown,

        "Win_Rate":
            win_rate
    }


# Original notebook cell 621
def calculate_strategy_metrics(
    returns,
    signals
):

    returns = pd.Series(
        returns
    ).fillna(0)

    signals = pd.Series(
        signals
    ).fillna(0)


    wealth = (
        1 + returns
    ).cumprod()


    total_return = (
        wealth.iloc[-1] - 1
    )


    annualized_return = (
        (1 + total_return)
        **
        (252 / len(returns))
        - 1
    )


    volatility = (
        returns.std(ddof=1)
        * np.sqrt(252)
    )


    sharpe = (
        annualized_return / volatility
        if volatility > 0
        else np.nan
    )


    running_max = (
        wealth.cummax()
    )


    drawdown = (
        wealth / running_max
    ) - 1


    max_drawdown = (
        drawdown.min()
    )


    win_rate = (
        returns > 0
    ).mean()


    turnover = (
        signals.diff()
        .abs()
        .fillna(abs(signals.iloc[0]))
    )


    trades = (
        turnover > 0
    ).sum()


    return {

        "Total_Return":
            total_return,

        "Annualized_Return":
            annualized_return,

        "Volatility":
            volatility,

        "Sharpe":
            sharpe,

        "Max_Drawdown":
            max_drawdown,

        "Win_Rate":
            win_rate,

        "Trades":
            trades
    }


# Original notebook cell 623
def bootstrap_mean_difference(
    difference,
    n_bootstrap=10000,
    confidence=0.95,
    random_state=42
):

    rng = np.random.default_rng(
        random_state
    )

    difference = np.asarray(
        difference
    )

    bootstrap_means = np.empty(
        n_bootstrap
    )


    n = len(difference)


    for i in range(
        n_bootstrap
    ):

        sample = rng.choice(
            difference,
            size=n,
            replace=True
        )

        bootstrap_means[i] = (
            sample.mean()
        )


    alpha = (
        1 - confidence
    )


    lower = np.quantile(
        bootstrap_means,
        alpha / 2
    )

    upper = np.quantile(
        bootstrap_means,
        1 - alpha / 2
    )


    return (
        difference.mean(),
        lower,
        upper
    )


# Original notebook cell 623
def cohens_d_paired(
    difference
):

    difference = np.asarray(
        difference
    )

    return (
        difference.mean()
        /
        difference.std(
            ddof=1
        )
    )
