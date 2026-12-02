"""Original FinSight research implementations.

Requires notebook-specific dependencies.
Not an independently executable public API.
"""


# Original notebook cell 638
# Dependencies: RF, wf_portfolio_return, wf_portfolio_volatility
def wf_sharpe(
    weights,
    mean_returns,
    covariance,
    rf=RF
):

    volatility = (
        wf_portfolio_volatility(
            weights,
            covariance
        )
    )

    if volatility <= 0:
        return -1e10

    return (
        wf_portfolio_return(
            weights,
            mean_returns
        )
        - rf
    ) / volatility


# Original notebook cell 638
# Dependencies: RF, TRADING_DAYS, assets, minimize, np, wf_sharpe
def optimize_max_sharpe(
    train_data
):

    mu = (
        train_data.mean()
        * TRADING_DAYS
    )

    covariance = (
        train_data.cov()
        * TRADING_DAYS
    )

    n = len(assets)

    initial = (
        np.ones(n)
        / n
    )

    constraints = [
        {
            "type": "eq",
            "fun": lambda w:
                np.sum(w) - 1
        }
    ]

    bounds = [
        (0, 1)
        for _ in range(n)
    ]

    result = minimize(

        lambda w:
            -wf_sharpe(
                w,
                mu,
                covariance,
                RF
            ),

        initial,

        method="SLSQP",

        bounds=bounds,

        constraints=constraints,

        options={
            "maxiter": 1000,
            "ftol": 1e-12
        }
    )

    if not result.success:

        print(
            "Warning: Maximum-Sharpe optimization:",
            result.message
        )

    weights = np.asarray(
        result.x,
        dtype=float
    )

    # Numerical cleanup
    weights = np.maximum(
        weights,
        0
    )

    weights = (
        weights
        / weights.sum()
    )

    return weights


# Original notebook cell 638
# Dependencies: TRADING_DAYS, assets, minimize, np, wf_portfolio_volatility
def optimize_min_vol(
    train_data
):

    covariance = (
        train_data.cov()
        * TRADING_DAYS
    )

    n = len(assets)

    initial = (
        np.ones(n)
        / n
    )

    constraints = [
        {
            "type": "eq",
            "fun": lambda w:
                np.sum(w) - 1
        }
    ]

    bounds = [
        (0, 1)
        for _ in range(n)
    ]

    result = minimize(

        lambda w:
            wf_portfolio_volatility(
                w,
                covariance
            ),

        initial,

        method="SLSQP",

        bounds=bounds,

        constraints=constraints,

        options={
            "maxiter": 1000,
            "ftol": 1e-12
        }
    )

    if not result.success:

        print(
            "Warning: Minimum-Volatility optimization:",
            result.message
        )

    weights = np.asarray(
        result.x,
        dtype=float
    )

    weights = np.maximum(
        weights,
        0
    )

    weights = (
        weights
        / weights.sum()
    )

    return weights
