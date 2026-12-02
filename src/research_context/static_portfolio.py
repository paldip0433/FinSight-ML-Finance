"""Original FinSight research implementations.

Requires notebook-specific dependencies.
Not an independently executable public API.
"""


# Original notebook cell 635
# Dependencies: mu, np
def portfolio_return(weights):
    return np.dot(weights, mu)


# Original notebook cell 635
# Dependencies: cov_matrix, np
def portfolio_volatility(weights):
    return np.sqrt(
        np.dot(
            weights.T,
            np.dot(cov_matrix, weights)
        )
    )


# Original notebook cell 635
# Dependencies: portfolio_return, portfolio_volatility, risk_free_rate
def portfolio_sharpe(weights):
    vol = portfolio_volatility(weights)

    if vol <= 0:
        return -999

    return (
        portfolio_return(weights) - risk_free_rate
    ) / vol
