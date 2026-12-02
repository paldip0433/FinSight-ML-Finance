# Research findings

## Classical machine learning

None of the tested classifiers exceeded the
majority-class accuracy of 57.31%.

## Volatility and risk

EGARCH achieved the lowest AIC.
GJR-GARCH achieved the lowest forecast QLIKE.

The observed 95% and 99% VaR violation rates
were 5.64% and 1.80%, above their target rates.

## Deep learning

In the paired comparison, Transformer RMSE
was 0.01017449, compared with LSTM RMSE
of 0.01019286 and zero-return RMSE of 0.01020422.

The paired t-test p-value was 0.22659.
The Wilcoxon p-value was 0.20935.

The reported bootstrap confidence interval
for the mean absolute-error difference spans zero.
The results do not establish a reliable advantage.

The separately saved locked LSTM has an MAE
of 0.006723 and an RMSE of 0.010182.
These results belong to a different saved version.

## Derivative pricing

Monte Carlo call and put prices differed from
Black-Scholes prices by approximately 0.066%
and 0.006%, respectively.

Both analytical prices were inside the simulated
95% confidence intervals.

## Trading and portfolio allocation

The final Transformer trading strategy did not
outperform buy and hold in total return.

PPO produced a negative out-of-sample return.
High turnover and transaction costs were concerns.

Conventional portfolio benchmarks performed
better than PPO in the preserved experiment.

## Limitations

The experiments use historical market data.
Small forecasting improvements do not establish
a profitable trading strategy.

The PPO results represent one preserved run,
not a multi-seed robustness study.

The portable notebook has not been validated
through a complete fresh execution.
