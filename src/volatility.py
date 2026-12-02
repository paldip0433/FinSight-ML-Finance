"""Volatility forecasting and tail-risk utilities."""


import numpy as np
from scipy.stats import t


# Original notebook cell 342
def calculate_qlike(
    actual_variance,
    forecast_variance
):

    actual_variance = np.asarray(
        actual_variance
    )

    forecast_variance = np.maximum(
        np.asarray(
            forecast_variance
        ),
        1e-12
    )

    return np.mean(

        (
            actual_variance
            /
            forecast_variance
        )
        +
        np.log(
            forecast_variance
        )
    )


# Original notebook cell 367
def student_t_quantile(
    probability,
    degrees_of_freedom
):

    # --------------------------------------------------------
    # arch uses a standardized Student-t distribution
    # with unit variance.
    # --------------------------------------------------------

    raw_quantile = t.ppf(
        probability,
        degrees_of_freedom
    )


    scale_factor = np.sqrt(
        (
            degrees_of_freedom - 2
        )
        /
        degrees_of_freedom
    )


    return (
        raw_quantile
        *
        scale_factor
    )


# Original notebook cell 369
def student_t_expected_shortfall_quantile(
    probability,
    degrees_of_freedom
):

    nu = degrees_of_freedom


    # Raw Student-t quantile
    q_raw = t.ppf(
        probability,
        nu
    )


    # Standardization used by arch
    scale_factor = np.sqrt(
        (nu - 2) / nu
    )


    # Density at raw quantile
    pdf_value = t.pdf(
        q_raw,
        nu
    )


    # Expected value below q_raw
    raw_es = -(
        (
            nu
            +
            q_raw ** 2
        )
        /
        (
            (nu - 1)
            *
            probability
        )
    ) * pdf_value


    # Standardized ES
    standardized_es = (
        raw_es
        *
        scale_factor
    )


    return standardized_es
