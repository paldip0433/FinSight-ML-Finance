"""Market data processing utilities."""


# Original notebook cell 0
def find_column(
    dataframe,
    candidates,
    asset_name=None
):

    for column in candidates:

        if column in dataframe.columns:

            return column

    if asset_name is not None:

        raise ValueError(
            f"Could not find column for {asset_name}.\n"
            f"Expected one of:\n{candidates}"
        )

    return None
