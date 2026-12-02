"""Original FinSight research implementations.

Requires notebook-specific dependencies.
Not an independently executable public API.
"""


# Original notebook cell 617
# Dependencies: 
def find_column(df, candidates):

    for col in candidates:

        if col in df.columns:
            return col

    return None
