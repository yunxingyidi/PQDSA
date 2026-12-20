import pandas as pd

pilot = [0, 6, 13, 20, 26]


def table(df):
    return "\n".join(
        ["|" + "|".join(df.columns) + "|", "|" + "---|" * len(df.columns)]
        + [
            "|"
            + "|".join(
                "—" if pd.isna(x) else f"{x:.3f}" if isinstance(x, float) else str(x) for x in row
            )
            + "|"
            for row in df.itertuples(index=False, name=None)
        ]
    )
