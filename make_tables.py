"""
make_tables.py

Collect final metrics for:
    - MNIST (results/mnist_metrics.csv)
    - PBMC3k (results/pbmc3k_metrics.csv)

and produce LaTeX tables with:
    - one row per method,
    - numeric columns rounded to 3 decimals,
    - boldface for the best value in each metric column.

Outputs:
    - results/mnist_table_final.tex
    - results/pbmc3k_table_final.tex
"""

import pandas as pd


def style_table(df, bold_cols=None):
    """
    Format numeric columns to 3 decimals and bold the maximum
    value in each specified column.

    Args:
        df        : pandas DataFrame
        bold_cols : list of column names to highlight

    Returns:
        df_fmt    : formatted DataFrame with LaTeX commands embedded.
    """
    df_fmt = df.copy()
    for col in bold_cols or []:
        idx = df[col].astype(float).idxmax()

        def _fmt(x, row_idx):
            x_val = float(x)
            if row_idx == df.index.get_loc(idx):
                return f"\\textbf{{{x_val:.3f}}}"
            else:
                return f"{x_val:.3f}"

        df_fmt[col] = [
            _fmt(x, i) for i, x in enumerate(df[col].values)
        ]
    return df_fmt


def main():
    mnist = pd.read_csv("results/mnist_metrics.csv")
    pbmc  = pd.read_csv("results/pbmc3k_metrics.csv")

    mnist_ = mnist[
        ["Method", "Silhouette", "Trust.", "Continuity",
         "kNN-Jacc.", "TopoPres", "Global_rho"]
    ].copy()

    pbmc_  = pbmc[
        ["Method", "Silhouette", "Trust.", "kNN-Jacc.",
         "CPP", "Global_rho", "TAES"]
    ].copy()

    # Bold the best value in each metric column
    mnist_fmt = style_table(
        mnist_,
        bold_cols=[
            "Silhouette", "Trust.", "Continuity",
            "kNN-Jacc.", "TopoPres", "Global_rho"
        ]
    )
    pbmc_fmt  = style_table(
        pbmc_,
        bold_cols=[
            "Silhouette", "Trust.", "kNN-Jacc.",
            "CPP", "Global_rho", "TAES"
        ]
    )

    with open("results/mnist_table_final.tex", "w", encoding="utf-8") as f:
        f.write(mnist_fmt.to_latex(index=False, escape=False))

    with open("results/pbmc3k_table_final.tex", "w", encoding="utf-8") as f:
        f.write(pbmc_fmt.to_latex(index=False, escape=False))


if __name__ == "__main__":
    main()
