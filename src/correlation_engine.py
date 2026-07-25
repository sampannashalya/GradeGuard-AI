import os
import pandas as pd
import numpy as np


# ---------------------------------------------------------
# GradeGuard AI
# Process Correlation & Hidden Lag Relationship Discovery
# ---------------------------------------------------------

DATA_PATH = "data/grade_transitions.csv"
OUTPUT_PATH = "results/discovered_correlations.csv"
MATRIX_PATH = "results/correlation_matrix.csv"


PROCESS_VARIABLES = [
    "stock_flow",
    "filler_flow",
    "steam_pressure",
    "machine_speed",
    "moisture",
    "ash",
    "caliper"
]

LAGS = [0, 5, 10, 15, 30, 45, 60]


def load_data():
    print("Loading GradeGuard dataset...")

    df = pd.read_csv(DATA_PATH)

    print(f"Rows        : {len(df):,}")
    print(f"Transitions : {df['transition_id'].nunique()}")

    return df


# ---------------------------------------------------------
# Standard correlation analysis
# ---------------------------------------------------------

def calculate_standard_correlations(df):

    print("\nCalculating standard process correlations...")

    columns = [
        "basis_weight",
        "stock_flow",
        "filler_flow",
        "steam_pressure",
        "machine_speed",
        "moisture",
        "ash",
        "caliper"
    ]

    correlation_matrix = (
        df[columns]
        .corr(method="pearson")
    )

    os.makedirs("results", exist_ok=True)

    correlation_matrix.to_csv(MATRIX_PATH)

    print(
        f"Correlation matrix saved to: {MATRIX_PATH}"
    )

    print("\nCorrelation with Basis Weight:")

    bw_corr = (
        correlation_matrix["basis_weight"]
        .drop("basis_weight")
        .sort_values(
            key=abs,
            ascending=False
        )
    )

    for variable, correlation in bw_corr.items():

        print(
            f"{variable:<20} : {correlation:+.4f}"
        )

    return correlation_matrix


# ---------------------------------------------------------
# Lagged correlation discovery
# ---------------------------------------------------------

def calculate_lagged_correlations(df):

    print("\nSearching for hidden lagged relationships...")
    print(
        "Testing process variables against FUTURE Basis Weight."
    )

    results = []

    grouped = df.groupby("transition_id")

    for variable in PROCESS_VARIABLES:

        print(f"\nAnalyzing {variable}...")

        for lag in LAGS:

            x_values = []
            y_values = []

            for _, transition in grouped:

                transition = transition.sort_values(
                    "seconds"
                )

                if lag == 0:

                    x = transition[variable]
                    y = transition["basis_weight"]

                else:

                    # Variable now compared with Basis Weight
                    # 'lag' seconds in the future.
                    x = transition[variable].iloc[:-lag]

                    y = (
                        transition["basis_weight"]
                        .iloc[lag:]
                    )

                x = np.asarray(x)
                y = np.asarray(y)

                if len(x) > 0:

                    x_values.append(x)
                    y_values.append(y)

            x_all = np.concatenate(x_values)
            y_all = np.concatenate(y_values)

            correlation = np.corrcoef(
                x_all,
                y_all
            )[0, 1]

            results.append({
                "process_variable": variable,
                "lag_seconds": lag,
                "correlation_with_future_bw": correlation,
                "absolute_correlation": abs(correlation)
            })

    results_df = pd.DataFrame(results)

    return results_df


# ---------------------------------------------------------
# Select strongest relationship for every variable
# ---------------------------------------------------------

def find_best_relationships(results_df):

    best_rows = []

    for variable in PROCESS_VARIABLES:

        subset = results_df[
            results_df["process_variable"]
            == variable
        ]

        best = subset.loc[
            subset[
                "absolute_correlation"
            ].idxmax()
        ]

        best_rows.append(best)

    best_df = pd.DataFrame(best_rows)

    best_df = best_df.sort_values(
        "absolute_correlation",
        ascending=False
    )

    return best_df


# ---------------------------------------------------------
# Relationship strength classification
# ---------------------------------------------------------

def classify_strength(value):

    value = abs(value)

    if value >= 0.80:
        return "Very Strong"

    elif value >= 0.60:
        return "Strong"

    elif value >= 0.40:
        return "Moderate"

    elif value >= 0.20:
        return "Weak"

    else:
        return "Very Weak"


# ---------------------------------------------------------
# Generate human-readable explanation
# ---------------------------------------------------------

def generate_explanation(row):

    variable = (
        row["process_variable"]
        .replace("_", " ")
        .title()
    )

    correlation = row[
        "correlation_with_future_bw"
    ]

    lag = int(row["lag_seconds"])

    direction = (
        "increases"
        if correlation > 0
        else "decreases"
    )

    if lag == 0:

        return (
            f"Higher {variable} is associated with "
            f"Basis Weight that {direction} at the "
            f"same time."
        )

    return (
        f"Changes in {variable} show their strongest "
        f"relationship with Basis Weight approximately "
        f"{lag} seconds later. Higher {variable} is "
        f"associated with Basis Weight that {direction}."
    )


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    df = load_data()

    calculate_standard_correlations(df)

    lag_results = (
        calculate_lagged_correlations(df)
    )

    best_relationships = (
        find_best_relationships(
            lag_results
        )
    )

    best_relationships["strength"] = (
        best_relationships[
            "correlation_with_future_bw"
        ].apply(classify_strength)
    )

    best_relationships["explanation"] = (
        best_relationships.apply(
            generate_explanation,
            axis=1
        )
    )

    os.makedirs("results", exist_ok=True)

    best_relationships.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 65)
    print("GRADEGUARD AI - DISCOVERED PROCESS RELATIONSHIPS")
    print("=" * 65)

    for _, row in best_relationships.iterrows():

        variable = (
            row["process_variable"]
            .replace("_", " ")
            .title()
        )

        print(f"\n{variable}")

        print(
            f"Best lag     : "
            f"{int(row['lag_seconds'])} seconds"
        )

        print(
            f"Correlation  : "
            f"{row['correlation_with_future_bw']:+.4f}"
        )

        print(
            f"Strength     : {row['strength']}"
        )

        print(
            f"Insight      : {row['explanation']}"
        )

    print("\n" + "=" * 65)

    print(
        f"\nDiscovered relationships saved to:\n"
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()