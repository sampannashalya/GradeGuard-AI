import os
import joblib
import pandas as pd


# ---------------------------------------------------------
# GradeGuard AI
# XGBoost Explainability Engine
# ---------------------------------------------------------

MODEL_PATH = "models/basis_weight_60s_model.pkl"

FEATURE_OUTPUT = "results/feature_importance.csv"
PROCESS_OUTPUT = "results/process_importance.csv"


def load_model():

    print("Loading GradeGuard forecasting model...")

    package = joblib.load(MODEL_PATH)

    model = package["model"]
    features = package["features"]

    print("Model loaded successfully.")
    print(f"Features: {len(features)}")

    return model, features


def calculate_feature_importance(model, features):

    print("\nCalculating XGBoost feature importance...")

    importance = model.feature_importances_

    importance_df = pd.DataFrame({
        "feature": features,
        "importance": importance
    })

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)

    total = importance_df["importance"].sum()

    importance_df["importance_percent"] = (
        importance_df["importance"]
        / total
        * 100
    )

    return importance_df


def aggregate_process_variables(importance_df):

    groups = {
        "Basis Weight": [
            "basis_weight",
            "bw_deviation"
        ],

        "Stock Flow": [
            "stock_flow"
        ],

        "Filler Flow": [
            "filler_flow"
        ],

        "Steam Pressure": [
            "steam_pressure"
        ],

        "Machine Speed": [
            "machine_speed"
        ],

        "Moisture": [
            "moisture"
        ],

        "Ash": [
            "ash"
        ],

        "Caliper": [
            "caliper"
        ]
    }

    rows = []

    used_features = set()

    for label, keywords in groups.items():

        contribution = 0

        for _, row in importance_df.iterrows():

            feature = row["feature"]

            # Prevent a feature from being counted twice.
            if feature in used_features:
                continue

            if any(
                keyword in feature
                for keyword in keywords
            ):

                contribution += row["importance"]

                used_features.add(feature)

        rows.append({
            "process_variable": label,
            "importance": contribution
        })

    result = pd.DataFrame(rows)

    total = result["importance"].sum()

    if total > 0:

        result["contribution_percent"] = (
            result["importance"]
            / total
            * 100
        )

    else:

        result["contribution_percent"] = 0

    result = result.sort_values(
        "contribution_percent",
        ascending=False
    ).reset_index(drop=True)

    return result


def print_feature_results(importance_df):

    print("\n" + "=" * 70)

    print(
        "GRADEGUARD AI - MODEL FEATURE IMPORTANCE"
    )

    print("=" * 70)

    for index, row in (
        importance_df.head(15).iterrows()
    ):

        print(
            f"{index + 1:>2}. "
            f"{row['feature']:<32}"
            f"{row['importance_percent']:>7.2f}%"
        )

    print("=" * 70)


def print_process_results(process_df):

    print("\nOperator-Level Process Contributions")

    print("=" * 50)

    for _, row in process_df.iterrows():

        print(
            f"{row['process_variable']:<20}"
            f"{row['contribution_percent']:>7.2f}%"
        )

    print("=" * 50)


def main():

    model, features = load_model()

    importance_df = (
        calculate_feature_importance(
            model,
            features
        )
    )

    process_df = (
        aggregate_process_variables(
            importance_df
        )
    )

    os.makedirs(
        "results",
        exist_ok=True
    )

    importance_df.to_csv(
        FEATURE_OUTPUT,
        index=False
    )

    process_df.to_csv(
        PROCESS_OUTPUT,
        index=False
    )

    print_feature_results(
        importance_df
    )

    print_process_results(
        process_df
    )

    print("\nSaved:")

    print(
        f"  {FEATURE_OUTPUT}"
    )

    print(
        f"  {PROCESS_OUTPUT}"
    )


if __name__ == "__main__":
    main()