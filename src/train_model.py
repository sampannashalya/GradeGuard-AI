import os
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ---------------------------------------------------------
# GradeGuard AI
# 60-Second Basis Weight DEVIATION Forecasting Model
#
# Instead of predicting absolute future Basis Weight,
# the model predicts:
#
# Future BW deviation = Future BW - BW Setpoint
#
# This forces the model to learn transition dynamics,
# overshoot and undershoot behaviour.
# ---------------------------------------------------------

DATA_PATH = "data/grade_transitions.csv"
MODEL_PATH = "models/basis_weight_60s_model.pkl"
RESULT_PATH = "results/model_metrics.csv"
PREDICTION_PATH = "results/test_predictions.csv"

FORECAST_HORIZON = 60


def load_data():
    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    print(f"Rows loaded : {len(df):,}")
    print(
        f"Transitions: "
        f"{df['transition_id'].nunique()}"
    )

    return df


def create_features(df):
    print("\nCreating forecasting features...")

    df = df.copy()

    # -----------------------------------------------------
    # FUTURE TARGET
    # -----------------------------------------------------

    df["future_basis_weight"] = (
        df.groupby("transition_id")["basis_weight"]
        .shift(-FORECAST_HORIZON)
    )

    # Main ML target:
    # deviation from desired Basis Weight 60 seconds later.

    df["target_deviation_60s"] = (
        df["future_basis_weight"]
        - df["basis_weight_setpoint"]
    )

    # -----------------------------------------------------
    # CURRENT PROCESS STATE
    # -----------------------------------------------------

    df["bw_deviation"] = (
        df["basis_weight"]
        - df["basis_weight_setpoint"]
    )

    df["bw_deviation_pct"] = (
        df["bw_deviation"]
        / df["basis_weight_setpoint"]
        * 100
    )

    # Normalized process variables help the model compare
    # behaviour across different paper grades.

    df["stock_flow_per_bw"] = (
        df["stock_flow"]
        / df["basis_weight_setpoint"]
    )

    df["filler_flow_per_bw"] = (
        df["filler_flow"]
        / df["basis_weight_setpoint"]
    )

    df["speed_per_bw"] = (
        df["machine_speed"]
        / df["basis_weight_setpoint"]
    )

    # -----------------------------------------------------
    # LAG FEATURES
    # -----------------------------------------------------

    lag_columns = [
        "basis_weight",
        "stock_flow",
        "filler_flow",
        "steam_pressure",
        "machine_speed",
        "moisture",
        "ash",
        "caliper",
    ]

    for column in lag_columns:
        for lag in [5, 15, 30]:

            df[f"{column}_lag_{lag}"] = (
                df.groupby("transition_id")[column]
                .shift(lag)
            )

    # -----------------------------------------------------
    # TREND / RATE-OF-CHANGE FEATURES
    # -----------------------------------------------------

    trend_columns = [
        "basis_weight",
        "stock_flow",
        "filler_flow",
        "steam_pressure",
        "machine_speed",
    ]

    for column in trend_columns:

        df[f"{column}_change_10s"] = (
            df[column]
            - df.groupby("transition_id")[column]
            .shift(10)
        )

        df[f"{column}_change_30s"] = (
            df[column]
            - df.groupby("transition_id")[column]
            .shift(30)
        )

    # -----------------------------------------------------
    # REMOVE INCOMPLETE ROWS
    # -----------------------------------------------------

    before = len(df)

    df = df.dropna().reset_index(drop=True)

    print(
        f"Rows before feature cleanup: {before:,}"
    )

    print(
        f"Rows available for ML:       {len(df):,}"
    )

    return df


def split_by_transition(df):
    """
    Split complete grade transitions rather than individual
    rows to prevent train/test leakage.
    """

    transition_ids = np.array(
        sorted(df["transition_id"].unique())
    )

    rng = np.random.default_rng(42)
    rng.shuffle(transition_ids)

    n = len(transition_ids)

    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    train_ids = transition_ids[:train_end]

    validation_ids = transition_ids[
        train_end:validation_end
    ]

    test_ids = transition_ids[
        validation_end:
    ]

    train = df[
        df["transition_id"].isin(train_ids)
    ].copy()

    validation = df[
        df["transition_id"].isin(validation_ids)
    ].copy()

    test = df[
        df["transition_id"].isin(test_ids)
    ].copy()

    print("\nTransition split:")

    print(
        f"Train      : {len(train_ids)} transitions"
    )

    print(
        f"Validation : "
        f"{len(validation_ids)} transitions"
    )

    print(
        f"Test       : {len(test_ids)} transitions"
    )

    return train, validation, test


def get_feature_columns():

    # IMPORTANT:
    # basis_weight_setpoint itself is intentionally NOT
    # included as a direct feature.

    base_features = [
        "seconds",
        "basis_weight",
        "stock_flow",
        "filler_flow",
        "steam_pressure",
        "machine_speed",
        "moisture",
        "ash",
        "caliper",

        "bw_deviation",
        "bw_deviation_pct",

        "stock_flow_per_bw",
        "filler_flow_per_bw",
        "speed_per_bw",
    ]

    lag_features = []

    for column in [
        "basis_weight",
        "stock_flow",
        "filler_flow",
        "steam_pressure",
        "machine_speed",
        "moisture",
        "ash",
        "caliper",
    ]:

        for lag in [5, 15, 30]:

            lag_features.append(
                f"{column}_lag_{lag}"
            )

    trend_features = []

    for column in [
        "basis_weight",
        "stock_flow",
        "filler_flow",
        "steam_pressure",
        "machine_speed",
    ]:

        for window in [10, 30]:

            trend_features.append(
                f"{column}_change_{window}s"
            )

    return (
        base_features
        + lag_features
        + trend_features
    )


def evaluate_regression(
    model,
    X,
    test,
    name,
):

    predicted_deviation = model.predict(X)

    actual_deviation = (
        test["target_deviation_60s"].values
    )

    # Reconstruct actual Basis Weight forecast.

    setpoint = (
        test["basis_weight_setpoint"].values
    )

    predicted_bw = (
        setpoint + predicted_deviation
    )

    actual_bw = (
        test["future_basis_weight"].values
    )

    deviation_mae = mean_absolute_error(
        actual_deviation,
        predicted_deviation,
    )

    bw_mae = mean_absolute_error(
        actual_bw,
        predicted_bw,
    )

    bw_rmse = np.sqrt(
        mean_squared_error(
            actual_bw,
            predicted_bw,
        )
    )

    bw_r2 = r2_score(
        actual_bw,
        predicted_bw,
    )

    print(f"\n{name} performance:")

    print(
        f"Deviation MAE : "
        f"{deviation_mae:.4f} gsm"
    )

    print(
        f"BW MAE        : {bw_mae:.4f} gsm"
    )

    print(
        f"BW RMSE       : {bw_rmse:.4f} gsm"
    )

    print(
        f"BW R²         : {bw_r2:.4f}"
    )

    return (
        predicted_deviation,
        predicted_bw,
        deviation_mae,
        bw_mae,
        bw_rmse,
        bw_r2,
    )


def evaluate_off_spec(
    test,
    predicted_bw,
):

    lower = (
        test["lower_spec_limit"].values
    )

    upper = (
        test["upper_spec_limit"].values
    )

    actual_bw = (
        test["future_basis_weight"].values
    )

    predicted_off_spec = (
        (predicted_bw < lower)
        | (predicted_bw > upper)
    ).astype(int)

    actual_off_spec = (
        (actual_bw < lower)
        | (actual_bw > upper)
    ).astype(int)

    tp = np.sum(
        (predicted_off_spec == 1)
        & (actual_off_spec == 1)
    )

    fp = np.sum(
        (predicted_off_spec == 1)
        & (actual_off_spec == 0)
    )

    fn = np.sum(
        (predicted_off_spec == 0)
        & (actual_off_spec == 1)
    )

    tn = np.sum(
        (predicted_off_spec == 0)
        & (actual_off_spec == 0)
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp)
        else 0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn)
        else 0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if (precision + recall)
        else 0
    )

    accuracy = (
        (tp + tn)
        / (tp + tn + fp + fn)
    )

    print(
        "\n60-second Off-Spec Early Warning:"
    )

    print(
        f"Accuracy  : {accuracy:.4f}"
    )

    print(
        f"Precision : {precision:.4f}"
    )

    print(
        f"Recall    : {recall:.4f}"
    )

    print(
        f"F1 Score  : {f1:.4f}"
    )

    print("\nConfusion Matrix:")

    print(f"TP: {tp}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TN: {tn}")

    return (
        accuracy,
        precision,
        recall,
        f1,
        predicted_off_spec,
        actual_off_spec,
    )


def main():

    df = load_data()

    df = create_features(df)

    train, validation, test = (
        split_by_transition(df)
    )

    features = get_feature_columns()

    X_train = train[features]

    y_train = (
        train["target_deviation_60s"]
    )

    X_validation = (
        validation[features]
    )

    y_validation = (
        validation["target_deviation_60s"]
    )

    X_test = test[features]

    print(
        f"\nNumber of ML features: "
        f"{len(features)}"
    )

    print(
        "\nTraining XGBoost deviation "
        "forecasting model..."
    )

    model = XGBRegressor(
        n_estimators=600,
        max_depth=6,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[
            (
                X_validation,
                y_validation,
            )
        ],
        verbose=False,
    )

    print("Training complete.")

    (
        predicted_deviation,
        predicted_bw,
        deviation_mae,
        bw_mae,
        bw_rmse,
        bw_r2,
    ) = evaluate_regression(
        model,
        X_test,
        test,
        "TEST",
    )

    (
        accuracy,
        precision,
        recall,
        f1,
        predicted_off_spec,
        actual_off_spec,
    ) = evaluate_off_spec(
        test,
        predicted_bw,
    )

    # -----------------------------------------------------
    # SAVE MODEL
    # -----------------------------------------------------

    os.makedirs(
        "models",
        exist_ok=True,
    )

    os.makedirs(
        "results",
        exist_ok=True,
    )

    model_package = {
        "model": model,
        "features": features,
        "forecast_horizon": FORECAST_HORIZON,
        "target_type": "future_deviation",
    }

    joblib.dump(
        model_package,
        MODEL_PATH,
    )

    print(
        f"\nModel saved to: {MODEL_PATH}"
    )

    # -----------------------------------------------------
    # SAVE METRICS
    # -----------------------------------------------------

    metrics = pd.DataFrame({
        "metric": [
            "Deviation_MAE_gsm",
            "BW_MAE_gsm",
            "BW_RMSE_gsm",
            "BW_R2",
            "OffSpec_Accuracy",
            "OffSpec_Precision",
            "OffSpec_Recall",
            "OffSpec_F1",
        ],

        "value": [
            deviation_mae,
            bw_mae,
            bw_rmse,
            bw_r2,
            accuracy,
            precision,
            recall,
            f1,
        ],
    })

    metrics.to_csv(
        RESULT_PATH,
        index=False,
    )

    # -----------------------------------------------------
    # SAVE TEST PREDICTIONS
    # -----------------------------------------------------

    prediction_results = pd.DataFrame({
        "transition_id":
            test["transition_id"].values,

        "seconds":
            test["seconds"].values,

        "setpoint":
            test[
                "basis_weight_setpoint"
            ].values,

        "current_bw":
            test["basis_weight"].values,

        "actual_bw_60s":
            test[
                "future_basis_weight"
            ].values,

        "predicted_bw_60s":
            predicted_bw,

        "actual_deviation_60s":
            test[
                "target_deviation_60s"
            ].values,

        "predicted_deviation_60s":
            predicted_deviation,

        "actual_off_spec":
            actual_off_spec,

        "predicted_off_spec":
            predicted_off_spec,
    })

    prediction_results.to_csv(
        PREDICTION_PATH,
        index=False,
    )

    print(
        f"Metrics saved to: "
        f"{RESULT_PATH}"
    )

    print(
        f"Predictions saved to: "
        f"{PREDICTION_PATH}"
    )


if __name__ == "__main__":
    main()