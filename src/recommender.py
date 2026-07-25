import os
import joblib
import numpy as np
import pandas as pd


# ---------------------------------------------------------
# GradeGuard AI
# Constrained Setpoint Recommendation Engine
# ---------------------------------------------------------

DATA_PATH = "data/grade_transitions.csv"
MODEL_PATH = "models/basis_weight_60s_model.pkl"

OUTPUT_PATH = "results/recommendations.csv"

FORECAST_HORIZON = 60


# ---------------------------------------------------------
# Maximum adjustment allowed from current operating point.
#
# These are PROTOTYPE constraints for synthetic data.
# They are NOT Honeywell operating limits.
# Real deployment would load limits from recipe/QCS/DCS.
# ---------------------------------------------------------

ADJUSTMENT_LIMITS = {

    "stock_flow": 0.05,        # ±5%
    "filler_flow": 0.05,       # ±5%
    "steam_pressure": 0.04,    # ±4%
    "machine_speed": 0.04,     # ±4%

}


def load_resources():

    print("Loading GradeGuard resources...")

    df = pd.read_csv(DATA_PATH)

    package = joblib.load(MODEL_PATH)

    model = package["model"]
    features = package["features"]

    print(f"Dataset rows : {len(df):,}")
    print(f"Model features: {len(features)}")

    return df, model, features


# ---------------------------------------------------------
# Create exactly the same features used during training.
# ---------------------------------------------------------

def create_features(df):

    df = df.copy()

    df["future_basis_weight"] = (
        df.groupby("transition_id")["basis_weight"]
        .shift(-FORECAST_HORIZON)
    )

    df["target_deviation_60s"] = (
        df["future_basis_weight"]
        - df["basis_weight_setpoint"]
    )

    df["bw_deviation"] = (
        df["basis_weight"]
        - df["basis_weight_setpoint"]
    )

    df["bw_deviation_pct"] = (
        df["bw_deviation"]
        / df["basis_weight_setpoint"]
        * 100
    )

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

    return df


# ---------------------------------------------------------
# Predict future Basis Weight from one process state.
# ---------------------------------------------------------

def predict_future_bw(
    row,
    model,
    features,
):

    X = pd.DataFrame(
        [row[features].to_dict()]
    )

    predicted_deviation = float(
        model.predict(X)[0]
    )

    setpoint = float(
        row["basis_weight_setpoint"]
    )

    predicted_bw = (
        setpoint
        + predicted_deviation
    )

    return (
        predicted_bw,
        predicted_deviation,
    )


# ---------------------------------------------------------
# Determine risk state.
# ---------------------------------------------------------

def get_risk_status(
    predicted_bw,
    setpoint,
):

    lower = setpoint * 0.975
    upper = setpoint * 1.025

    if predicted_bw < lower:

        return "LOW_OFF_SPEC"

    elif predicted_bw > upper:

        return "HIGH_OFF_SPEC"

    return "SAFE"


# ---------------------------------------------------------
# Candidate adjustment values.
#
# Rather than unrestricted optimization, we search a
# constrained industrial-style adjustment grid.
# ---------------------------------------------------------

def adjustment_grid():

    return [
        -1.00,
        -0.75,
        -0.50,
        -0.25,
        0.00,
        0.25,
        0.50,
        0.75,
        1.00,
    ]


# ---------------------------------------------------------
# Modify current process state.
# ---------------------------------------------------------

def create_candidate(
    original_row,
    stock_factor,
    filler_factor,
    steam_factor,
    speed_factor,
):

    candidate = original_row.copy()

    adjustments = {

        "stock_flow":
            stock_factor
            * ADJUSTMENT_LIMITS["stock_flow"],

        "filler_flow":
            filler_factor
            * ADJUSTMENT_LIMITS["filler_flow"],

        "steam_pressure":
            steam_factor
            * ADJUSTMENT_LIMITS["steam_pressure"],

        "machine_speed":
            speed_factor
            * ADJUSTMENT_LIMITS["machine_speed"],

    }

    for variable, percent_change in adjustments.items():

        candidate[variable] = (
            original_row[variable]
            * (1 + percent_change)
        )

    # -----------------------------------------------------
    # Recalculate features affected by current setpoints.
    # Historical lag values remain unchanged because they
    # describe what already happened.
    # -----------------------------------------------------

    setpoint = candidate[
        "basis_weight_setpoint"
    ]

    candidate["stock_flow_per_bw"] = (
        candidate["stock_flow"]
        / setpoint
    )

    candidate["filler_flow_per_bw"] = (
        candidate["filler_flow"]
        / setpoint
    )

    candidate["speed_per_bw"] = (
        candidate["machine_speed"]
        / setpoint
    )

    # Current change features need recalculation against
    # their historical values.

    candidate["stock_flow_change_10s"] = (
        candidate["stock_flow"]
        - candidate["stock_flow_lag_10"]
        if "stock_flow_lag_10" in candidate.index
        else candidate["stock_flow_change_10s"]
    )

    candidate["filler_flow_change_10s"] = (
        candidate["filler_flow"]
        - candidate["filler_flow_lag_10"]
        if "filler_flow_lag_10" in candidate.index
        else candidate["filler_flow_change_10s"]
    )

    return candidate


# ---------------------------------------------------------
# Cost function
#
# We want:
# 1. Predicted BW close to target.
# 2. Minimum unnecessary process adjustment.
# ---------------------------------------------------------

def calculate_score(
    predicted_bw,
    setpoint,
    factors,
):

    deviation = abs(
        predicted_bw - setpoint
    )

    normalized_deviation = (
        deviation / setpoint
    )

    adjustment_penalty = (
        sum(abs(x) for x in factors)
        / len(factors)
    )

    # Basis Weight safety is more important than avoiding
    # small adjustments.

    score = (
        normalized_deviation * 10
        + adjustment_penalty * 0.015
    )

    return score


# ---------------------------------------------------------
# Search safe recommendations.
# ---------------------------------------------------------

def find_best_recommendation(
    row,
    model,
    features,
):

    original_bw, original_deviation = (
        predict_future_bw(
            row,
            model,
            features,
        )
    )

    setpoint = float(
        row["basis_weight_setpoint"]
    )

    original_risk = get_risk_status(
        original_bw,
        setpoint,
    )

    best = None

    grid = adjustment_grid()

    # -----------------------------------------------------
    # Search combinations.
    #
    # 9^4 = 6,561 candidates per event.
    # This is manageable for a prototype.
    # -----------------------------------------------------

    for stock_factor in grid:

        for filler_factor in grid:

            for steam_factor in grid:

                for speed_factor in grid:

                    factors = (
                        stock_factor,
                        filler_factor,
                        steam_factor,
                        speed_factor,
                    )

                    candidate = create_candidate(
                        row,
                        stock_factor,
                        filler_factor,
                        steam_factor,
                        speed_factor,
                    )

                    predicted_bw, deviation = (
                        predict_future_bw(
                            candidate,
                            model,
                            features,
                        )
                    )

                    risk = get_risk_status(
                        predicted_bw,
                        setpoint,
                    )

                    score = calculate_score(
                        predicted_bw,
                        setpoint,
                        factors,
                    )

                    # Strongly prefer candidates that
                    # return process to specification.

                    if risk != "SAFE":

                        score += 1.0

                    if (
                        best is None
                        or score < best["score"]
                    ):

                        best = {

                            "candidate": candidate,

                            "predicted_bw":
                                predicted_bw,

                            "predicted_deviation":
                                deviation,

                            "risk":
                                risk,

                            "score":
                                score,

                            "factors":
                                factors,
                        }

    return {
        "original_predicted_bw":
            original_bw,

        "original_deviation":
            original_deviation,

        "original_risk":
            original_risk,

        "best":
            best,
    }


# ---------------------------------------------------------
# Find interesting test examples.
# ---------------------------------------------------------

def find_off_spec_cases(
    df,
    model,
    features,
    max_cases=5,
):

    cases = []

    # Need complete lag history and future observations.

    usable = df[
        (df["seconds"] >= 30)
        & (
            df["seconds"]
            < 300 - FORECAST_HORIZON
        )
    ].copy()

    required = features

    usable = usable.dropna(
        subset=required
    )

    # Prefer later transition states rather than the first
    # few seconds of a grade change.

    usable = usable[
        usable["seconds"] >= 60
    ]

    # Sample to avoid checking every row.

    sample_size = min(
        5000,
        len(usable),
    )

    sampled = usable.sample(
        n=sample_size,
        random_state=42,
    )

    for _, row in sampled.iterrows():

        predicted_bw, _ = (
            predict_future_bw(
                row,
                model,
                features,
            )
        )

        risk = get_risk_status(
            predicted_bw,
            row["basis_weight_setpoint"],
        )

        if risk != "SAFE":

            cases.append(row)

        if len(cases) >= max_cases:

            break

    return cases


# ---------------------------------------------------------
# Human-readable recommendation.
# ---------------------------------------------------------

def print_recommendation(
    row,
    result,
    case_number,
):

    best = result["best"]

    candidate = best["candidate"]

    setpoint = float(
        row["basis_weight_setpoint"]
    )

    lower = setpoint * 0.975
    upper = setpoint * 1.025

    print("\n" + "=" * 72)

    print(
        f"GRADEGUARD RECOMMENDATION #{case_number}"
    )

    print("=" * 72)

    print(
        f"Transition        : "
        f"{row['grade_from']} -> {row['grade_to']}"
    )

    print(
        f"Transition second : "
        f"{int(row['seconds'])}"
    )

    print(
        f"Target BW         : "
        f"{setpoint:.2f} gsm"
    )

    print(
        f"Safe range        : "
        f"{lower:.2f} - {upper:.2f} gsm"
    )

    print(
        f"Current BW        : "
        f"{row['basis_weight']:.2f} gsm"
    )

    print(
        f"Predicted BW +60s : "
        f"{result['original_predicted_bw']:.2f} gsm"
    )

    print(
        f"Initial risk      : "
        f"{result['original_risk']}"
    )

    print("\nRecommended setpoint adjustments:")

    variables = [
        ("Stock Flow", "stock_flow"),
        ("Filler Flow", "filler_flow"),
        ("Steam Pressure", "steam_pressure"),
        ("Machine Speed", "machine_speed"),
    ]

    for label, variable in variables:

        old = float(row[variable])
        new = float(candidate[variable])

        percent = (
            (new - old)
            / old
            * 100
        )

        print(
            f"{label:<18}: "
            f"{old:>8.2f} -> "
            f"{new:>8.2f} "
            f"({percent:+.2f}%)"
        )

    print("\nPredicted result:")

    print(
        f"Before action : "
        f"{result['original_predicted_bw']:.2f} gsm"
    )

    print(
        f"After action  : "
        f"{best['predicted_bw']:.2f} gsm"
    )

    print(
        f"Risk after    : "
        f"{best['risk']}"
    )

    improvement = (
        abs(
            result["original_predicted_bw"]
            - setpoint
        )
        - abs(
            best["predicted_bw"]
            - setpoint
        )
    )

    print(
        f"Deviation reduction: "
        f"{improvement:.2f} gsm"
    )

    print(
        "\nSource: GradeGuard 60-second forecast "
        "+ synthetic prototype operating constraints"
    )

    print(
        "Operator action: [ACCEPT] [REJECT]"
    )


# ---------------------------------------------------------
# Save recommendations.
# ---------------------------------------------------------

def save_recommendations(
    cases,
    results,
):

    rows = []

    for row, result in zip(
        cases,
        results,
    ):

        best = result["best"]
        candidate = best["candidate"]

        setpoint = float(
            row["basis_weight_setpoint"]
        )

        rows.append({

            "transition_id":
                int(row["transition_id"]),

            "seconds":
                int(row["seconds"]),

            "grade_from":
                row["grade_from"],

            "grade_to":
                row["grade_to"],

            "target_bw":
                setpoint,

            "current_bw":
                row["basis_weight"],

            "predicted_bw_before":
                result[
                    "original_predicted_bw"
                ],

            "risk_before":
                result[
                    "original_risk"
                ],

            "stock_flow_before":
                row["stock_flow"],

            "stock_flow_recommended":
                candidate["stock_flow"],

            "filler_flow_before":
                row["filler_flow"],

            "filler_flow_recommended":
                candidate["filler_flow"],

            "steam_pressure_before":
                row["steam_pressure"],

            "steam_pressure_recommended":
                candidate["steam_pressure"],

            "machine_speed_before":
                row["machine_speed"],

            "machine_speed_recommended":
                candidate["machine_speed"],

            "predicted_bw_after":
                best["predicted_bw"],

            "risk_after":
                best["risk"],

            "deviation_before":
                abs(
                    result[
                        "original_predicted_bw"
                    ]
                    - setpoint
                ),

            "deviation_after":
                abs(
                    best["predicted_bw"]
                    - setpoint
                ),

            "recommendation_source":
                (
                    "GradeGuard forecast + "
                    "prototype operating constraints"
                ),
        })

    output = pd.DataFrame(rows)

    os.makedirs(
        "results",
        exist_ok=True,
    )

    output.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    return output


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    df, model, features = (
        load_resources()
    )

    print("\nCreating process features...")

    df = create_features(df)

    print(
        "Searching for predicted "
        "off-spec scenarios..."
    )

    cases = find_off_spec_cases(
        df,
        model,
        features,
        max_cases=5,
    )

    if not cases:

        print(
            "\nNo predicted off-spec "
            "cases were found."
        )

        return

    print(
        f"Found {len(cases)} candidate "
        f"off-spec scenarios."
    )

    results = []

    for i, row in enumerate(
        cases,
        start=1,
    ):

        print(
            f"\nOptimizing recommendation "
            f"{i}/{len(cases)}..."
        )

        result = (
            find_best_recommendation(
                row,
                model,
                features,
            )
        )

        results.append(result)

        print_recommendation(
            row,
            result,
            i,
        )

    output = save_recommendations(
        cases,
        results,
    )

    safe_after = (
        output["risk_after"]
        == "SAFE"
    ).sum()

    print("\n" + "=" * 72)

    print("RECOMMENDATION SUMMARY")

    print("=" * 72)

    print(
        f"Cases analyzed       : "
        f"{len(output)}"
    )

    print(
        f"Returned to safe zone: "
        f"{safe_after}/{len(output)}"
    )

    print(
        f"Average deviation before: "
        f"{output['deviation_before'].mean():.3f} gsm"
    )

    print(
        f"Average deviation after : "
        f"{output['deviation_after'].mean():.3f} gsm"
    )

    print(
        f"\nRecommendations saved to:\n"
        f"{OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()