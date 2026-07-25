import os
import numpy as np
import pandas as pd


# ---------------------------------------------------------
# GradeGuard AI
# Synthetic Paper Machine Grade Transition Data Generator
# ---------------------------------------------------------

np.random.seed(42)

N_TRANSITIONS = 300
SECONDS_PER_TRANSITION = 300


GRADES = {
    "G60": {
        "basis_weight": 60.0,
        "stock_flow": 310.0,
        "filler_flow": 38.0,
        "steam_pressure": 4.0,
        "machine_speed": 820.0,
        "moisture": 5.2,
        "ash": 8.0,
        "caliper": 78.0,
    },

    "G70": {
        "basis_weight": 70.0,
        "stock_flow": 350.0,
        "filler_flow": 42.0,
        "steam_pressure": 4.3,
        "machine_speed": 780.0,
        "moisture": 5.0,
        "ash": 8.8,
        "caliper": 88.0,
    },

    "G80": {
        "basis_weight": 80.0,
        "stock_flow": 400.0,
        "filler_flow": 47.0,
        "steam_pressure": 4.6,
        "machine_speed": 740.0,
        "moisture": 4.8,
        "ash": 9.5,
        "caliper": 100.0,
    },

    "G90": {
        "basis_weight": 90.0,
        "stock_flow": 450.0,
        "filler_flow": 52.0,
        "steam_pressure": 4.9,
        "machine_speed": 700.0,
        "moisture": 4.6,
        "ash": 10.2,
        "caliper": 112.0,
    },
}


def smooth_transition(start, target, time_constant, noise, n):
    """
    Simulates gradual response of an industrial process.
    """

    values = np.zeros(n)
    values[0] = start

    for t in range(1, n):

        response = (target - values[t - 1]) / time_constant

        values[t] = (
            values[t - 1]
            + response
            + np.random.normal(0, noise)
        )

    return values


def generate_transition(transition_id):

    grade_from, grade_to = np.random.choice(
        list(GRADES.keys()),
        size=2,
        replace=False
    )

    old = GRADES[grade_from]
    new = GRADES[grade_to]

    n = SECONDS_PER_TRANSITION

    # Approximately 35% of transitions intentionally contain
    # process disturbances / poor tuning.
    unstable = np.random.random() < 0.35

    stock_target = new["stock_flow"]
    filler_target = new["filler_flow"]
    steam_target = new["steam_pressure"]
    speed_target = new["machine_speed"]

    if unstable:

        stock_target *= np.random.uniform(0.95, 1.07)
        filler_target *= np.random.uniform(0.94, 1.06)
        steam_target *= np.random.uniform(0.96, 1.05)
        speed_target *= np.random.uniform(0.96, 1.04)

    stock_flow = smooth_transition(
        old["stock_flow"],
        stock_target,
        np.random.uniform(25, 45),
        1.2,
        n
    )

    filler_flow = smooth_transition(
        old["filler_flow"],
        filler_target,
        np.random.uniform(30, 55),
        0.25,
        n
    )

    steam_pressure = smooth_transition(
        old["steam_pressure"],
        steam_target,
        np.random.uniform(35, 60),
        0.025,
        n
    )

    machine_speed = smooth_transition(
        old["machine_speed"],
        speed_target,
        np.random.uniform(30, 50),
        1.5,
        n
    )

    # -------------------------------
    # Basis Weight Dynamics
    # -------------------------------

    basis_weight = np.zeros(n)
    basis_weight[0] = old["basis_weight"]

    stock_reference = new["stock_flow"]
    speed_reference = new["machine_speed"]
    filler_reference = new["filler_flow"]

    for t in range(1, n):

        # Delayed process response
        lag = max(0, t - 8)

        stock_effect = (
            (stock_flow[lag] - stock_reference)
            / stock_reference
        ) * 22

        speed_effect = -(
            (machine_speed[lag] - speed_reference)
            / speed_reference
        ) * 16

        filler_effect = (
            (filler_flow[lag] - filler_reference)
            / filler_reference
        ) * 5

        target_effect = (
            new["basis_weight"] - basis_weight[t - 1]
        ) / 30

        disturbance = 0

        if unstable and 60 < t < 150:
            disturbance = np.sin(t / 15) * 0.08

        basis_weight[t] = (
            basis_weight[t - 1]
            + target_effect
            + stock_effect * 0.05
            + speed_effect * 0.04
            + filler_effect * 0.03
            + disturbance
            + np.random.normal(0, 0.08)
        )

    # Other quality variables

    moisture = smooth_transition(
        old["moisture"],
        new["moisture"],
        45,
        0.03,
        n
    )

    ash = smooth_transition(
        old["ash"],
        new["ash"],
        50,
        0.04,
        n
    )

    caliper = (
        basis_weight * 1.20
        + np.random.normal(0, 0.7, n)
    )

    setpoint = new["basis_weight"]

    lower_limit = setpoint * 0.975
    upper_limit = setpoint * 1.025

    off_spec = (
        (basis_weight < lower_limit)
        | (basis_weight > upper_limit)
    ).astype(int)

    timestamps = pd.date_range(
        start="2026-01-01",
        periods=n,
        freq="s"
    )

    df = pd.DataFrame({
        "transition_id": transition_id,
        "timestamp": timestamps,
        "seconds": np.arange(n),

        "grade_from": grade_from,
        "grade_to": grade_to,

        "basis_weight": basis_weight,
        "basis_weight_setpoint": setpoint,

        "lower_spec_limit": lower_limit,
        "upper_spec_limit": upper_limit,

        "stock_flow": stock_flow,
        "filler_flow": filler_flow,
        "steam_pressure": steam_pressure,
        "machine_speed": machine_speed,

        "moisture": moisture,
        "ash": ash,
        "caliper": caliper,

        "unstable_transition": int(unstable),
        "off_spec": off_spec
    })

    return df


def main():

    print("Generating GradeGuard AI dataset...")

    transitions = []

    for i in range(N_TRANSITIONS):

        transition = generate_transition(i + 1)

        transitions.append(transition)

    dataset = pd.concat(
        transitions,
        ignore_index=True
    )

    os.makedirs("data", exist_ok=True)

    output_path = "data/grade_transitions.csv"

    dataset.to_csv(
        output_path,
        index=False
    )

    print("\nDataset generated successfully!")
    print(f"Transitions : {N_TRANSITIONS}")
    print(f"Rows        : {len(dataset):,}")
    print(f"Columns     : {len(dataset.columns)}")
    print(f"Off-spec %  : {dataset['off_spec'].mean() * 100:.2f}%")
    print(f"\nSaved to: {output_path}")

    print("\nSample:")
    print(dataset.head())


if __name__ == "__main__":
    main()