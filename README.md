# GradeGuard AI

### Explainable Predictive Intelligence for Paper Grade Transitions

GradeGuard AI is an AI-driven decision-support prototype developed for the Honeywell Campus Hackathon challenge **“AI-Powered Grade Change Intelligence for Paper Manufacturing.”**

The system predicts Basis Weight deviations during paper grade transitions, identifies process variables associated with future deviations, recommends corrective operating setpoints, explains its recommendations, and records operator feedback.

---

## Problem Statement

Paper grade changes are high-loss events because process variables such as stock flow, filler flow, steam pressure, machine speed, moisture, ash, and caliper interact dynamically during a transition.

GradeGuard AI addresses four key objectives:

1. Predict when Basis Weight may exceed the ±2.5% specification limit.
2. Recommend corrective process setpoints before the violation occurs.
3. Help reduce grade-transition stabilization time.
4. Provide explainable recommendations to operators.

---

## Important Data Disclosure

No process dataset was provided with the challenge material available to the team.

Therefore, GradeGuard AI uses a **synthetic paper-machine grade-transition dataset** created specifically for prototype development and validation.

The synthetic dataset contains:

- 300 grade transitions
- 90,000 time-series observations
- Multiple paper grades
- Basis Weight and target setpoints
- Stock Flow
- Filler Flow
- Steam Pressure
- Machine Speed
- Moisture
- Ash
- Caliper
- Stable and unstable transition scenarios

The synthetic data and resulting metrics are intended only to demonstrate the proposed architecture and workflow. They do **not** represent performance on a Honeywell production paper machine.

---

## Solution Architecture

```text
Synthetic / Historical Process Data
              |
              v
     Feature Engineering
              |
              v
   60-Second XGBoost Forecast
              |
       +------+------+
       |             |
       v             v
 Off-Spec Risk   Explainability
 Detection       & Correlations
       |             |
       +------+------+
              |
              v
      Setpoint Optimizer
              |
              v
     Recommended Actions
              |
              v
     Operator Dashboard
        /           \
     Accept         Reject
        \           /
         v         v
       Feedback History
```

---

## Key Capabilities

### 1. 60-Second Basis Weight Forecasting

The forecasting model estimates Basis Weight approximately 60 seconds into the future during a grade transition.

A transition is flagged when predicted Basis Weight exceeds:

```text
Target Basis Weight ± 2.5%
```

### 2. Process Relationship Discovery

GradeGuard analyzes both direct and lagged relationships between process variables and future Basis Weight.

Examples discovered in the prototype dataset include:

| Variable | Best Lag | Correlation |
|---|---:|---:|
| Stock Flow | 15 s | +0.986 |
| Machine Speed | 15 s | -0.956 |
| Filler Flow | 15 s | +0.956 |
| Steam Pressure | 10 s | +0.904 |
| Moisture | 10 s | -0.828 |

These correlations identify candidate relationships for process-engineer review and should not automatically be interpreted as physical causation.

### 3. Explainable AI

The XGBoost model's feature importance is aggregated into operator-level process variables.

Major model influences in the prototype include:

- Stock Flow — 49.30%
- Basis Weight — 35.34%
- Machine Speed — 4.76%
- Filler Flow — 3.03%
- Caliper — 2.46%
- Steam Pressure — 2.14%

### 4. Setpoint Recommendation

For predicted off-spec situations, GradeGuard searches bounded operating adjustments for variables including:

- Stock Flow
- Filler Flow
- Steam Pressure
- Machine Speed

The system compares the predicted Basis Weight before and after the proposed action and recommends adjustments that move the process closer to the target while respecting prototype operating constraints.

### 5. Human-in-the-Loop Control

Recommendations are advisory rather than automatically applied.

Operators can:

```text
ACCEPT recommendation
        OR
REJECT recommendation
```

The decision is stored in:

```text
results/operator_feedback.csv
```

This provides a feedback mechanism for evaluating recommendation quality and future model improvement.

---

## Prototype Results

### Forecasting Performance

| Metric | Result |
|---|---:|
| Basis Weight MAE | 0.431 gsm |
| Basis Weight RMSE | 0.549 gsm |
| R² | 0.9967 |
| Early-Warning Accuracy | 95.61% |
| Precision | 84.67% |
| Recall | 80.26% |
| F1 Score | 82.41% |

These results are measured only on the synthetic prototype validation dataset.

### Recommendation Evaluation

Five predicted off-spec scenarios were evaluated.

```text
Cases analyzed:                 5
Returned to safe zone:          4 / 5
Average deviation before:       2.418 gsm
Average deviation after:        0.974 gsm
```

This represents approximately a **59.7% reduction in predicted Basis Weight deviation** across the evaluated recommendation scenarios.

---

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Plotly
- Streamlit

---

## Project Structure

```text
GradeGuard-AI/
│
├── app.py
│
├── requirements.txt
├── README.md
│
├── data/
│   └── grade_transitions.csv
│
├── models/
│   └── basis_weight_60s_model.pkl
│
├── src/
│   ├── generate_data.py
│   ├── train_model.py
│   ├── correlation_engine.py
│   ├── explainability.py
│   └── recommender.py
│
└── results/
    ├── model_metrics.csv
    ├── test_predictions.csv
    ├── correlation_matrix.csv
    ├── discovered_correlations.csv
    ├── feature_importance.csv
    ├── process_importance.csv
    ├── recommendations.csv
    └── operator_feedback.csv
```

---

## Running the Prototype

Create and activate a Python virtual environment and install the dependencies.

```bash
python -m pip install -r requirements.txt
```

Generate the prototype dataset:

```bash
python src/generate_data.py
```

Train the forecasting model:

```bash
python src/train_model.py
```

Discover process relationships:

```bash
python src/correlation_engine.py
```

Generate model explanations:

```bash
python src/explainability.py
```

Generate setpoint recommendations:

```bash
python src/recommender.py
```

Start the GradeGuard dashboard:

```bash
python -m streamlit run app.py
```

---

## Production Integration Concept

In a production environment, the synthetic-data layer would be replaced with validated process information from sources such as:

```text
Honeywell QCS / DCS
        ↓
Historian + Recipe Data
        ↓
GradeGuard Intelligence Layer
        ↓
60-second Risk Forecast
        ↓
Explainable Setpoint Recommendation
        ↓
Operator Approval
```

Before production use, the models, operating constraints, safety limits, recommendations, and discovered relationships would require validation by qualified process and control engineers.

---

## Disclaimer

GradeGuard AI is a hackathon prototype and decision-support concept. It does not autonomously control industrial equipment. All recommendations require operator review and would require engineering validation before deployment in a real paper-manufacturing environment.