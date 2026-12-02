# System architecture and ML workflow

## Application architecture

```mermaid
flowchart TD
    A[User / Evaluator] --> B[Streamlit UI]
    B --> C[Dataset-derived validation]
    C --> D{Inputs in observed ranges and daily sum = 24?}
    D -->|No| E[Show validation warning; block prediction]
    D -->|Yes| F[Exact six-feature order]
    F --> G[Version-checked saved scikit-learn pipeline]
    G --> H[Low / Moderate / High dataset class]
    H --> I[Result and general non-medical suggestions]
    H --> J[History service]
    J --> K{MongoDB explicitly enabled?}
    K -->|No| L[Session-only history — default]
    K -->|Yes| M[(Optional MongoDB; 30-day TTL)]
```

## Machine-learning workflow

```mermaid
flowchart TD
    A[Supplied CSV: 2,000 rows, 8 columns] --> B[Validate columns, missing targets and labels]
    B --> C[Exclude Student_ID]
    C --> D[Six input features + Stress_Level target]
    D --> E[Stratified 80/20 split]
    E --> F[Five-fold stratified CV on training partition]
    F --> G[Compare Logistic Regression, Decision Tree, Random Forest]
    G --> H[Select by mean training CV macro-F1]
    H --> I[Evaluate all candidates on untouched holdout]
    I --> J[Save holdout metrics, classification report and confusion matrix]
    H --> K[Refit selected estimator on all supplied rows for demo]
    K --> L[Save model with Python, scikit-learn and Joblib metadata]
    L --> M[Streamlit prediction form]
```

## Data and model limitations

The CSV has the columns `Student_ID`, `Study_Hours_Per_Day`,
`Extracurricular_Hours_Per_Day`, `Sleep_Hours_Per_Day`,
`Social_Hours_Per_Day`, `Physical_Activity_Hours_Per_Day`, `GPA`, and
`Stress_Level`. The six numeric lifestyle/academic columns are model inputs;
`Student_ID` is excluded and `Stress_Level` is the target.

The supplied CSV does not describe how its target labels were assigned. Tree
models achieve very high scores on this file and the fitted Decision Tree is
mainly driven by study and sleep hours. This may reflect highly separable or
rule-derived labels, but the original label-generation rule cannot be
established from the supplied files. Scores are not evidence of clinical or
real-world validity. Independent data with documented labels would be needed
for external validation.

## Public academic demo privacy

Session-only history is the default. MongoDB persistence requires explicit
opt-in and is disabled in the supplied deployment configuration. This project
has no user authentication or multi-user authorization and must not be used to
store real students' personal or sensitive information.
