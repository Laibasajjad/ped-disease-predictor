"""Reusable training utilities for the AIC-301 pediatric ML project."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedGroupKFold, RandomizedSearchCV


def build_candidate_models(random_state=42):
    """Return the three classical CPU models used in the project."""
    return {
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=200, class_weight="balanced", random_state=random_state))
        ]),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=50, max_features="sqrt", max_depth=25,
            min_samples_leaf=2, class_weight="balanced_subsample",
            random_state=random_state, n_jobs=1
        )
    }


def grouped_cv(random_state=42, n_splits=5):
    """Construct reproducible stratified folds grouped by patient profile."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def tune_grouped_model(estimator, parameter_distributions, X, y, groups,
                       n_iter=5, random_state=42):
    """Tune one estimator with macro-F1 and grouped stratified cross-validation."""
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=parameter_distributions,
        n_iter=n_iter,
        scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
        refit="macro_f1",
        cv=grouped_cv(random_state=random_state),
        random_state=random_state,
        n_jobs=1,
        error_score="raise"
    )
    search.fit(X, y, groups=groups)
    return search
