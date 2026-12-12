"""The 17 classifier families and their Optuna search spaces.

No class weighting and no resampling. Linear, distance, kernel, Bayes and neural-network families
are preceded by a StandardScaler; tree-based families are not (they are scale-invariant).
"""
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier)
from sklearn.neural_network import MLPClassifier


FAMILIES = ["logistic_l2", "logistic_l1", "elastic_net", "lda_shrinkage", "qda", "gaussian_nb", "knn",
            "svm_rbf", "svm_linear", "decision_tree", "random_forest", "extra_trees", "gradient_boosting",
            "hist_gradient_boosting", "adaboost", "bagged_trees", "mlp"]

SEARCH_SPACES = {
    "logistic_l2": {"C": "loguniform[1e-4, 1e2]", "fixed": "l1_ratio=0, solver=lbfgs, max_iter=10000"},
    "logistic_l1": {"C": "loguniform[1e-3, 1e2]", "fixed": "l1_ratio=1, solver=liblinear, max_iter=10000"},
    "elastic_net": {"C": "loguniform[1e-3, 1e2]", "l1_ratio": "uniform[0.05, 0.95]", "fixed": "solver=saga, max_iter=20000"},
    "lda_shrinkage": {"shrinkage": "uniform[0, 1]", "fixed": "solver=lsqr"},
    "qda": {"reg_param": "uniform[0, 1]"},
    "gaussian_nb": {"var_smoothing": "loguniform[1e-12, 1]"},
    "knn": {"n_neighbors": "int[1, 30]", "weights": "{uniform, distance}", "p": "{1, 2}"},
    "svm_rbf": {"C": "loguniform[1e-3, 1e3]", "gamma": "loguniform[1e-4, 10]", "fixed": "probability=True"},
    "svm_linear": {"C": "loguniform[1e-4, 1e2]", "fixed": "kernel=linear, probability=True"},
    "decision_tree": {"max_depth": "int[1, 10]", "min_samples_leaf": "int[1, 20]", "criterion": "{gini, entropy}",
                      "max_features": "{sqrt, log2, None}"},
    "random_forest": {"n_estimators": "int[100, 500] step 50", "max_depth": "int[2, 12] or None",
                      "min_samples_leaf": "int[1, 10]", "max_features": "{sqrt, log2, 0.5}"},
    "extra_trees": {"n_estimators": "int[100, 500] step 50", "max_depth": "int[2, 12] or None",
                    "min_samples_leaf": "int[1, 10]", "max_features": "{sqrt, log2, 0.5}"},
    "gradient_boosting": {"n_estimators": "int[50, 500] step 50", "learning_rate": "loguniform[1e-3, 0.3]",
                          "max_depth": "int[1, 5]", "subsample": "uniform[0.5, 1]", "min_samples_leaf": "int[1, 10]"},
    "hist_gradient_boosting": {"max_iter": "int[50, 500] step 50", "learning_rate": "loguniform[1e-3, 0.3]",
                               "max_depth": "int[2, 8]", "max_leaf_nodes": "int[4, 31]", "min_samples_leaf": "int[5, 30]",
                               "l2_regularization": "loguniform[1e-6, 1]", "fixed": "early_stopping=False"},
    "adaboost": {"n_estimators": "int[50, 500] step 50", "learning_rate": "loguniform[1e-3, 1]", "base_max_depth": "int[1, 3]"},
    "bagged_trees": {"n_estimators": "int[10, 300] step 10", "max_samples": "uniform[0.5, 1]", "max_features": "uniform[0.5, 1]",
                     "base_max_depth": "int[1, 10] or None"},
    "mlp": {"n_layers": "{1, 2}", "units_l1": "int[8, 128] log", "units_l2": "int[8, 128] log", "activation": "{relu, tanh}",
            "alpha": "loguniform[1e-5, 1]", "learning_rate_init": "loguniform[1e-4, 1e-2]", "fixed": "solver=adam, max_iter=2000"},
}


def _scaled(estimator):
    return make_pipeline(StandardScaler(), estimator)


def build(fam: str, p: dict, seed: int = 42):
    """Estimator of family `fam` with hyperparameters `p`; `seed` is the random_state of stochastic estimators."""
    if fam == "logistic_l2":
        return _scaled(LogisticRegression(C=p["C"], l1_ratio=0.0, solver="lbfgs", max_iter=10000))
    if fam == "logistic_l1":
        return _scaled(LogisticRegression(C=p["C"], l1_ratio=1.0, solver="liblinear", max_iter=10000, random_state=seed))
    if fam == "elastic_net":
        return _scaled(LogisticRegression(C=p["C"], l1_ratio=p["l1_ratio"], solver="saga", max_iter=20000, random_state=seed))
    if fam == "lda_shrinkage":
        return _scaled(LinearDiscriminantAnalysis(solver="lsqr", shrinkage=p["shrinkage"]))
    if fam == "qda":
        return _scaled(QuadraticDiscriminantAnalysis(reg_param=p["reg_param"]))
    if fam == "gaussian_nb":
        return _scaled(GaussianNB(var_smoothing=p["var_smoothing"]))
    if fam == "knn":
        return _scaled(KNeighborsClassifier(n_neighbors=p["n_neighbors"], weights=p["weights"], p=p["p"]))
    if fam == "svm_rbf":
        return _scaled(SVC(kernel="rbf", C=p["C"], gamma=p["gamma"], probability=True, random_state=seed))
    if fam == "svm_linear":
        return _scaled(SVC(kernel="linear", C=p["C"], probability=True, random_state=seed))
    if fam == "decision_tree":
        return DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                      criterion=p["criterion"], max_features=p["max_features"], random_state=seed)
    if fam in ("random_forest", "extra_trees"):
        cls = RandomForestClassifier if fam == "random_forest" else ExtraTreesClassifier
        return cls(n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                   max_features=p["max_features"], random_state=seed, n_jobs=1)
    if fam == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                          max_depth=p["max_depth"], subsample=p["subsample"],
                                          min_samples_leaf=p["min_samples_leaf"], random_state=seed)
    if fam == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=p["max_iter"], learning_rate=p["learning_rate"],
                                              max_depth=p["max_depth"], max_leaf_nodes=p["max_leaf_nodes"],
                                              min_samples_leaf=p["min_samples_leaf"],
                                              l2_regularization=p["l2_regularization"], early_stopping=False,
                                              random_state=seed)
    if fam == "adaboost":
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=p["base_max_depth"], random_state=seed),
                                  n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], random_state=seed)
    if fam == "bagged_trees":
        return BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=p["base_max_depth"], random_state=seed),
                                 n_estimators=p["n_estimators"], max_samples=p["max_samples"],
                                 max_features=p["max_features"], random_state=seed, n_jobs=1)
    if fam == "mlp":
        layers = (p["units_l1"],) if p["n_layers"] == 1 else (p["units_l1"], p["units_l2"])
        return _scaled(MLPClassifier(hidden_layer_sizes=layers, activation=p["activation"], alpha=p["alpha"],
                                learning_rate_init=p["learning_rate_init"], solver="adam", max_iter=2000,
                                random_state=seed))
    raise KeyError(fam)


def suggest(fam: str, t) -> dict:
    """Hyperparameters for family `fam` drawn from an Optuna trial (or FixedTrial)."""
    f, i, c = t.suggest_float, t.suggest_int, t.suggest_categorical
    if fam == "logistic_l2":
        return {"C": f("C", 1e-4, 1e2, log=True)}
    if fam == "logistic_l1":
        return {"C": f("C", 1e-3, 1e2, log=True)}
    if fam == "elastic_net":
        return {"C": f("C", 1e-3, 1e2, log=True), "l1_ratio": f("l1_ratio", 0.05, 0.95)}
    if fam == "lda_shrinkage":
        return {"shrinkage": f("shrinkage", 0.0, 1.0)}
    if fam == "qda":
        return {"reg_param": f("reg_param", 0.0, 1.0)}
    if fam == "gaussian_nb":
        return {"var_smoothing": f("var_smoothing", 1e-12, 1.0, log=True)}
    if fam == "knn":
        return {"n_neighbors": i("n_neighbors", 1, 30), "weights": c("weights", ["uniform", "distance"]), "p": c("p", [1, 2])}
    if fam == "svm_rbf":
        return {"C": f("C", 1e-3, 1e3, log=True), "gamma": f("gamma", 1e-4, 10.0, log=True)}
    if fam == "svm_linear":
        return {"C": f("C", 1e-4, 1e2, log=True)}
    if fam == "decision_tree":
        return {"max_depth": i("max_depth", 1, 10), "min_samples_leaf": i("min_samples_leaf", 1, 20),
                "criterion": c("criterion", ["gini", "entropy"]), "max_features": c("max_features", ["sqrt", "log2", None])}
    if fam in ("random_forest", "extra_trees"):
        md = c("max_depth", [None, 2, 3, 4, 5, 6, 8, 10, 12])
        return {"n_estimators": i("n_estimators", 100, 500, step=50), "max_depth": md,
                "min_samples_leaf": i("min_samples_leaf", 1, 10), "max_features": c("max_features", ["sqrt", "log2", 0.5])}
    if fam == "gradient_boosting":
        return {"n_estimators": i("n_estimators", 50, 500, step=50), "learning_rate": f("learning_rate", 1e-3, 0.3, log=True),
                "max_depth": i("max_depth", 1, 5), "subsample": f("subsample", 0.5, 1.0),
                "min_samples_leaf": i("min_samples_leaf", 1, 10)}
    if fam == "hist_gradient_boosting":
        return {"max_iter": i("max_iter", 50, 500, step=50), "learning_rate": f("learning_rate", 1e-3, 0.3, log=True),
                "max_depth": i("max_depth", 2, 8), "max_leaf_nodes": i("max_leaf_nodes", 4, 31),
                "min_samples_leaf": i("min_samples_leaf", 5, 30), "l2_regularization": f("l2_regularization", 1e-6, 1.0, log=True)}
    if fam == "adaboost":
        return {"n_estimators": i("n_estimators", 50, 500, step=50), "learning_rate": f("learning_rate", 1e-3, 1.0, log=True),
                "base_max_depth": i("base_max_depth", 1, 3)}
    if fam == "bagged_trees":
        return {"n_estimators": i("n_estimators", 10, 300, step=10), "max_samples": f("max_samples", 0.5, 1.0),
                "max_features": f("max_features", 0.5, 1.0),
                "base_max_depth": c("base_max_depth", [None, 1, 2, 3, 4, 5, 6, 8, 10])}
    if fam == "mlp":
        nl = c("n_layers", [1, 2])
        p = {"n_layers": nl, "units_l1": i("units_l1", 8, 128, log=True), "activation": c("activation", ["relu", "tanh"]),
             "alpha": f("alpha", 1e-5, 1.0, log=True), "learning_rate_init": f("learning_rate_init", 1e-4, 1e-2, log=True)}
        p["units_l2"] = i("units_l2", 8, 128, log=True) if nl == 2 else None
        return p
    raise KeyError(fam)

