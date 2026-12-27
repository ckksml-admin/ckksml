"""Every estimator of ``ckksml.sklearn`` and ``ckksml.xgboost`` predicts or transforms encrypted data, and the result
is the simulated one.

The other files compare the predictions with scikit-learn. This one makes sure that no model is left without an
encrypted execution, on whichever backend runs the suite (``CKKSML_BACKEND``).
"""

import numpy as np
import pytest
import sklearn.linear_model as sl
import sklearn.preprocessing as sp
from conftest import CHAIN_BASE, FAST, SEAL_DEFAULT
from sklearn.base import is_classifier, is_regressor
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

from ckksml.base import all_models

X, SPECIES = load_iris(return_X_y=True)
X = StandardScaler().fit_transform(X)
CLASSES = (SPECIES == 2).astype(int)
VALUES = X @ [0.5, -0.2, 0.3, 0.1] + 0.1 * X[:, 0] ** 2 + 2.0
COUNTS = np.random.default_rng(0).poisson(1.0 + SPECIES[:, None] * [0.5, 1.0, 1.5, 0.2]).astype(float)
PAIR = np.stack([VALUES, X[:, 1] - X[:, 2]], axis=1)

CLASSIFIER, REGRESSOR = sl.LogisticRegression(), sl.Ridge()
TREE, FEW = {"max_depth": 2, "random_state": 0}, {"n_estimators": 2, "random_state": 0}
FOREST = {**FEW, "max_depth": 2}
THRESHOLD = {"n_components": 3, "transform_algorithm": "threshold", "random_state": 0}
#: parameters that keep the encrypted programs small, or that the class requires
PARAMETERS = {
    "AdaBoostClassifier": FEW, "AdaBoostRegressor": FEW, "BaggingClassifier": FEW, "BaggingRegressor": FEW,
    "BernoulliRBM": {"n_components": 2, "n_iter": 2, "random_state": 0},
    "ClassifierChain": {CHAIN_BASE: CLASSIFIER},
    "ColumnTransformer": {"transformers": [("scale", sp.StandardScaler(), [0, 1]), ("same", "passthrough", [2, 3])]},
    "DecisionTreeClassifier": TREE, "DecisionTreeRegressor": TREE, "ExtraTreeClassifier": TREE, "ExtraTreeRegressor": TREE,
    "CCA": {"n_components": 1}, "PLSCanonical": {"n_components": 1}, "PLSSVD": {"n_components": 1},
    "DictionaryLearning": {**THRESHOLD, "max_iter": 5}, "MiniBatchDictionaryLearning": {**THRESHOLD, "max_iter": 5},
    "ExtraTreesClassifier": FOREST, "ExtraTreesRegressor": FOREST,
    "FeatureUnion": {"transformer_list": [("scale", sp.StandardScaler()), ("range", sp.MinMaxScaler())]},
    "FixedThresholdClassifier": {"estimator": CLASSIFIER},
    "GaussianProcessRegressor": {"alpha": 0.1}, "GaussianRandomProjection": {"n_components": 2, "random_state": 0},
    "GenericUnivariateSelect": {"mode": "k_best", "param": 2},
    "GradientBoostingClassifier": FOREST, "GradientBoostingRegressor": FOREST,
    "HistGradientBoostingClassifier": {**TREE, "max_iter": 2}, "HistGradientBoostingRegressor": {**TREE, "max_iter": 2},
    "IsolationForest": {**FEW, "max_samples": 8},
    "MultiOutputClassifier": {"estimator": CLASSIFIER}, "MultiOutputRegressor": {"estimator": REGRESSOR},
    "OneVsOneClassifier": {"estimator": CLASSIFIER}, "OneVsRestClassifier": {"estimator": CLASSIFIER},
    "OutputCodeClassifier": {"estimator": CLASSIFIER, "random_state": 0},
    "Pipeline": {"steps": [("scale", sp.StandardScaler()), ("model", CLASSIFIER)]},
    "RFE": {"estimator": CLASSIFIER}, "RFECV": {"estimator": CLASSIFIER},
    "RandomForestClassifier": FOREST, "RandomForestRegressor": FOREST, "RandomTreesEmbedding": FOREST,
    "RegressorChain": {CHAIN_BASE: REGRESSOR},
    "SelectFromModel": {"estimator": CLASSIFIER}, "SequentialFeatureSelector": {"estimator": CLASSIFIER},
    "SelectPercentile": {"percentile": 50}, "SparseRandomProjection": {"n_components": 2, "random_state": 0},
    "SparseCoder": {"dictionary": np.eye(4), "transform_algorithm": "threshold", "transform_alpha": 0.5},
    "StackingClassifier": {"estimators": [("linear", CLASSIFIER), ("ridge", sl.RidgeClassifier())],
                           "stack_method": "decision_function"},
    "StackingRegressor": {"estimators": [("linear", REGRESSOR), ("plain", sl.LinearRegression())]},
    "TunedThresholdClassifierCV": {"estimator": CLASSIFIER},
    "VotingClassifier": {"estimators": [("linear", CLASSIFIER), ("ridge", sl.LogisticRegression(C=0.1))], "voting": "soft"},
    "VotingRegressor": {"estimators": [("linear", REGRESSOR), ("plain", sl.LinearRegression())]},
    "XGBClassifier": FOREST, "XGBRegressor": FOREST, "XGBRFClassifier": FOREST, "XGBRFRegressor": FOREST,
    "XGBRanker": FOREST,
}
KERNEL = X[::13] @ X[::13].T
#: training data and target of the models that do not take the default ones
DATA = {
    **dict.fromkeys(["MultinomialNB", "ComplementNB", "CategoricalNB"], (COUNTS, SPECIES)),
    **dict.fromkeys(["AdditiveChi2Sampler", "SkewedChi2Sampler"], (COUNTS, None)),
    **dict.fromkeys(["CCA", "PLSCanonical", "PLSSVD", "MultiTaskLasso", "MultiTaskLassoCV", "MultiTaskElasticNet",
                     "MultiTaskElasticNetCV", "MultiOutputRegressor", "RegressorChain"], (X, PAIR)),
    **dict.fromkeys(["ClassifierChain", "MultiOutputClassifier"], (X, np.stack([CLASSES, X[:, 1] > 0], axis=1).astype(int))),
    **dict.fromkeys(["NeighborhoodComponentsAnalysis", "SelectFromModel", "SelectPercentile",
                     "SequentialFeatureSelector"], (X, CLASSES)),
    **dict.fromkeys(["KNeighborsClassifier", "RadiusNeighborsClassifier"], (X[::6], CLASSES[::6])),
    **dict.fromkeys(["KNeighborsRegressor", "RadiusNeighborsRegressor"], (X[::6], VALUES[::6])),
    "IsotonicRegression": (X[:, 2], VALUES),
    "KernelCenterer": (KERNEL, None),
    "XGBRanker": (X, SPECIES),
}


def outputs(model, data):
    """The first result among these methods, encrypted and simulated."""
    names = ("predict_proba", "decision_function", "transform", "score_samples", "predict")
    if is_regressor(model) or type(model).__name__ == "GaussianProcessClassifier":  # no encrypted probabilities
        names = ("predict",)
    for name in names:
        method = getattr(model, name, None)
        if method is not None:
            return [np.asarray(method(data, fhe=mode), dtype=float) for mode in ("execute", "simulate")]
    raise AssertionError("no prediction method")


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("cls", all_models(), ids=lambda cls: cls.__name__)
def test_encrypted_result_is_the_simulated_one(cls):
    model = cls(**PARAMETERS.get(cls.__name__, {}), ckks_params=FAST)
    if model.get_params(deep=False).get("random_state", 0) is None:
        # the same model in every run: Nystroem amplifies the noise 600 times more when it draws the repeated row of iris
        model.set_params(random_state=0)
    data, target = DATA.get(cls.__name__, (X, CLASSES if is_classifier(model) else VALUES))
    model.fit(data, target, **({"qid": SPECIES} if cls.__name__ == "XGBRanker" else {}))
    try:
        model.compile(data)
    except ValueError as error:
        if SEAL_DEFAULT and "No CKKS parameters satisfy" in str(error):
            pytest.skip("deeper than the SEAL backend allows")
        raise
    encrypted, simulated = outputs(model, data[:8])
    np.testing.assert_allclose(encrypted, simulated, atol=1e-3)
