"""The web client, run by Node.js, against the server of ``ckksml.deployment``: a page gets the predictions of Python."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import FAST
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)
from sklearn.svm import LinearSVC

import ckksml.sklearn as cs
from ckksml.ckks import available_backends
from ckksml.deployment import FHEModelClient, FHEModelDev, FHEModelServer
from ckksml.web import ENGINE_FILES, client_description, save_web_client

pytest.importorskip("ckksml_engine")
from importlib import resources  # noqa: E402

ENGINE = dict(FAST, backend="ckksml-engine")
built = all((resources.files("ckksml_engine") / "web" / name).is_file() for name in ENGINE_FILES)
in_node = pytest.mark.skipif(shutil.which("node") is None or not built,
                             reason="needs Node.js and an engine built with its web client")


def _node(folder: Path, action: str):
    script = Path(__file__).with_name("web_client.mjs")
    run = subprocess.run(["node", str(script), str(folder), action], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-2000:]


def _ask(model, X, tmp_path) -> dict:
    """Predictions of a page, with the server in Python."""
    page = save_web_client(model, tmp_path / "page")
    FHEModelDev(tmp_path / "server", model).save()
    rows = [[None if np.isnan(x) else x for x in row] for row in np.asarray(X, dtype=float).tolist()]
    (page / "samples.json").write_text(json.dumps(rows))
    _node(page, "ask")
    server = FHEModelServer(tmp_path / "server")
    (page / "answer.bin").write_bytes(server.run((page / "request.bin").read_bytes(), (page / "keys.bin").read_bytes()))
    _node(page, "read")
    return json.loads((page / "result.json").read_text())


def _data(classes=2, n=160, features=5):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, features))
    return X, np.argmax(X @ rng.normal(size=(features, classes)) + 0.3 * rng.normal(size=(n, classes)), axis=1)


CLASSIFIERS = {
    "linear, whole": (lambda: cs.LogisticRegression(ckks_params={"backend": "ckksml-engine"}), 2),
    "linear, scores": (lambda: cs.LogisticRegression(ckks_params=ENGINE), 3),
    "linear, probabilities": (lambda: cs.LogisticRegression(ckks_params=ENGINE, fhe_output="proba"), 2),
    "linear, label": (lambda: cs.LogisticRegression(ckks_params=ENGINE, fhe_output="label"), 2),
    "sgd": (lambda: cs.SGDClassifier(ckks_params=ENGINE, loss="modified_huber", random_state=0), 3),
    "tree": (lambda: cs.DecisionTreeClassifier(ckks_params=ENGINE, max_depth=3, random_state=0), 3),
    "forest": (lambda: cs.RandomForestClassifier(ckks_params=ENGINE, n_estimators=5, max_depth=3, n_bits=4,
                                                 random_state=0), 2),
    "forest, scores": (lambda: cs.RandomForestClassifier(ckks_params=ENGINE, n_estimators=5, max_depth=3, n_bits=4,
                                                         fhe_output="score", random_state=0), 2),
    "boosting": (lambda: cs.GradientBoostingClassifier(ckks_params=ENGINE, n_estimators=4, max_depth=2,
                                                       random_state=0), 2),
    "support vectors": (lambda: cs.SVC(ckks_params=ENGINE), 2),
    "support vectors, one against one": (lambda: cs.SVC(ckks_params=ENGINE), 3),
    "naive Bayes": (lambda: cs.GaussianNB(ckks_params=ENGINE), 3),
    "Bernoulli": (lambda: cs.BernoulliNB(ckks_params=ENGINE), 2),
    "network": (lambda: cs.MLPClassifier((4,), ckks_params=ENGINE, max_iter=60, random_state=0), 3),
    "neighbours": (lambda: cs.KNeighborsClassifier(3, ckks_params=ENGINE), 2),
}
REGRESSORS = {
    "linear": lambda: cs.Ridge(ckks_params=ENGINE),
    "Poisson": lambda: cs.PoissonRegressor(ckks_params=ENGINE),
    "tree": lambda: cs.DecisionTreeRegressor(ckks_params=ENGINE, max_depth=3, random_state=0),
    "AdaBoost": lambda: cs.AdaBoostRegressor(ckks_params=ENGINE, n_estimators=4, random_state=0),
}


@in_node
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", CLASSIFIERS)
def test_a_page_gets_the_classes_and_probabilities(name, tmp_path):
    make, classes = CLASSIFIERS[name]
    X, y = _data(classes)
    if "neighbours" in name:
        X, y = X[:16], y[:16]
    names = np.array(["a", "b", "c"])[y]
    model = make().fit(X, names).compile(X)
    got = _ask(model, X[:7], tmp_path)
    np.testing.assert_array_equal(got["predict"], model.predict(X[:7], fhe="execute"))
    try:
        proba = model.predict_proba(X[:7], fhe="execute")
    except (ValueError, AttributeError):
        assert got["proba"] is None
    else:
        np.testing.assert_allclose(got["proba"], proba, atol=1e-3)


@in_node
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", REGRESSORS)
def test_a_page_gets_the_values(name, tmp_path):
    X, _ = _data()
    y = np.exp(0.3 * X[:, 0]) + 0.1 * X[:, 1] ** 2
    model = REGRESSORS[name]().fit(X, y).compile(X)
    got = _ask(model, X[:7], tmp_path)
    np.testing.assert_allclose(got["predict"], model.predict(X[:7], fhe="execute"), atol=1e-4)


UNSUPERVISED = {
    "nearest cluster": lambda: cs.KMeans(3, random_state=0, ckks_params=ENGINE),
    "labels of the nearest centres": lambda: cs.Birch(n_clusters=3, ckks_params=ENGINE),
    "tree of clusters": lambda: cs.BisectingKMeans(4, random_state=0, ckks_params=ENGINE),
    "isolation forest": lambda: cs.IsolationForest(n_estimators=4, max_samples=16, random_state=0, ckks_params=ENGINE),
    "one class": lambda: cs.OneClassSVM(ckks_params=ENGINE),
    "one class, linear": lambda: cs.SGDOneClassSVM(random_state=0, ckks_params=ENGINE),
    "ellipse": lambda: cs.EllipticEnvelope(random_state=0, ckks_params=ENGINE),
    "mixture": lambda: cs.GaussianMixture(3, random_state=0, ckks_params=ENGINE),
    "density": lambda: cs.KernelDensity(bandwidth=1.5, ckks_params=ENGINE),
    "density, count": lambda: cs.KernelDensity(kernel="tophat", bandwidth=1.2, ckks_params=ENGINE),
    "leaves": lambda: cs.RandomTreesEmbedding(3, max_depth=2, random_state=0, ckks_params=ENGINE),
}


@in_node
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", UNSUPERVISED)
def test_a_page_reads_models_without_a_target(name, tmp_path):
    X, _ = _data(3, n=60, features=3)
    model = UNSUPERVISED[name]().fit(X).compile(X)
    samples = X[:16]
    got = _ask(model, samples, tmp_path)
    method = {"density": "score_samples", "density, count": "score_samples", "leaves": "transform"}.get(name, "predict")
    expected = getattr(model, method)(samples, fhe="execute")
    if name == "density, count":                        # an empty ball: JSON has no infinity
        assert [x is None for x in got["predict"]] == np.isinf(expected).tolist()
        got["predict"] = [-np.inf if x is None else x for x in got["predict"]]
    np.testing.assert_allclose(got["predict"], expected, atol=1e-3)
    if name == "mixture":
        np.testing.assert_allclose(got["proba"], model.predict_proba(samples, fhe="execute"), atol=1e-3)


@in_node
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", ["centroid", "centroid, priors", "propagation", "radius", "radius, outlier",
                                  "radius, value"])
def test_a_page_reads_neighbours_and_centroids(name, tmp_path):
    X, y = _data(3, n=48, features=2)
    labels = y + 5
    if name.startswith("centroid"):
        priors = "empirical" if name.endswith("priors") else "uniform"
        model = cs.NearestCentroid(priors=priors, ckks_params=ENGINE)
    elif name == "propagation":
        model = cs.LabelSpreading(ckks_params=ENGINE)
    elif name == "radius, value":
        model, labels = cs.RadiusNeighborsRegressor(0.6, ckks_params=ENGINE), X[:, 0] ** 2
    else:
        outlier = {"radius": "most_frequent", "radius, outlier": 9}[name]
        model = cs.RadiusNeighborsClassifier(0.4, outlier_label=outlier, ckks_params=ENGINE)
    model.fit(X[:24], labels[:24]).compile(X)
    # far from every training sample, the scores of the propagation are only noise
    samples = X[:16] if name == "propagation" else X[20:36]
    got, expected = _ask(model, samples, tmp_path), model.predict(samples, fhe="execute")
    if name == "radius, value":
        assert np.isnan(expected).any()
        np.testing.assert_allclose(np.array(got["predict"], dtype=float), expected, atol=1e-3)
        return
    np.testing.assert_array_equal(got["predict"], expected)
    if name == "radius, outlier":
        assert 9 in expected and set(expected) - {9}
        client = FHEModelClient(tmp_path / "server", key_dir=tmp_path / "keys")
        client.generate_private_and_evaluation_keys()
        answer = FHEModelServer(tmp_path / "server").run(client.encrypt_serialize(samples),
                                                         client.get_serialized_evaluation_keys())
        np.testing.assert_array_equal(client.predict(answer), expected)
    else:
        np.testing.assert_allclose(got["proba"], model.predict_proba(samples, fhe="execute"), atol=1e-3)


def _table(n=120):
    """Two measures, one with missing values, and two categories."""
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(1e3, 5, n), rng.exponential(size=n), rng.integers(0, 3, n) * 10, rng.integers(0, 4, n)])
    y = (X[:, 0] - 1e3 + X[:, 2] - 8 * (X[:, 3] == 1) + rng.normal(size=n) > 8).astype(int)
    X[rng.random(n) < 0.2, 1] = np.nan
    return X, y


STEPS = {
    "columns": lambda: [("table", ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(), StandardScaler()), [0, 1]),
        ("names", OneHotEncoder(), [2, 3])]))],
    "columns, others kept": lambda: [("table", ColumnTransformer([
        ("names", OneHotEncoder(drop="first", handle_unknown="ignore"), [3]),
        ("out", "drop", [1])], remainder="passthrough")), ("scale", MinMaxScaler())],
    "ordinal": lambda: [("table", ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), RobustScaler()), slice(0, 2)),
        ("names", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), [2, 3])]))],
    "target": lambda: [("table", ColumnTransformer([("names", TargetEncoder(random_state=0), [2, 3])]))],
    "union": lambda: [("fill", SimpleImputer(strategy="constant", fill_value=1.0)), ("both", FeatureUnion([
        ("logarithm", FunctionTransformer(np.log1p)), ("names", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])),
        ("scale", StandardScaler())],
}


@in_node
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", STEPS)
def test_a_page_prepares_the_samples_as_python(name, tmp_path):
    X, y = _table()
    if name == "union":                                 # few categories, also in the measures
        X[:, :2] = np.round(X[:, :2] / [10, 1])
    model = cs.Pipeline([*STEPS[name](), ("model", cs.LogisticRegression())], ckks_params=ENGINE).fit(X, y).compile(X)
    got = _ask(model, X[:30], tmp_path)
    np.testing.assert_array_equal(got["predict"], model.predict(X[:30], fhe="execute"))
    np.testing.assert_allclose(got["proba"], model.predict_proba(X[:30], fhe="execute"), atol=1e-6)


@in_node
@pytest.mark.filterwarnings("ignore")
def test_a_page_reads_multiclass_target_encodings_and_unknown_categories(tmp_path):
    X, _ = _table()
    y = (X[:, 2] // 10).astype(int)
    steps = [("target", TargetEncoder(random_state=0)), ("model", cs.LogisticRegression())]
    model = cs.Pipeline(steps, ckks_params=ENGINE).fit(X[:, 2:], y).compile(X[:, 2:])
    samples = np.vstack([X[:8, 2:], [[70.0, 1.0], [10.0, 9.0]]])
    got = _ask(model, samples, tmp_path)
    np.testing.assert_allclose(got["proba"], model.predict_proba(samples, fhe="execute"), atol=1e-6)


def _voters():
    return [("a", LogisticRegression()), ("b", LogisticRegression(C=0.01)), ("c", LogisticRegression(C=100.0))]


COMBINED = {
    "one against the rest": (lambda: cs.OneVsRestClassifier(LogisticRegression(), ckks_params=ENGINE), 3),
    "one against the rest, two classes": (lambda: cs.OneVsRestClassifier(LogisticRegression(), ckks_params=ENGINE), 2),
    "one against one": (lambda: cs.OneVsOneClassifier(LinearSVC(), ckks_params=ENGINE), 3),
    "one against one, two classes": (lambda: cs.OneVsOneClassifier(LinearSVC(), ckks_params=ENGINE), 2),
    "average of probabilities": (lambda: cs.VotingClassifier(_voters(), voting="soft", weights=[1, 2, 3],
                                                             ckks_params=ENGINE), 3),
    "votes": (lambda: cs.VotingClassifier(_voters(), weights=[1, 2, 2], ckks_params=ENGINE), 3),
    "stacking": (lambda: cs.StackingClassifier(_voters(), stack_method="decision_function", ckks_params=ENGINE), 2),
    "calibrated, sigmoid": (lambda: cs.CalibratedClassifierCV(LinearSVC(), cv=2, ckks_params=ENGINE), 3),
    "calibrated, isotonic": (lambda: cs.CalibratedClassifierCV(LinearSVC(), method="isotonic", cv=2,
                                                               ckks_params=ENGINE), 2),
    "output codes": (lambda: cs.OutputCodeClassifier(LinearSVC(), random_state=0, ckks_params=ENGINE), 3),
    "threshold on the probability": (lambda: cs.FixedThresholdClassifier(LogisticRegression(), threshold=0.3,
                                                                         ckks_params=ENGINE), 2),
    "threshold on the score, first class": (lambda: cs.FixedThresholdClassifier(
        LinearSVC(), threshold=0.2, pos_label="a", ckks_params=ENGINE), 2),
}


@in_node
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", COMBINED)
def test_a_page_combines_the_scores_of_several_models(name, tmp_path):
    make, classes = COMBINED[name]
    X, y = _data(classes)
    model = make().fit(X, np.array(["a", "b", "c"])[y]).compile(X)
    got = _ask(model, X[:40], tmp_path)
    np.testing.assert_array_equal(got["predict"], model.predict(X[:40], fhe="execute"))
    try:
        proba = model.predict_proba(X[:40], fhe="execute")
    except (ValueError, AttributeError):
        assert got["proba"] is None
    else:
        np.testing.assert_allclose(got["proba"], proba, atol=1e-3)


@in_node
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", ["MultiOutputClassifier", "ClassifierChain"])
def test_a_page_gets_several_labels_for_each_sample(name, tmp_path):
    X, y = _data(3)
    several = np.stack([X[:, 0] > 0, X[:, 1] + X[:, 2] > 0.3], axis=1).astype(int)
    if name == "MultiOutputClassifier":
        several = np.stack([y, several[:, 0]], axis=1)
    options = {"order": [1, 0]} if name == "ClassifierChain" else {}
    model = getattr(cs, name)(LogisticRegression(), ckks_params=ENGINE, **options).fit(X, several).compile(X)
    got = _ask(model, X[:9], tmp_path)
    np.testing.assert_array_equal(got["predict"], model.predict(X[:9], fhe="execute"))
    raw = np.asarray(got["raw"])
    if name == "ClassifierChain":
        np.testing.assert_allclose(got["proba"], model.program_.postprocess_proba(raw), atol=1e-9)
    else:
        for k, expected in enumerate(model.program_.postprocess_proba(raw)):
            np.testing.assert_allclose([sample[k] for sample in got["proba"]], expected, atol=1e-9)


@in_node
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("target", ["logarithm", "scaled", "two scaled", "several"])
def test_a_page_undoes_the_transformation_of_the_target(target, tmp_path):
    X, _ = _data()
    y = np.exp(0.3 * X[:, 0]) + 0.1
    if target in ("two scaled", "several"):
        y = np.stack([y, 3 * X[:, 1] - 20], axis=1)
    if target == "several":
        model = cs.MultiOutputRegressor(Ridge(), ckks_params=ENGINE)
    else:
        how = {"func": np.log, "inverse_func": np.exp} if target == "logarithm" else {"transformer": StandardScaler()}
        model = cs.TransformedTargetRegressor(Ridge(), ckks_params=ENGINE, **how)
    model.fit(X, y).compile(X)
    got = _ask(model, X[:7], tmp_path)
    np.testing.assert_allclose(got["predict"], model.predict(X[:7], fhe="execute"), atol=1e-4)


@in_node
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("n", [1, 300, 700])
def test_a_page_sends_requests_of_any_size(n, tmp_path):
    """The page and the server arrange the samples in the same way, in one group or in several."""
    X, y = _data()
    model = cs.LogisticRegression(ckks_params=dict(ENGINE, ring_dim=1024)).fit(X, y).compile(X)
    many = X[np.arange(n) % len(X)]
    np.testing.assert_array_equal(_ask(model, many, tmp_path)["predict"], model.predict(many))


@in_node
@pytest.mark.filterwarnings("ignore")
def test_a_page_clips_and_scales_as_python(tmp_path):
    X, y = _data()
    model = cs.Pipeline([("scale", StandardScaler()), ("model", cs.LogisticRegression())], ckks_params=ENGINE)
    model.fit(X, y).compile(X)
    far = np.vstack([10 * X[:3], X[:3]])
    np.testing.assert_array_equal(_ask(model, far, tmp_path)["predict"], model.predict(far, fhe="execute"))


@pytest.mark.filterwarnings("ignore")
def test_the_description_holds_no_part_of_the_model():
    X, y = _data()
    for model in (cs.LogisticRegression(ckks_params=ENGINE), cs.SVC(ckks_params=ENGINE),
                  cs.RandomForestClassifier(ckks_params=ENGINE, n_estimators=3, max_depth=3, random_state=0)):
        model.fit(X, y).compile(X)
        text = json.dumps(client_description(model))
        program = model.program_
        name = type(model).__name__
        secret = (program.W if name == "LogisticRegression" else program.S if name == "SVC"
                  else [b["value"] for b in program.blocks])
        numbers = {repr(float(v)) for v in np.asarray(secret).ravel() if v not in (0.0, 1.0)}
        ranges = {repr(float(v)) for v in np.concatenate([program.box.lo, program.box.hi])}
        assert not [v for v in numbers - ranges if v in text]


@pytest.mark.filterwarnings("ignore")
def test_other_models_are_refused_with_a_reason():
    X, y = _data()
    for backend in set(available_backends()) - {"ckksml-engine"}:
        with pytest.raises(ValueError, match="ckksml-engine"):
            params = {**ENGINE, "backend": backend}
            client_description(cs.LogisticRegression(ckks_params=params).fit(X, y).compile(X))
    unknown = FunctionTransformer(np.arcsinh, lambda v: np.sinh(v))
    target = cs.TransformedTargetRegressor(Ridge(), transformer=unknown, ckks_params=ENGINE)
    with pytest.raises(ValueError, match="web page"):
        client_description(target.fit(X, X[:, 0]).compile(X))
