"""The web client, run by Node.js, against the server of ``ckksml.deployment``: a page gets the predictions of Python."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import FAST
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import ckksml.sklearn as cs
from ckksml.ckks import available_backends
from ckksml.deployment import FHEModelDev, FHEModelServer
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
    (page / "samples.json").write_text(json.dumps(np.asarray(X, dtype=float).tolist()))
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
    several = cs.OneVsRestClassifier(LogisticRegression(), ckks_params=ENGINE)
    with pytest.raises(ValueError, match="web page"):
        client_description(several.fit(X, y).compile(X))
