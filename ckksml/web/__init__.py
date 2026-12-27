"""The client of a compiled model as a web page: keys, encryption and decryption in the browser.

    save_web_client(model, "site/client/")

writes a folder to serve with the page: ``client.json``, the public description of what the client does,
``ckksml.js`` and the WebAssembly client of ckksml-engine. The page sends to the server the same bytes as
``FHEModelClient``, so the server is ``FHEModelServer``. ``client.json`` is public: like ``client.zip``, it holds the
input ranges and the packing, and no weights, thresholds, leaf values or training samples.

Preprocessing that runs on the client is described too, with what it learned: the categories of an encoder, the values
of an imputer. Only models compiled with ``backend="ckksml-engine"`` have this client. Steps that cannot be described,
such as functions written in Python, are refused.
"""

from __future__ import annotations

import base64
import json
import shutil
from importlib import resources
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FeatureUnion
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MaxAbsScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

from .. import engine
from ..deployment import _packed_inputs
from ..programs.core import Binarizer, OneHot
from ..programs.kernel import KernelProgram
from ..programs.linear import LinearProgram
from ..programs.mlp import NNProgram
from ..programs.mlp_packed import PackedMLPProgram
from ..programs.quadratic import QuadraticProgram
from ..programs.trees import TreeProgram
from ..sklearn import meta, neighbors, outlier, semi_supervised
from ..sklearn.cluster import ArgminLabeler, ClusterProgram, TreeLabeler
from ..sklearn.dummy import ConstantProgram
from ..sklearn.isotonic import IsotonicProgram
from ..sklearn.meta import ChainProgram, PostProgram
from ..sklearn.neighbors import KNNProgram
from ..sklearn.transformers import ClientSteps, PipelineProgram, TransformProgram, _Chained

FORMAT = 1
#: the functions of numpy that a page can compute
FUNCTIONS = ("abs", "exp", "expm1", "log", "log10", "log1p", "log2", "sqrt", "square")
#: the rules that give the number of a class
NUMBERS = ("class", "one_vs_one", "votes", "most_likely", "confidence", "threshold", "nearest", "neighbours")
ENGINE_FILES = ("ckksml_engine_wasm.js", "ckksml_engine_wasm_bg.wasm")


def _values(x) -> list[float]:
    return np.asarray(x, dtype=np.float64).reshape(-1).tolist()


# ------------------------------------------------------------------------------------------ the clear steps
def _or_missing(x) -> list:
    """The values, with None for NaN, which JSON does not have."""
    return [None if np.isnan(v) else v for v in _values(x)]


def _affine(t) -> tuple[np.ndarray, np.ndarray] | None:
    """The factor and the shift of each feature, for the transformers that only scale."""
    none = np.zeros(getattr(t, "n_features_in_", 0))
    if getattr(t, "clip", False):
        return None
    if type(t) is MinMaxScaler:
        return t.scale_, t.min_
    if type(t) in (StandardScaler, MaxAbsScaler, RobustScaler):
        scale, centre = getattr(t, "scale_", None), getattr(t, "mean_", getattr(t, "center_", None))
        if type(t) is StandardScaler and not t.with_mean:
            centre = None
        factor = 1.0 / (none + 1.0 if scale is None else scale)
        return factor, none if centre is None else -centre * factor
    return None


def _categories(t) -> list[list]:
    if t.min_frequency is not None or t.max_categories is not None:
        raise ValueError(f"{type(t).__name__} with infrequent categories cannot run in a web page")
    return [_or_missing(c) for c in t.categories_]


def _columns_step(transformers, n_features: int) -> dict:
    parts = []
    for _, t, columns in transformers:
        if isinstance(t, str) and t == "drop":
            continue
        chosen = np.atleast_1d(np.arange(n_features)[columns])
        parts.append({"columns": [int(c) for c in chosen], "steps": _fitted(t)})
    return {"step": "columns", "parts": parts}


def _fitted(t) -> list[dict]:
    """The steps of a fitted transformer of scikit-learn that runs on the client."""
    kind, refused = type(t), ValueError(f"the client step {type(t).__name__} cannot run in a web page")
    if t is None or (isinstance(t, str) and t == "passthrough"):
        return []
    if (scaling := _affine(t)) is not None:
        return [{"step": "scale", "factor": _values(scaling[0]), "shift": _values(scaling[1])}]
    if kind is SkPipeline:
        return [step for _, inner in t.steps for step in _fitted(inner)]
    if kind in (ColumnTransformer, FeatureUnion) and t.transformer_weights is None:
        whole = slice(None)
        parts = t.transformers_ if kind is ColumnTransformer else [(name, x, whole) for name, x in t.transformer_list]
        return [_columns_step(parts, t.n_features_in_)]
    if kind is FunctionTransformer and not t.kw_args:
        if t.func is None:
            return []
        name = next((name for name in FUNCTIONS if t.func is getattr(np, name)), None)
        if name is None:
            raise refused
        return [{"step": "function", "function": name}]
    if kind is SimpleImputer and not t.add_indicator:
        return [{"step": "impute", "missing": _or_missing([t.missing_values])[0], "values": _or_missing(t.statistics_)}]
    if kind is OneHotEncoder:
        dropped = [None] * len(t.categories_) if t.drop_idx_ is None else t.drop_idx_
        return [{"step": "one_hot_values", "categories": _categories(t), "known_only": t.handle_unknown == "error",
                 "dropped": [None if k is None else int(k) for k in dropped]}]
    if kind is OrdinalEncoder:
        categories = _categories(t)
        values = [[[k if c is not None else _or_missing([t.encoded_missing_value])[0]] for k, c in enumerate(names)]
                  for names in categories]
        other = None if t.handle_unknown == "error" else [_or_missing([t.unknown_value])] * len(values)
        return [{"step": "lookup", "categories": categories, "values": values, "other": other}]
    if kind is TargetEncoder:
        # the encodings of a feature are consecutive, one for each class of the target
        mean = np.atleast_1d(t.target_mean_)
        starts = range(0, len(t.encodings_), len(mean))
        values = [np.stack(t.encodings_[k:k + len(mean)], axis=1).tolist() for k in starts]
        return [{"step": "lookup", "categories": [_or_missing(c) for c in t.categories_], "values": values,
                 "other": [_values(mean)] * len(values)}]
    raise refused


def _steps(transform) -> list[dict]:
    """The client steps before clipping."""
    if transform is None:
        return []
    if type(transform) is Binarizer:
        return [{"step": "binarize", "threshold": transform.threshold}]
    if type(transform) is OneHot:
        return [{"step": "one_hot", "categories": transform.n_categories}]
    if type(transform) is _Chained:
        return _steps(transform.first) + _steps(transform.second)
    if type(transform) is ClientSteps:
        return [step for t in transform.steps for step in _fitted(t)]
    raise ValueError(f"the client step {type(transform).__name__} cannot run in a web page")


def _classes(columns: int, threshold: float, **more) -> dict:
    """The class with the largest value, or whether the only value is above a threshold."""
    return {"rule": "class", "threshold": threshold if columns == 1 else None, **more}


def _linear_proba(columns: int, multinomial: bool, rule: str) -> str | None:
    """How ``proba_from_decision`` turns the scores of a linear classifier into probabilities."""
    if rule in ("none", "modified_huber"):
        return None if rule == "none" else rule
    if columns == 1:
        return "binary_softmax" if rule == "binary_softmax" else "sigmoid"
    return "softmax" if multinomial else "one_vs_rest"


def _linear_output(p: LinearProgram) -> tuple[dict, str | None]:
    score = p.output == "score"
    if p.task != "classification":
        return {"rule": "exp" if score and p.inverse_link == "exp" else "value"}, None
    proba = "clip" if p.output == "proba" else None
    if score:
        proba = _linear_proba(p.n_out, p.multinomial, getattr(p, "proba_rule", "default"))
    return _classes(p.n_out, 0.0 if score else 0.5), proba


def _tree_output(p: TreeProgram) -> tuple[dict, str | None]:
    post, clear = p.spec.post, p.output in ("per_tree", "score")
    if post == "leaf_index":
        encoder = p.spec.post_args["encoder"]
        if encoder.drop_idx_ is not None:
            raise ValueError("the encoding of the leaves of this model cannot run in a web page")
        return {"rule": "leaves", "leaves": [np.asarray(c).tolist() for c in encoder.categories_]}, None
    if post == "weighted_median":
        return {"rule": "median", "weights": _values(p.spec.post_args["weights"])}, None
    if p.spec.task == "regression":
        return {"rule": "value"}, None
    proba = {"score": post, "per_tree": post, "proba": "clip"}.get(p.output)
    if clear and post not in ("adaboost", "sigmoid", "softmax"):
        proba = "clip"
    return _classes(p.n_out, 0.0 if clear else 0.5, **({"digits": 6} if clear else {})), proba


def _calibrator(c) -> dict:
    if hasattr(c, "a_") and hasattr(c, "b_"):
        return {"slope": float(c.a_), "shift": float(c.b_)}
    if hasattr(c, "X_thresholds_"):
        return {"x": _values(c.X_thresholds_), "y": _values(c.y_thresholds_)}
    raise ValueError(f"the calibration of this model ({type(c).__name__}) cannot run in a web page yet")


def _inverse(transformer) -> dict:
    """The inverse of the transformation of a target."""
    if (scaling := _affine(transformer)) is not None:
        factor, shift = scaling
        return {"scale": _values(1.0 / factor), "shift": _values(-shift / factor)}
    if isinstance(transformer, FunctionTransformer) and not transformer.inv_kw_args:
        inverse = transformer.inverse_func
        for name in FUNCTIONS:
            if inverse is getattr(np, name):
                return {"function": name}
        if inverse is None:
            return {"function": "identity"}
    raise ValueError("the inverse transformation of the target cannot run in a web page")


def _part(start: int, stop: int, proba: str) -> dict:
    """Probabilities from some of the columns."""
    return {"rule": "average", "parts": [{"columns": [start, stop], "proba": proba}], "weights": [1.0]}


def _scores(p: PostProgram) -> tuple[dict, str | dict | None]:
    """The rules of outlier detection, densities, centroids and neighbours within a radius."""
    post, kind = p.post, type(p.post)
    if kind is outlier._IsoPost:
        return {"rule": "inlier", "threshold": post.offset, "strict": False, "depth": float(post.denominator)}, None
    if kind is outlier._ScorePost:
        return {"rule": "inlier", "threshold": 0.0, "strict": not post.inlier_if_zero}, None
    if kind is outlier._QuadScorePost:
        return {"rule": "inlier", "threshold": post.offset, "strict": False}, None
    if kind is outlier._MixturePost:
        return {"rule": "class", "threshold": None}, "softmax"
    if kind in (outlier._DensityPost, outlier._TophatSum):
        density, mean = (post, None) if kind is outlier._DensityPost else (post.density_post, post.w_mean)
        return {"rule": "density", "log_norm": float(density.log_norm), "floor": density.floor, "count": density.count,
                "mean": mean}, None
    if kind is semi_supervised._ScorePost:
        return {"rule": "class", "threshold": None}, "uniform_shares"
    if kind is neighbors._CentroidPost:
        first = 0 if post.uniform else post.k
        proba = _part(post.k, 2 * post.k, "softmax")
        return {"rule": "class", "threshold": None, "columns": [first, first + post.k]}, proba
    if kind is neighbors._RadiusPost:
        if post.task == "regression":
            return {"rule": "mean", "offset": _values(post.offset)}, None
        rule = {"rule": "neighbours", "outlier": post.outlier_index}
        return rule, rule
    raise ValueError(f"the client of this model ({kind.__name__}) cannot run in a web page yet")


def _combination(p: PostProgram) -> tuple[dict, str | dict | None]:
    """The rules of the models that combine others (``ckksml.sklearn.meta``)."""
    post, columns = p.post, None
    if hasattr(post, "slices"):
        columns = [[s.start, s.stop] for s in post.slices]
    if type(post) is meta._VotingPost:
        weights = _values(np.ones(len(columns)) if post.weights is None else post.weights)
        if post.voting != "soft":
            return {"rule": "votes", "columns": columns, "weights": weights, "classes": post.n_classes}, None
        parts = [{"columns": c, "proba": _linear_proba(c[1] - c[0], *rule)}
                 for c, rule in zip(columns, post.multinomial, strict=True)]
        proba = {"rule": "average", "parts": parts, "weights": weights}
        return {"rule": "most_likely", "proba": proba}, proba
    if type(post) is meta._OvRPost:
        proba = ("sigmoid" if p.inner.n_out == 1 else "one_vs_rest") if post.has_proba else None
        return _classes(p.inner.n_out, 0.0, last=True), proba
    if type(post) is meta._OvOPost:
        return {"rule": "confidence", "classes": post.n_classes}, None
    if type(post) is meta._CalibratedPost:
        folds = [{"columns": c, "positions": [int(i) for i in positions],
                  "calibrators": [_calibrator(x) for x in calibrators]}
                 for c, (positions, calibrators) in zip(columns, post.folds, strict=True)]
        proba = {"rule": "calibrated", "folds": folds, "classes": post.n_classes}
        return {"rule": "most_likely", "proba": proba}, proba
    if type(post) is meta._OutputCodePost:
        return {"rule": "nearest", "codes": post.code_book.tolist()}, None
    if type(post) is meta._MultiOutputPost:
        parts = [{"columns": c, "classes": np.asarray(names).tolist(), "proba": _linear_proba(c[1] - c[0], *rule)}
                 for c, names, rule in zip(columns, post.classes, post.multinomial, strict=True)]
        rule = {"rule": "outputs", "parts": parts}
        return rule, rule if all(post.has_proba) else None
    if type(post) not in (meta._ThresholdPost, meta._TargetPost):
        return _scores(p)
    inner, proba = _output(p.inner)
    if type(post) is meta._ThresholdPost:
        positive = 1 if post.pos_label is None else int(np.flatnonzero(post.classes == post.pos_label)[0])
        if post.response == "predict_proba" and proba is None:
            raise ValueError("the probabilities of this model cannot be computed in a web page yet")
        if post.response != "predict_proba" and not (type(p.inner) is LinearProgram and p.inner.output == "score"):
            raise ValueError("the decision threshold of this model cannot run in a web page yet")
        return {"rule": "threshold", "threshold": float(post.threshold), "positive": positive,
                "proba": proba if post.response == "predict_proba" else None}, proba
    return {"rule": "inverse", "of": inner, **_inverse(post.transformer)}, None


def _output(p) -> tuple[dict, str | dict | None]:
    """How predictions and probabilities come from the decrypted values."""
    kind = type(p)
    if kind is PostProgram:
        return _combination(p)
    if kind is ChainProgram:
        rule = {"rule": "chain", "order": [int(i) for i in p.order]}
        return rule, rule
    if kind is ClusterProgram:
        if type(p.labeler) is TreeLabeler:
            tree = [[None if x is None else int(x) for x in node] for node in p.labeler.nodes]
            return {"rule": "closest", "tree": tree}, None
        if type(p.labeler) is ArgminLabeler:
            labels = p.labeler.labels
            return {"rule": "closest", "labels": None if labels is None else [int(x) for x in labels]}, None
    if kind is LinearProgram:
        return _linear_output(p)
    if kind is NNProgram:
        return _output(p.head)
    if kind is TreeProgram:
        return _tree_output(p)
    if kind is PackedMLPProgram:
        if p.task != "classification":
            return {"rule": "value"}, None
        return _classes(p.n_out, 0.0), "sigmoid" if p.n_out == 1 else "softmax"
    if kind is KernelProgram:
        if p.task == "regression":
            return {"rule": "value"}, None
        if p.output != "label" and p.ovo_classes > 2:
            return {"rule": "one_vs_one", "classes": p.ovo_classes}, None
        # one decision value, or the label itself
        return {"rule": "class", "threshold": 0.5 if p.output == "label" else 0.0}, None
    if kind is QuadraticProgram:
        return {"rule": "class", "threshold": None}, "softmax" if p.output == "score" else None
    if kind is KNNProgram:
        if p.task == "regression":
            return {"rule": "value", "offset": _values(p.offset)}, None
        return {"rule": "class", "threshold": None, "digits": 0}, "votes" if p.output == "votes" else None
    if kind is ConstantProgram:
        if p.task == "regression":
            return {"rule": "value"}, None
        return {"rule": "class", "threshold": None}, "bounded"
    if kind is IsotonicProgram or (kind is TransformProgram and p.post is None):
        return {"rule": "value"}, None
    raise ValueError(f"the client of this model ({kind.__name__}) cannot run in a web page yet")


# ------------------------------------------------------------------------------------------ packing
def _layout(p, slots: int) -> dict:
    """How samples are placed in ciphertexts, for a request of any size."""
    kind = type(p)
    if kind is PostProgram:
        return _layout(p.inner, slots)
    if kind is LinearProgram:
        packing = p._packing()
        if packing == "auto":
            return {"kind": "auto", "outputs": p.n_out}
        return {"kind": packing}
    if kind in (NNProgram, QuadraticProgram, ConstantProgram, IsotonicProgram, TransformProgram, ChainProgram,
                ClusterProgram):
        return {"kind": "feature"}
    if kind is KNNProgram:
        return {"kind": "pairs", "size": p.n_pad ** 2}
    if kind is TreeProgram:
        need = p.min_blocks_per_ct()
        out = {"kind": "block", "max_samples": slots // need}
        q = p.quantizer
        if q is not None:
            out["quantizer"] = {"bits": q.n_bits, "lower": _values(q.lo), "step": _values(q.step)}
        if p.output == "per_tree":
            columns = p.spec.post in ("weighted_median", "leaf_index")
            out["trees"] = {"count": len({b["tree"] for b in p.blocks}), "leaves": need,
                            "outputs": 1 if columns else p.n_out, "base": None if columns else _values(p.spec.base)}
        return out
    if kind in (KernelProgram, PackedMLPProgram):
        sample = p.layout(slots, 1)
        return {"kind": sample.kind if sample.kind == "feature" else "block", "max_samples": slots}
    raise ValueError(f"the packing of this model ({kind.__name__}) cannot run in a web page yet")


# ------------------------------------------------------------------------------------------ description
def client_description(model) -> dict:
    """What a client of the compiled ``model`` does, as public JSON data."""
    model._check_compiled()
    circuit = model.fhe_circuit_
    context = circuit.context
    if context.library.name != "ckksml-engine":
        raise ValueError("the web client needs a model compiled with CKKSParams(backend='ckksml-engine'), not "
                         f"{context.library.name}")
    whole = isinstance(circuit, engine.EngineCircuit)
    program = model.program_
    steps, box, clip, final = _steps(program.input_transform), program.box, program.clip, program
    if type(program) is PipelineProgram:
        final = program.inner
        if program.fmap is not None and getattr(final, "input_transform", None) is not None:
            raise ValueError("this pipeline cannot run in a web page yet")
    predict, proba = _output(final)
    if whole:
        settings = {"kind": "linear", "spec": base64.b64encode(circuit.lib._spec).decode()}
        layout, rotations = {"kind": "whole"}, []
    else:
        lib = context.lib
        settings = {"kind": "vectors", "ring_dim": lib.ring_dim, "depth": lib.depth, "scale_bits": lib.scale_bits,
                    "first_mod_bits": lib.first_mod_bits, "special_primes": list(lib.special_primes),
                    "slots": lib.slots, "security": lib.security or 0}
        together = _packed_inputs(lib, program, lib.slots)      # the keys to separate them travel with the others
        layout = _layout(final, lib.slots)
        rotations = sorted({*lib._steps(context.rotations), *lib.unpacking_steps(together)})
        if final is not program and program.fmap is not None and layout["kind"] in ("auto", "sample"):
            raise ValueError("this pipeline cannot run in a web page yet")
    classes = getattr(model.sklearn_model_, "classes_", None)
    classes = np.asarray(classes).tolist() if classes is not None and predict["rule"] in NUMBERS else None
    if predict.get("outlier") == -1:                    # a label that is not one of the classes goes after them
        classes.append(np.asarray(final.outlier_label).tolist())
    return {"format": FORMAT, "model": type(model).__name__, "backend": context.library.name,
            "backend_version": context.library.version(), "engine": settings, "rotations": [int(r) for r in rotations],
            "inputs": {"steps": steps, "lower": _values(box.lo), "upper": _values(box.hi), "clip": bool(clip),
                       "warn": not program.clip_is_exact},
            "layout": layout, "predict": predict, "proba": proba,
            "classes": classes}


def save_web_client(model, path_dir) -> Path:
    """Write the web client of the compiled ``model`` to a folder and return it."""
    description = json.dumps(client_description(model), allow_nan=False)
    from ..ckks.libraries.engine import package

    built = resources.files(package()) / "web"
    if not (built / ENGINE_FILES[1]).is_file():
        raise RuntimeError("this build of ckksml-engine does not include its web client")
    path_dir = Path(path_dir)
    path_dir.mkdir(parents=True, exist_ok=True)
    (path_dir / "client.json").write_text(description, encoding="utf-8")
    for name in ENGINE_FILES:
        with resources.as_file(built / name) as source:
            shutil.copyfile(source, path_dir / name)
    with resources.as_file(resources.files(__package__) / "ckksml.js") as source:
        shutil.copyfile(source, path_dir / "ckksml.js")
    return path_dir
