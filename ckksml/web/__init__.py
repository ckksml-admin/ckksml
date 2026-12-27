"""The client of a compiled model as a web page: keys, encryption and decryption in the browser.

    save_web_client(model, "site/client/")

writes a folder to serve with the page: ``client.json``, the public description of what the client does,
``ckksml.js`` and the WebAssembly client of ckksml-engine. The page sends to the server the same bytes as
``FHEModelClient``, so the server is ``FHEModelServer``. ``client.json`` is public: like ``client.zip``, it holds the
input ranges and the packing, and no weights, thresholds, leaf values or training samples.

Only models compiled with ``backend="ckksml-engine"`` have this client. Steps that cannot be described, such as a
fitted transformer that runs on the client, are refused.
"""

from __future__ import annotations

import base64
import json
import shutil
from importlib import resources
from pathlib import Path

import numpy as np

from .. import engine
from ..deployment import _packed_inputs
from ..programs.core import Binarizer, OneHot
from ..programs.kernel import KernelProgram
from ..programs.linear import LinearProgram
from ..programs.mlp import NNProgram
from ..programs.mlp_packed import PackedMLPProgram
from ..programs.quadratic import QuadraticProgram
from ..programs.trees import TreeProgram
from ..sklearn.dummy import ConstantProgram
from ..sklearn.isotonic import IsotonicProgram
from ..sklearn.neighbors import KNNProgram
from ..sklearn.transformers import PipelineProgram, TransformProgram

FORMAT = 1
ENGINE_FILES = ("ckksml_engine_wasm.js", "ckksml_engine_wasm_bg.wasm")


def _values(x) -> list[float]:
    return np.asarray(x, dtype=np.float64).reshape(-1).tolist()


# ------------------------------------------------------------------------------------------ the clear steps
def _steps(transform) -> list[dict]:
    """The client steps before clipping."""
    if transform is None:
        return []
    if type(transform) is Binarizer:
        return [{"step": "binarize", "threshold": transform.threshold}]
    if type(transform) is OneHot:
        return [{"step": "one_hot", "categories": transform.n_categories}]
    raise ValueError(f"the client step {type(transform).__name__} cannot run in a web page")


def _classes(columns: int, threshold: float, **more) -> dict:
    """The class with the largest value, or whether the only value is above a threshold."""
    return {"rule": "class", "threshold": threshold if columns == 1 else None, **more}


def _linear_output(p: LinearProgram) -> tuple[dict, str | None]:
    score = p.output == "score"
    if p.task != "classification":
        return {"rule": "exp" if score and p.inverse_link == "exp" else "value"}, None
    proba = "clip" if p.output == "proba" else None
    if score:
        rule = getattr(p, "proba_rule", "default")
        proba = {"none": None, "modified_huber": rule, "binary_softmax": rule}.get(rule, "sigmoid")
        if p.n_out > 1 and rule != "modified_huber" and proba is not None:
            proba = "softmax" if p.multinomial else "one_vs_rest"
    return _classes(p.n_out, 0.0 if score else 0.5), proba


def _tree_output(p: TreeProgram) -> tuple[dict, str | None]:
    post, clear = p.spec.post, p.output in ("per_tree", "score")
    if post == "leaf_index":
        raise ValueError("the leaves of a tree embedding cannot be read in a web page")
    if post == "weighted_median":
        return {"rule": "median", "weights": _values(p.spec.post_args["weights"])}, None
    if p.spec.task == "regression":
        return {"rule": "value"}, None
    proba = {"score": post, "per_tree": post, "proba": "clip"}.get(p.output)
    if clear and post not in ("adaboost", "sigmoid", "softmax"):
        proba = "clip"
    return _classes(p.n_out, 0.0 if clear else 0.5, **({"digits": 6} if clear else {})), proba


def _output(p) -> tuple[dict, str | None]:
    """How predictions and probabilities come from the decrypted values."""
    kind = type(p)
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
    if kind is LinearProgram:
        packing = p._packing()
        if packing == "auto":
            return {"kind": "auto", "outputs": p.n_out}
        return {"kind": packing}
    if kind in (NNProgram, QuadraticProgram, ConstantProgram, IsotonicProgram, TransformProgram):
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
            columns = p.spec.post == "weighted_median"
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
    if getattr(program, "returns_labels", False):
        raise ValueError("models with several outputs cannot run in a web page yet")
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
    return {"format": FORMAT, "model": type(model).__name__, "backend": context.library.name,
            "backend_version": context.library.version(), "engine": settings, "rotations": [int(r) for r in rotations],
            "inputs": {"steps": steps, "lower": _values(box.lo), "upper": _values(box.hi), "clip": bool(clip),
                       "warn": not program.clip_is_exact},
            "layout": layout, "predict": predict, "proba": proba,
            "classes": None if classes is None or predict["rule"] not in ("class", "one_vs_one")
            else np.asarray(classes).tolist()}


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
