"""Requests with many input vectors in one ciphertext (the ckksml-engine backend)."""

import numpy as np
import pytest
from sklearn.datasets import make_classification

import ckksml.sklearn as cs
from ckksml import CKKSParams
from ckksml.ckks.libraries import get_library
from ckksml.common.utils import next_pow2
from ckksml.deployment import FHEModelClient, FHEModelDev, FHEModelServer, _pack, _unpack
from ckksml.programs.core import FeatureMajorLayout

try:
    get_library("ckksml-engine").version()
except ImportError:
    pytest.skip("ckksml-engine is not installed", allow_module_level=True)

PARAMS = dict(ckks_params=CKKSParams(backend="ckksml-engine", security_level="none", ring_dim=4096))
MODELS = {
    "tree": lambda: cs.DecisionTreeClassifier(max_depth=3, random_state=0, **PARAMS),
    "forest": lambda: cs.RandomForestClassifier(n_estimators=3, max_depth=2, random_state=0, **PARAMS),
    "svc": lambda: cs.SVC(C=0.1, **PARAMS),
    "label": lambda: cs.LogisticRegression(fhe_output="label", **PARAMS),
    "network": lambda: cs.MLPClassifier((4,), max_iter=50, random_state=0, **PARAMS),
}


@pytest.fixture(scope="module")
def data():
    return make_classification(n_samples=400, n_features=6, n_informative=4, random_state=0)


def _save(name, data, path):
    model = MODELS[name]().fit(*data)
    model.compile(data[0])
    FHEModelDev(str(path), model).save()
    return model


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", MODELS)
def test_one_ciphertext_brings_every_input(name, data, tmp_path):
    model = _save(name, data, tmp_path)
    client, server = FHEModelClient(str(tmp_path), key_dir=str(tmp_path / "keys")), FHEModelServer(str(tmp_path))
    keys = client.get_serialized_evaluation_keys()
    client = FHEModelClient(str(tmp_path), key_dir=str(tmp_path / "keys"))       # the stored keys separate them too
    for n in (1, 5, 300):
        request = client.encrypt_serialize(data[0][:n])
        header, blobs = _unpack(request)
        layout = client.program.layout(client.slots, n_samples=n)
        inputs = layout.n_inputs(0)
        assert header["packed"] == (inputs > 1)
        if inputs > 1:
            assert header["group_sizes"][0] == max(1, -(-inputs * layout.period // client.lib.full_slots))
        assert len(blobs) == sum(header["group_sizes"])
        got = client.deserialize_decrypt(server.run(request, keys))
        np.testing.assert_allclose(got, model._raw_predict(data[0][:n], "simulate"), atol=1e-4)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", ["forest", "svc", "network"])
def test_inputs_repeat_with_the_period_of_the_layout(name, data):
    model = MODELS[name]().fit(*data)
    model.compile(data[0])
    slots = model.fhe_circuit_.context.slots
    for n in (1, 3, 64):
        layout = model.program_.layout(slots, n_samples=n)
        assert layout.period == next_pow2(layout.period) and slots % layout.period == 0
        if isinstance(layout, FeatureMajorLayout):
            assert n <= layout.period                       # the slots after the samples hold no result
            continue
        for v in layout.pack_group(model.program_.preprocess(data[0][:n]), 0):
            np.testing.assert_array_equal(v, np.resize(v[: layout.period], slots))


@pytest.mark.filterwarnings("ignore")
def test_the_server_refuses_other_packings(data, tmp_path):
    _save("svc", data, tmp_path)
    client, server = FHEModelClient(str(tmp_path)), FHEModelServer(str(tmp_path))
    keys = client.get_serialized_evaluation_keys()
    header, blobs = _unpack(client.encrypt_serialize(data[0][:2]))
    header.pop("n_blobs")
    for change, sent in [({"packed": False}, blobs), ({"group_sizes": [2]}, blobs * 2), ({"group_sizes": []}, []),
                         ({"group_sizes": [1, 1]}, blobs * 2)]:
        with pytest.raises(ValueError, match="packing layout"):
            server.run(_pack({**header, **change}, sent), keys)
    client.lib.keygen(client.meta["rotations"][:1])
    few = _pack({"kind": "evaluation_keys", "rotations": True, "backend": client.backend},
                client.lib.save_evaluation_keys())
    with pytest.raises(ValueError, match="no key to rotate"):
        server.run(_pack(header, blobs), few)


@pytest.mark.filterwarnings("ignore")
def test_a_request_with_one_ciphertext_for_each_input_still_works(data, tmp_path):
    _save("svc", data, tmp_path)
    client, server = FHEModelClient(str(tmp_path)), FHEModelServer(str(tmp_path))
    keys = client.get_serialized_evaluation_keys()
    packed = client.deserialize_decrypt(server.run(client.encrypt_serialize(data[0][:9]), keys))
    client = FHEModelClient(str(tmp_path), pack_inputs=False)
    keys = client.get_serialized_evaluation_keys()
    request = client.encrypt_serialize(data[0][:9])
    assert _unpack(request)[0]["group_sizes"] == [6]
    np.testing.assert_allclose(client.deserialize_decrypt(server.run(request, keys)), packed, atol=1e-4)
