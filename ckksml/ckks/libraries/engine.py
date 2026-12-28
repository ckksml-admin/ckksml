"""ckksml-engine (https://github.com/enkando/ckksml-engine): the CKKS engine made for ckksml, experimental.

Linear models that return scores have their own instruction and do not come here (see ``ckksml.engine``). The other
models run on the engine's ciphertext operations, which differ from those of a general library in what they take: a
sum of products costs one relinearization and one rescaling, a weighted sum takes terms of any level, and encryption
uses the secret key, so a new ciphertext is half as large.

Every ciphertext of a level has exactly the scale of that level, as in the SEAL and Lattigo backends. The engine is
never chosen by default: it has had no external review.
"""

from __future__ import annotations

import importlib
import json
import os
import struct
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from ...common.utils import next_pow2
from ..backend import Backend, _is_const, _scalar_of
from ..params import CKKSParams
from ._cache import PlaintextCache
from .base import CKKSLibrary, LibraryContext

NAME = "ckksml-engine"
SECURITY = {"128_classic": 128, "192_classic": 192, "256_classic": 256, "none": None}
RING_DIMS = tuple(1 << k for k in range(12, 18))
#: the engine's primes have at most this many bits
MAX_SCALE_BITS = 50
_MAGIC = b"CKKSML-ENGINE1\n"
#: contexts of the instruction for linear models (``ckksml.engine.LinearContext``)
LINEAR_CLIENT, LINEAR_SERVER = b"CKKSML-ENGINE1-LINEAR-CLIENT\n", b"CKKSML-ENGINE1-LINEAR-SERVER\n"


def package():
    """The ckksml_engine package (ImportError with installation advice)."""
    try:
        return importlib.import_module("ckksml_engine")
    except ImportError as exc:
        raise ImportError(f"backend={NAME!r} needs the ckksml-engine package, which is experimental: "
                          "pip install ckksml-engine") from exc


@lru_cache(maxsize=256)
def _choose(rings: tuple[int, ...], depth: int, scale: int, first_mod: int, security: int | None):
    return package().ckks.choose(list(rings), depth, scale, first_mod, security)


class EngineLibrary(CKKSLibrary):
    name = NAME
    distribution = NAME
    supports_multiparty = True
    security_levels = frozenset(SECURITY)

    def load(self):
        module = package()
        if not hasattr(module.ckks.Context, "key_bytes"):
            raise ImportError("this version of ckksml needs a newer ckksml-engine: "
                              "pip install --upgrade ckksml-engine")
        threads = os.environ.get("CKKSML_NUM_THREADS")
        if threads:
            module.ckks.set_threads(int(threads))
        return module

    def version(self) -> str:
        return package().__version__

    def check_params(self, params: CKKSParams) -> None:
        super().check_params(params)
        unsupported = []
        if params.scaling_technique != "FLEXIBLEAUTO":
            unsupported.append(f"scaling_technique={params.scaling_technique!r} (the engine works like FLEXIBLEAUTO)")
        if params.key_switch_technique != "HYBRID":
            unsupported.append(f"key_switch_technique={params.key_switch_technique!r} (the engine uses HYBRID)")
        if params.num_large_digits is not None:
            unsupported.append("num_large_digits (the engine chooses it)")
        if params.secret_key_dist != "UNIFORM_TERNARY":
            unsupported.append(f"secret_key_dist={params.secret_key_dist!r}")
        if params.scaling_mod_size != "auto" and int(params.scaling_mod_size) > MAX_SCALE_BITS:
            unsupported.append(f"scaling_mod_size={params.scaling_mod_size} (at most {MAX_SCALE_BITS})")
        if params.batch_size is not None and params.batch_size & (params.batch_size - 1):
            unsupported.append(f"batch_size={params.batch_size} (a power of two)")
        if unsupported:
            raise ValueError(f"The {NAME} backend does not support " + "; ".join(unsupported)
                             + ". Use the default values, or backend='openfhe'.")

    def current_threads(self) -> int:
        return int(package().ckks.threads())

    def set_threads(self, n: int | None) -> None:
        package().ckks.set_threads(int(n or 0))

    def layout(self, params: CKKSParams, depth: int, scale: int) -> tuple[int, int, int] | None:
        """The secure parameters with the cheapest products: ring dimension, number of special primes, bits of each."""
        if params.ring_dim is not None:
            rings: tuple[int, ...] = (int(params.ring_dim),)
        else:
            rings = tuple(n for n in RING_DIMS if n >= 2 * int(params.batch_size or 1))
        return _choose(rings, int(depth), int(scale), int(params.first_mod_size), SECURITY[params.security_level])

    def ring_dim(self, params: CKKSParams, depth: int, scale: int) -> int | None:
        found = self.layout(params, depth, scale)
        return None if found is None else found[0]

    def new_context(self, params: CKKSParams, depth: int, scale: int,
                    bootstrap: dict[str, int] | None = None) -> EngineContext:
        found = self.layout(params, depth, scale)
        if found is None:
            raise ValueError(f"No secure {NAME} ring for depth={depth} and scale={scale} bits at security "
                             f"{params.security_level}")
        n, *special = found
        slots = int(params.batch_size or n // 2)
        if slots > n // 2:
            raise ValueError(f"batch_size={params.batch_size} is larger than N/2 = {n // 2}")
        return EngineContext(self, n, int(depth), int(scale), int(params.first_mod_size), special, slots,
                             SECURITY[params.security_level])

    def load_context(self, data: bytes, slots: int | None = None) -> LibraryContext:
        from ...engine import LinearContext

        if data.startswith(LINEAR_CLIENT):
            return LinearContext(self, spec=data[len(LINEAR_CLIENT):])
        if data.startswith(LINEAR_SERVER):
            return LinearContext(self, server=data[len(LINEAR_SERVER):])
        if not data.startswith(_MAGIC):
            raise ValueError("Not a ckksml-engine context")
        (size,) = struct.unpack_from("<Q", data, len(_MAGIC))
        start = len(_MAGIC) + 8
        h = json.loads(data[start:start + size])
        if "security" not in h:
            raise ValueError("These files do not say how secure their parameters are; save the model again")
        return EngineContext(self, int(h["ring_dim"]), int(h["depth"]), int(h["scale_bits"]), int(h["first_mod_bits"]),
                             [int(x) for x in h["special_primes"]], int(slots or h["slots"]), h["security"])


class EngineContext(LibraryContext):
    separate_rotation_keys = False
    packs_inputs = True

    def __init__(self, library: EngineLibrary, ring_dim: int, depth: int, scale_bits: int, first_mod_bits: int,
                 special_primes: Sequence[int], slots: int, security: int | None):
        self.library, self.security = library, security                    # bits; None in tests only
        self.ring_dim, self.depth, self.scale_bits = ring_dim, depth, scale_bits
        self.first_mod_bits, self.special_primes = first_mod_bits, tuple(special_primes)  # (count, bits of each)
        self.slots, self.full_slots = slots, ring_dim // 2
        if self.full_slots % slots:
            raise ValueError(f"slots={slots} must divide N/2 = {self.full_slots}")
        self.engine = package().ckks.Context(ring_dim, depth, scale_bits, first_mod_bits, *self.special_primes,
                                             security)       # it refuses parameters below this security
        self.evaluation_keys = None
        self.party = self.coordinator = None  # of a key shared by several data owners
        self.plaintexts = PlaintextCache()    # the constants of the model, kept from one prediction to the next

    def full(self, vec) -> np.ndarray:
        """A vector of ``slots`` values (zero-padded), repeated to fill the N/2 slots."""
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        if len(arr) > self.slots:
            raise ValueError(f"vector of length {len(arr)} does not fit in {self.slots} slots")
        v = np.zeros(self.slots)
        v[:len(arr)] = arr
        return np.tile(v, self.full_slots // self.slots) if self.slots < self.full_slots else v

    # ------------------------------------------------------------------ keys
    def estimate_key_bytes(self, n_rotations: int) -> int:
        depths = list(self.rotation_depths.values())
        levels = [self.depth - d for d in depths] if len(depths) == n_rotations else [self.depth] * int(n_rotations)
        stored = self.engine.key_bytes() + sum(map(self.engine.key_bytes, levels))
        return stored * 2 * 64 // 50                                           # both halves, in 64-bit words

    def estimate_ciphertext_bytes(self, depth: int) -> int:
        # one polynomial of 50-bit residues; the other is random and travels as its seed
        primes = int(depth) + -(-self.first_mod_bits // 50)
        return self.ring_dim * primes * 50 // 8

    def keygen(self, rotations: Sequence[int], packed_inputs: int = 1) -> None:
        """``packed_inputs``: also create the keys that separate this number of vectors (``encrypt_packed``)."""
        steps = self.key_steps(rotations, packed_inputs)
        self.secret_key = self.engine.secret_key()
        self.public_key = True                          # encryption uses the secret key; there is no public one
        self.evaluation_keys = self.engine.evaluation_keys(self.secret_key, steps)

    def key_steps(self, rotations: Sequence[int], packed_inputs: int = 1) -> list[tuple[int, int]]:
        """The rotations of the model and of ``unpack``, each with the highest level where it happens: its key has
        only the primes of that level."""
        levels = {int(r) % self.slots: self.depth - self.rotation_depths.get(int(r) % self.slots, 0)
                  for r in rotations}
        levels |= dict.fromkeys(self.unpacking_steps(packed_inputs), self.depth)
        levels.pop(0, None)
        return sorted(levels.items())

    # ------------------------------------------------------------------ multiparty keys (ckksml/multiparty.py)
    def mp_party_round1(self, seed: bytes, rotations: Sequence[int]) -> bytes:
        """Sample this party's share of the secret key; its first message to the server."""
        self.party, message = package().ckks.Party.new(self.engine, bytes(seed), self.key_steps(rotations))
        return message

    def mp_server_round1(self, seed: bytes, rotations: Sequence[int], messages: Sequence[bytes]) -> bytes:
        """Aggregate the parties' first messages (in party order); the answer to send to every party."""
        self.coordinator, answer = package().ckks.Coordinator.new(self.engine, bytes(seed), self.key_steps(rotations),
                                                                  [bytes(m) for m in messages])
        return answer

    def mp_party_round2(self, answer: bytes) -> bytes:
        """Read the server's answer (collective public key); this party's second message."""
        if self.party is None:
            raise RuntimeError("the first round of the multiparty keys has not been run")
        return self.party.answer(self.engine, bytes(answer))

    def mp_server_round2(self, messages: Sequence[bytes]) -> None:
        """Aggregate the second messages: the collective evaluation keys are installed."""
        if self.coordinator is None:
            raise RuntimeError("the first round of the multiparty keys has not been aggregated")
        self.evaluation_keys = self.coordinator.finish(self.engine, [bytes(m) for m in messages])
        self.coordinator = None

    def mp_decrypt_share(self, ct, target: int, flooding_bits: float) -> bytes:
        """This party's share of the switch of ``ct`` to the own key of party ``target``."""
        return self.party.share(self.engine, ct, int(target), float(flooding_bits))

    def mp_decrypt_combine(self, ct, shares: Sequence[bytes]):
        """``ct`` under the target party's own key, from every party's share."""
        return package().ckks.combine_shares(self.engine, ct, [bytes(s) for s in shares])

    # ------------------------------------------------------------------ client
    def encrypt(self, vec: np.ndarray):
        if self.party is not None:
            return self.party.encrypt(self.engine, self.full(vec))
        return self.engine.encrypt(self.secret_key, self.full(vec))

    def _packed_period(self, period: int, count: int) -> int:
        """The values of each vector when ``count`` of them, which repeat ``period`` values, travel together. Longer
        than needed when there is room, so that the rotations do not depend on the number of samples."""
        return max(int(period), self.full_slots // next_pow2(count))

    def unpacking_steps(self, count: int) -> list[int]:
        """The rotations that separate up to ``count`` vectors, for any number of samples."""
        return self.engine.unpacking_steps(self._packed_period(1, count), count)

    def encrypt_packed(self, vectors: Sequence[np.ndarray], period: int) -> list:
        """Encrypt vectors that may repeat their first ``period`` values, in as few ciphertexts as possible."""
        size = self._packed_period(period, len(vectors))
        return self.engine.encrypt_packed(self.secret_key,
                                          np.stack([np.resize(np.asarray(v, dtype=np.float64)[:period], size)
                                                    for v in vectors]))

    def unpack(self, cts: Sequence, period: int, count: int, wanted: Sequence[bool] | None = None) -> list:
        """One ciphertext for each of the ``count`` vectors of ``encrypt_packed`` (server side), or None for those not
        ``wanted``."""
        return self.engine.unpack(self.evaluation_keys, list(cts), self._packed_period(period, count), count,
                                  None if wanted is None else list(wanted))

    def decrypt(self, ct, length: int | None = None) -> np.ndarray:
        out = (self.engine.decrypt(self.secret_key, ct) if self.party is None else
               self.party.decrypt(self.engine, ct))
        return out[: self.slots if length is None else int(length)].copy()

    # ------------------------------------------------------------------ server
    def evaluator(self) -> EngineBackend:
        return EngineBackend(self)

    # ------------------------------------------------------------------ serialization
    def save_context(self) -> bytes:
        h = json.dumps({"ring_dim": self.ring_dim, "depth": self.depth, "scale_bits": self.scale_bits,
                        "first_mod_bits": self.first_mod_bits, "special_primes": self.special_primes,
                        "slots": self.slots, "security": self.security}).encode()
        return _MAGIC + struct.pack("<Q", len(h)) + h

    def save_public_key(self) -> bytes:
        return b""

    def save_secret_key(self) -> bytes:
        return self.secret_key.to_bytes()

    def load_keys(self, public_key: bytes, secret_key: bytes) -> None:
        self.secret_key, self.public_key = self.engine.load_secret_key(bytes(secret_key)), True

    def save_evaluation_keys(self) -> list[bytes]:
        return [self.evaluation_keys.to_bytes()]

    def load_evaluation_keys(self, blobs: Sequence[bytes]) -> None:
        self.evaluation_keys = self.engine.load_evaluation_keys(bytes(blobs[0]))

    def save_ciphertext(self, ct) -> bytes:
        return ct.to_bytes()

    def load_ciphertext(self, data: bytes):
        return self.engine.load_ciphertext(bytes(data))

    def key_sizes(self) -> dict[str, int]:
        products = self.engine.key_bytes()
        rotations = sum(self.engine.key_bytes(level) for _, level in self.evaluation_keys.steps())
        out = {"relin_key_bytes": products, "public_key_bytes": 0, "eval_keys_bytes": products + rotations}
        if rotations:
            out["rotation_keys_bytes"] = rotations
        return out


class PendingSum:
    """A sum that is not computed yet: products of ciphertexts, ciphertexts with public weights (numbers or encoded
    vectors), all computed one level above ``level``, then ciphertexts at ``level`` with a sign, and a number."""

    __slots__ = ("level", "pairs", "terms", "weights", "added", "number", "value", "used")

    def __init__(self, level: int):
        self.level = level
        self.pairs, self.terms, self.weights, self.added = [], [], [], []
        self.number = 0.0
        self.value = None      # the recorded value, once an operation needs it
        self.used = False      # whether another sum has taken its terms

    def fits(self, level: int, sign: float) -> bool:
        """Whether the terms can move to a sum with this level."""
        if self.value is not None or self.used:      # its value is there, or will be needed more than once
            return False
        if sign != 1.0 and (self.pairs or any(not isinstance(w, float) for w in self.weights)):
            return False
        # numbers can weight ciphertexts of any higher level; products and vectors belong to one level
        numbers_only = not self.pairs and not self.added and all(isinstance(w, float) for w in self.weights)
        return self.level == level or numbers_only


class EngineBackend(Backend):
    """Runs a program on the engine's ciphertexts (server side: needs only the evaluation keys).

    The engine computes a whole sum of products and weighted ciphertexts for the price of one relinearization and one
    rescaling. So products and sums stay pending until another operation needs their value.

    Nothing is computed before ``ready``: the operations are recorded, and the engine then runs together those that do
    not depend on one another. The results have the same bits as one operation after the other.
    """

    name = "execute"
    sums_of_products = True

    def __init__(self, ctx: EngineContext, max_cache_bytes: int | None = None):
        super().__init__(ctx.slots)
        self.ctx, self.engine = ctx, ctx.engine
        self._cache = ctx.plaintexts if max_cache_bytes is None else PlaintextCache(max_cache_bytes)
        self._record()

    def _record(self):
        """Start a new program."""
        self.program = package().ckks.Program(self.engine)
        self._lowered: dict = {}     # (id of a value, level) -> the value, and the same one at that level
        keys = self.ctx.evaluation_keys
        self._key_levels = {} if keys is None else dict(keys.steps())

    def _at(self, ct, level: int):
        """``ct`` at a level, computed once however many products take it there."""
        if ct.level == level:
            return ct
        key = (id(ct), level)
        if key not in self._lowered:
            self._lowered[key] = ct, self.program.sum([], [ct], [1.0], level + 1)
        return self._lowered[key][1]

    @staticmethod
    def level(ct) -> int:
        return ct.level

    def _plain(self, value: np.ndarray, level: int):
        """An encoded vector, cached by identity."""
        key = (id(value), level)
        pt = self._cache.get(key, value)
        if pt is None:
            self.ops["encode"] += 1
            pt = self.engine.encode(self.ctx.full(value), level)
            self._cache.put(key, pt, pt.nbytes, value)
        return pt

    @staticmethod
    def _constant(c):
        s = _scalar_of(c)
        return float(s) if s is not None else np.asarray(c, dtype=np.float64)

    # ---- pending sums -------------------------------------------------------------------------
    def _value(self, x):
        """The recorded value of ``x``, which is no longer a pending sum."""
        if not isinstance(x, PendingSum):
            return x
        if x.value is None:
            pairs = [(self._at(a, x.level + 1), self._at(b, x.level + 1)) for a, b in x.pairs]
            out = self.program.sum(pairs, x.terms, x.weights, x.level + 1)
            for ct, sign in x.added:
                out = self.program.add(out, ct) if sign == 1.0 else self.program.sub(out, ct)
            x.value = out if x.number == 0.0 else self.program.add_number(out, x.number)
            x.pairs = x.terms = x.weights = x.added = None
        return x.value

    def ready(self, values):
        """The ciphertexts of ``values``: here the engine computes. Values from before cannot be used afterwards."""
        values = [self._value(v) for v in values]
        results = self.program.run(self.ctx.evaluation_keys, values)
        self._record()
        return results

    def _signed_sum(self, values):
        """The sum of ``sign * x`` over pairs ``(x, sign)``."""
        level = min(x.level for x, _ in values)
        out = PendingSum(level)
        # decided before any term moves: in x + x, both do
        moves = [isinstance(x, PendingSum) and x.fits(level, sign) for x, sign in values]
        for (x, sign), move in zip(values, moves):
            if move:
                x.used = True
                out.pairs += x.pairs
                out.terms += x.terms
                out.weights += x.weights if sign == 1.0 else [-w for w in x.weights]
                out.added += [(ct, s * sign) for ct, s in x.added]
                out.number += sign * x.number
                continue
            ct = self._value(x)
            if ct.level == level:
                out.added.append((ct, sign))
            else:                       # the division of this sum also brings it to the level
                out.terms.append(ct)
                out.weights.append(sign)
        if out.pairs or out.terms:
            return out
        out.added.sort(key=lambda term: -term[1])
        (acc, sign), *rest = out.added
        acc = acc if sign == 1.0 else self.program.neg(acc)
        for ct, sign in rest:
            acc = self.program.add(acc, ct) if sign == 1.0 else self.program.sub(acc, ct)
        return acc

    # ---- primitives ---------------------------------------------------------------------------
    def add(self, a, b):
        self.ops["add"] += 1
        if not _is_const(b):
            return self._signed_sum([(a, 1.0), (b, 1.0)])
        c = self._constant(b)
        if isinstance(c, np.ndarray):
            a = self._value(a)
            return self.program.add_plain(a, self._plain(c, a.level))
        if c == 0.0:
            return a
        if isinstance(a, PendingSum) and a.fits(a.level, 1.0):
            out = self._signed_sum([(a, 1.0)])
            out.number += c
            return out
        return self.program.add_number(self._value(a), c)

    def sub(self, a, b):
        if not _is_const(b):
            self.ops["add"] += 1
            return self._signed_sum([(a, 1.0), (b, -1.0)])
        c = self._constant(b)
        if not isinstance(c, np.ndarray):
            return self.add(a, -c)
        self.ops["add"] += 1
        a = self._value(a)
        return self.program.sub_plain(a, self._plain(c, a.level))

    def sum(self, values):
        values = list(values)
        if len(values) == 1:
            return values[0]
        self.ops["add"] += len(values) - 1
        return self._signed_sum([(v, 1.0) for v in values])

    def neg(self, a):
        return self.program.neg(self._value(a))

    def mul(self, a, b):
        self.ops["mul"] += 1
        a = self._value(a)
        if not _is_const(b):
            self.ops["mul_ct"] += 1
            b = self._value(b)
            out = self._pending(min(a.level, b.level))
            out.pairs.append((a, b))
            return out
        c = self._constant(b)
        if not isinstance(c, np.ndarray) and c in (1.0, -1.0):
            return a if c == 1.0 else self.program.neg(a)
        out = self._pending(a.level)
        out.terms.append(a)
        out.weights.append(self._plain(c, a.level) if isinstance(c, np.ndarray) else c)
        return out

    @staticmethod
    def _pending(level: int) -> PendingSum:
        """A sum computed at ``level``."""
        if level == 0:
            raise ValueError("the computation is deeper than its parameters allow")
        return PendingSum(level - 1)

    def wsum(self, values, weights, bias=None):
        self.ops["wsum"] += 1
        values = [self._value(v) for v in values]
        out = self._pending(min(v.level for v in values))
        out.terms, out.weights = values, [float(w) for w in weights]
        return out if bias is None else self.add(out, bias)

    def rotate(self, a, k):
        k = int(k) % self.slots
        if k == 0:
            return a
        self.rotations.add(k)
        self.ops["rotate"] += 1
        a = self._value(a)
        # the key has the level that the depth analysis found; a value can only be higher when it consumed less
        return self.program.rotate(self._at(a, min(a.level, self._key_levels.get(k, a.level))), k)
