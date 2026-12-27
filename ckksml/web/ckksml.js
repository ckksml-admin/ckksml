// The client of a ckksml model in a web page: it creates the keys, encrypts the samples and decrypts the results.
//
//     import { ModelClient } from "./client/ckksml.js";
//     const client = await ModelClient.load();                    // reads client.json next to this file
//     await post("/keys", client.evaluationKeys());               // once
//     const answer = await post("/predict", client.encrypt([[5.1, 3.5, 1.4, 0.2]]));
//     client.predict(answer);                                     // ["setosa"]
//
// The bytes are those of ckksml.deployment, so the server is FHEModelServer. The secret key and the samples never leave
// the page. Creating keys takes a few seconds: run this module in a web worker to keep the page responsive.

import init, { Client, LinearClient } from "./ckksml_engine_wasm.js";

const MAGIC = new TextEncoder().encode("CKKSML1\n");

// ------------------------------------------------------------------------------------------------------- payloads
function pack(header, blobs) {
  const text = new TextEncoder().encode(JSON.stringify({ ...header, n_blobs: blobs.length }));
  const parts = [MAGIC, length(text.length), text];
  for (const blob of blobs) parts.push(length(blob.length), blob);
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}

function length(n) {
  const out = new Uint8Array(8);
  new DataView(out.buffer).setBigUint64(0, BigInt(n), true);
  return out;
}

function unpack(data) {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  let at = MAGIC.length;
  if (data.length < at || MAGIC.some((byte, i) => data[i] !== byte)) throw new Error("Not a ckksml payload");
  const next = () => {
    if (at + 8 > data.length) throw new Error("Truncated ckksml payload");
    const size = Number(view.getBigUint64(at, true));
    at += 8;
    if (size > data.length - at) throw new Error("Truncated ckksml payload");
    at += size;
    return data.subarray(at - size, at);
  };
  const header = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(next()));
  if (!Number.isInteger(header.n_blobs) || header.n_blobs < 0) throw new Error("Malformed ckksml payload");
  const blobs = [];
  for (let i = 0; i < header.n_blobs; i++) blobs.push(next());
  if (at !== data.length) throw new Error("Malformed ckksml payload: trailing bytes");
  return [header, blobs];
}

// ------------------------------------------------------------------------------------------------------- numbers
/** Rounds to the nearest integer, and halves to the even one, as NumPy. */
function rint(x) {
  const low = Math.floor(x);
  const rest = x - low;
  if (rest !== 0.5) return rest < 0.5 ? low : low + 1;
  return low % 2 === 0 ? low : low + 1;
}

const nextPower = (n) => 2 ** Math.ceil(Math.log2(n));
/** A missing value (null, undefined or an empty text) is NaN, as in Python, and not 0. */
const number = (x) => (x === null || x === undefined || x === "" ? NaN : Number(x));
const sum = (row) => row.reduce((a, b) => a + b, 0);
const argmax = (row) => row.reduce((best, x, i) => (x > row[best] ? i : best), 0);
const sigmoid = (x) => 0.5 * (1 + Math.tanh(0.5 * x));

function softmax(row) {
  const top = Math.max(...row);
  const powers = row.map((x) => Math.exp(x - top));
  const total = sum(powers);
  return powers.map((x) => x / total);
}

function shares(row, least = 1e-300) {
  const kept = row.map((x) => Math.max(x, 0));
  const total = Math.max(sum(kept), least);
  return kept.map((x) => x / total);
}

const both = (p) => [1 - p, p];

/** Probabilities of one sample from its decrypted values. */
const PROBABILITIES = {
  sigmoid: (row) => both(sigmoid(row[0])),
  binary_softmax: (row) => both(sigmoid(2 * row[0])),
  softmax,
  one_vs_rest: (row) => shares(row.map(sigmoid)),
  modified_huber: (row) => {
    const p = row.map((x) => (Math.min(Math.max(x, -1), 1) + 1) / 2);
    if (p.length === 1) return both(p[0]);
    const total = sum(p);
    return p.map((x) => (total === 0 ? 1 / p.length : x / total));
  },
  adaboost: (row) =>
    softmax(row.length === 2 ? [(row[0] - row[1]) / 2, (row[1] - row[0]) / 2] : row.map((x) => x / (row.length - 1))),
  clip: (row) => (row.length === 1 ? both(Math.min(Math.max(row[0], 0), 1)) : shares(row)),
  votes: (row) => shares(row.map(rint), 1),
  uniform_shares: (row) => (row.some((x) => x > 0) ? shares(row) : row.map(() => 1 / row.length)),
  bounded: (row) => row.map((x) => Math.min(Math.max(x, 0), 1)),
};

const FUNCTIONS = {
  identity: (x) => x,
  abs: Math.abs,
  exp: Math.exp,
  expm1: Math.expm1,
  log: Math.log,
  log10: Math.log10,
  log1p: Math.log1p,
  log2: Math.log2,
  sqrt: Math.sqrt,
  square: (x) => x * x,
};

/** The probability that a calibrator of scikit-learn gives to a score. */
function calibrate(c, x) {
  if (c.x === undefined) return 1 / (1 + Math.exp(c.slope * x + c.shift));
  const next = c.x.findIndex((v) => v >= x);
  if (next === 0) return c.y[0];
  if (next < 0) return c.y[c.y.length - 1];
  const part = (x - c.x[next - 1]) / (c.x[next] - c.x[next - 1]);
  return c.y[next - 1] + part * (c.y[next] - c.y[next - 1]);
}

/** Probabilities of one sample, from the name of a rule or from the combination of several. */
function probabilities(rule, row) {
  if (typeof rule === "string") return PROBABILITIES[rule](row);
  switch (rule.rule) {
    case "average": {
      const parts = rule.parts.map((p) => probabilities(p.proba, row.slice(...p.columns)));
      const total = sum(rule.weights);
      return parts[0].map((_, k) => sum(parts.map((p, i) => rule.weights[i] * p[k])) / total);
    }
    case "calibrated": {
      const folds = rule.folds.map(({ columns, positions, calibrators }) => {
        const scores = row.slice(...columns);
        const p = new Array(rule.classes).fill(0);
        positions.slice(0, scores.length).forEach((k, i) => {
          p[k + Number(rule.classes === 2)] = calibrate(calibrators[i], scores[i]);
        });
        if (rule.classes === 2) return both(p[1]);
        const total = sum(p);
        return p.map((x) => (total === 0 ? 1 / p.length : x / total));
      });
      return folds[0].map((_, k) => sum(folds.map((p) => p[k])) / folds.length);
    }
    case "outputs":
      return rule.parts.map((p) => probabilities(p.proba, row.slice(...p.columns)));
    case "chain":
      return reorder(rule.order, row.map(sigmoid));
    case "neighbours": {
      const votes = row.map((x) => Math.max(rint(x), 0));
      if (sum(votes) > 0) return shares(votes, 1);
      if (rule.outlier === null) throw new Error("a sample has no neighbours within the radius");
      return votes.map((_, k) => Number(k === rule.outlier));
    }
    default:
      throw new Error(`unknown rule ${rule.rule}`);
  }
}

/** The values of a chain of models, in the order of the outputs. */
function reorder(order, row) {
  const out = new Array(row.length);
  order.forEach((k, i) => (out[k] = row[i]));
  return out;
}

const fromScores = (row) => (row.length === 1 ? Number(row[0] > 0) : argmax(row));

/** Prediction of one sample from its decrypted values: the number of a class, a value, or several. */
function decide(rule, row) {
  switch (rule.rule) {
    case "class": {
      const scale = 10 ** (rule.digits ?? 0);
      const kept = rule.columns ? row.slice(...rule.columns) : row;
      const x = rule.digits === undefined ? kept : kept.map((v) => rint(v * scale) / scale);
      if (rule.threshold !== null) return Number(x[0] > rule.threshold);
      return rule.last ? x.lastIndexOf(Math.max(...x)) : argmax(x);
    }
    case "most_likely":
      return argmax(probabilities(rule.proba, row));
    case "votes": {
      const votes = new Array(rule.classes).fill(0);
      rule.columns.forEach((c, i) => (votes[fromScores(row.slice(...c))] += rule.weights[i]));
      return argmax(votes);
    }
    case "confidence": {
      if (rule.classes === 2) return Number(row[0] > 0);
      const [votes, trust] = [0, 0].map(() => new Array(rule.classes).fill(0));
      let pair = 0;
      for (let i = 0; i < rule.classes; i++) {
        for (let j = i + 1; j < rule.classes; j++, pair++) {
          trust[i] -= row[pair];
          trust[j] += row[pair];
          votes[row[pair] > 0 ? j : i]++;
        }
      }
      return argmax(votes.map((v, k) => v + trust[k] / (3 * (Math.abs(trust[k]) + 1))));
    }
    case "threshold": {
      const { proba, positive, threshold } = rule;
      const score = proba ? probabilities(proba, row)[positive] : positive === 0 ? -row[0] : row[0];
      return score >= threshold ? positive : 1 - positive;
    }
    case "nearest":
      return argmax(rule.codes.map((code) => -sum(code.map((c, k) => (row[k] - c) ** 2))));
    case "outputs":
      return rule.parts.map((p) => p.classes[fromScores(row.slice(...p.columns))]);
    case "chain":
      return reorder(rule.order, row.map((x) => Number(x > 0)));
    case "neighbours": {
      const votes = row.map(rint);
      if (sum(votes) !== 0) return argmax(votes);
      if (rule.outlier === null) throw new Error("a sample has no neighbours within the radius");
      return rule.outlier < 0 ? row.length : rule.outlier;
    }
    case "mean": {
      const count = rint(row[row.length - 1]);
      const y = rule.offset.map((shift, k) => (count === 0 ? NaN : row[k] / count + shift));
      return y.length === 1 ? y[0] : y;
    }
    case "closest": {
      if (!rule.tree) {
        const nearest = argmax(row.map((x) => -x));
        return rule.labels ? rule.labels[nearest] : nearest;
      }
      let node = rule.tree[0];
      while (node[0] !== null) node = rule.tree[row[node[0]] <= row[node[1]] ? node[0] : node[1]];
      return node[2];
    }
    case "inlier": {
      let score = row[0];
      if (rule.depth !== undefined) score = rule.depth === 0 ? -0.5 : -(2 ** (-score / rule.depth));
      return (rule.strict ? score > rule.threshold : score >= rule.threshold) ? 1 : -1;
    }
    case "density": {
      const x = rule.mean === null ? row[0] : row[0] + rule.mean * rint(row[row.length - 1]);
      if (!rule.count) return Math.log(Math.max(x, rule.floor)) + rule.log_norm;
      return Math.log(Math.max(rint(x), 0)) + rule.log_norm;
    }
    case "leaves":
      return rule.leaves.flatMap((leaves, tree) => leaves.map((leaf) => Number(rint(row[tree]) === leaf)));
    case "inverse": {
      const y = [decide(rule.of, row)].flat();
      const f = FUNCTIONS[rule.function] ?? ((x, k) => x * rule.scale[k] + rule.shift[k]);
      const out = y.map((x, k) => f(x, k));
      return out.length === 1 ? out[0] : out;
    }
  }
  if (rule.rule === "one_vs_one") {
    const votes = new Array(rule.classes).fill(0);
    let pair = 0;
    for (let i = 0; i < rule.classes; i++) {
      for (let j = i + 1; j < rule.classes; j++) votes[row[pair++] > 0 ? i : j]++;
    }
    return argmax(votes);
  }
  if (rule.rule === "median") {
    const order = row.map((_, i) => i).sort((a, b) => row[a] - row[b]);
    const half = 0.5 * sum(rule.weights);
    let weight = 0;
    return row[order.find((i) => (weight += rule.weights[i]) >= half) ?? order[order.length - 1]];
  }
  let y = rule.rule === "exp" ? row.map(Math.exp) : row;
  if (rule.offset) y = y.map((v, i) => v + rule.offset[i]);
  return y.length === 1 ? y[0] : y;
}

// ------------------------------------------------------------------------------------------------------- packing
/** Where the samples of a request go: `groups` of `perGroup` samples, `pack` and `read` for one group. */
function arrange(layout, slots, n, center) {
  const features = center.length;
  // the vectors may repeat their first `period` values in all the slots
  const grid = (perGroup, pack, read, period = slots) => ({
    perGroup,
    groups: Math.max(1, Math.ceil(n / perGroup)),
    pack,
    read,
    period,
  });
  const first = (vectors, count, step = 1) =>
    Array.from({ length: count }, (_, s) => vectors.map((v) => v[s * step]));

  const byFeature = () =>
    grid(
      slots,
      (rows) =>
        center.map((fill, f) => {
          const v = new Float64Array(slots).fill(fill);
          rows.forEach((row, s) => (v[s] = row[f]));
          return v;
        }),
      (vectors, count) => first(vectors, count),
      Math.min(nextPower(n), slots),
    );
  const bySample = () => {
    const block = nextPower(features);
    const perGroup = Math.floor(slots / block);
    return grid(
      perGroup,
      (rows) => {
        const v = new Float64Array(slots);
        for (let s = 0; s < perGroup; s++) v.set(rows[s] ?? center, s * block);
        return [v];
      },
      (vectors, count) => first(vectors, count, block),
    );
  };

  switch (layout.kind) {
    case "feature":
      return byFeature();
    case "sample":
      return bySample();
    case "auto": {
      // the rule of ckksml.programs.core.choose_layout: the server applies it too
      const [sample, feature] = [bySample(), byFeature()];
      const sampleWork = sample.groups * (1 + layout.outputs * (1 + Math.log2(nextPower(features)) / 4));
      return sample.groups === 1 || sampleWork < feature.groups * (features + layout.outputs) ? sample : feature;
    }
    case "pairs": {
      const perGroup = Math.max(1, Math.floor(slots / layout.size));
      return grid(
        perGroup,
        (rows) =>
          center.map((fill, f) => {
            const v = new Float64Array(slots).fill(fill);
            rows.forEach((row, q) => v.fill(row[f], q * layout.size, (q + 1) * layout.size));
            return v;
          }),
        (vectors, count) => first(vectors, count, layout.size),
      );
    }
    case "block": {
      const size = Math.min(nextPower(n), layout.max_samples);
      const { quantizer, trees } = layout;
      const inputs = (row) => (quantizer ? bitProducts(quantizer, row) : row);
      const padding = quantizer ? new Array(features * quantizer.masks.length).fill(0) : center;
      return grid(
        size,
        (rows) => {
          const values = rows.map(inputs);
          return padding.map((fill, k) => Float64Array.from({ length: slots }, (_, i) => values[i % size]?.[k] ?? fill));
        },
        (vectors, count) =>
          trees ? readTrees(trees, vectors, count, size, slots / size) : first(vectors, count),
        size,
      );
    }
    default:
      throw new Error(`unknown layout ${layout.kind}`);
  }
}

/** For each quantized feature and each mask, whether all the bits of the mask are 1. */
function bitProducts(quantizer, row) {
  const most = 2 ** quantizer.bits - 1;
  return row.flatMap((x, f) => {
    const q = Math.min(Math.max(rint((x - quantizer.lower[f]) / quantizer.step[f]), 0), most);
    return quantizer.masks.map((mask) => ((q & mask) === mask ? 1 : 0));
  });
}

/** The outputs of each tree, added here, or one column for each tree when there is no `base`. */
function readTrees(trees, vectors, count, size, blocks) {
  const perCiphertext = Math.floor(blocks / trees.leaves);
  return Array.from({ length: count }, (_, s) => {
    const row = trees.base ? [...trees.base] : [];
    const added = new Array(trees.outputs).fill(0);
    for (let t = 0; t < trees.count; t++) {
      const chunk = Math.floor(t / perCiphertext);
      const at = (t % perCiphertext) * trees.leaves * size + s;
      for (let j = 0; j < trees.outputs; j++) {
        const value = vectors[chunk * trees.outputs + j][at];
        if (trees.base) added[j] += value;
        else row.push(value);
      }
    }
    return trees.base ? row.map((base, j) => base + added[j]) : row;
  });
}

// ------------------------------------------------------------------------------------------------------- client
export class ModelClient {
  #settings;
  #engine;
  #keys;

  /** Use `ModelClient.load`. */
  constructor(settings, engine) {
    this.#settings = settings;
    this.#engine = engine;
  }

  /**
   * Reads `client.json` and creates a new secret key.
   * @param {object} [options]
   * @param {string | URL} [options.url] the folder that `save_web_client` wrote; by default, the one of this file
   * @param {Uint8Array} [options.secretKey] a key from `secretKey()`, instead of a new one
   */
  static async load({ url = import.meta.url, secretKey } = {}) {
    const base = new URL(url, import.meta.url);
    const get = async (name) => {
      const response = await fetch(new URL(name, base));
      if (!response.ok) throw new Error(`${name}: ${response.status} ${response.statusText}`);
      return response;
    };
    const settings = await (await get("client.json")).json();
    return ModelClient.create(settings, get("ckksml_engine_wasm_bg.wasm"), secretKey);
  }

  /** A client from the content of `client.json` and the WebAssembly module (a response, bytes or a module). */
  static async create(settings, wasm, secretKey) {
    if (settings.format !== 1) throw new Error("client.json was written by another version of ckksml");
    await init({ module_or_path: wasm });
    const e = settings.engine;
    if (e.kind === "linear") {
      const spec = Uint8Array.from(atob(e.spec), (c) => c.charCodeAt(0));
      return new ModelClient(settings, secretKey ? LinearClient.fromBytes(secretKey) : LinearClient.fromSpec(spec));
    }
    const shape = [e.ring_dim, e.depth, e.scale_bits, e.first_mod_bits, ...e.special_primes];
    if (e.security === 0) console.warn("This model was compiled for tests: its encryption does not protect the data");
    return new ModelClient(settings, new Client(...shape, e.security, secretKey));
  }

  /** The secret key, to store. Anyone who reads it can decrypt. */
  secretKey() {
    return this.#settings.engine.kind === "linear" ? this.#engine.toBytes() : this.#engine.secretKey();
  }

  /** The public keys that the server computes with. Send them once. */
  evaluationKeys() {
    const { engine, rotations, backend } = this.#settings;
    this.#keys ??= pack(
      { kind: "evaluation_keys", rotations: rotations.length > 0, bootstrapping: false, backend },
      [engine.kind === "linear" ? new Uint8Array() : this.#engine.evaluationKeys(
        Uint32Array.from(rotations, ([slots]) => slots), Uint32Array.from(rotations, ([, level]) => level))],
    );
    return this.#keys;
  }

  /** Encrypts samples, an array of rows of numbers. The result goes to `FHEModelServer.run`. */
  encrypt(samples) {
    const rows = this.#prepare(samples);
    const { engine, backend } = this.#settings;
    const header = { kind: "input", n: rows.length, backend };
    if (engine.kind === "linear") {
      const values = Float64Array.from(rows.flat());
      return pack({ ...header, group_sizes: [1] }, [this.#engine.encrypt(values, rows[0].length)]);
    }
    const layout = this.#layout(rows.length);
    const [blobs, sizes] = [[], []];
    let packed = false;
    for (let g = 0; g < layout.groups; g++) {
      const vectors = layout.pack(rows.slice(g * layout.perGroup, (g + 1) * layout.perGroup));
      packed = vectors.length > 1;
      const encrypted = packed
        ? this.#together(vectors, layout.period)
        : [this.#engine.encrypt(this.#full(vectors[0]))];
      sizes.push(encrypted.length);
      blobs.push(...encrypted);
    }
    return pack({ ...header, group_sizes: sizes, packed }, blobs);
  }

  /** Encrypts vectors that may repeat their first `period` values, in as few ciphertexts as possible. */
  #together(vectors, period) {
    const all = this.#engine.slots;
    const size = Math.max(period, all / nextPower(vectors.length));
    const values = new Float64Array(size * vectors.length);
    vectors.forEach((v, k) => {
      const start = v.subarray(0, period);
      for (let at = 0; at < size; at += period) values.set(start, k * size + at);
    });
    const bytes = this.#engine.encryptPacked(values, size);
    const each = bytes.length / Math.ceil((vectors.length * size) / all);
    return Array.from({ length: bytes.length / each }, (_, i) => bytes.subarray(i * each, (i + 1) * each));
  }

  /** The decrypted outputs of the model, one row for each sample. */
  decrypt(answer) {
    const [header, blobs] = unpack(answer instanceof Uint8Array ? answer : new Uint8Array(answer));
    const { engine, backend } = this.#settings;
    const { n, group_sizes: sizes } = header;
    const whole = (x) => Number.isInteger(x) && x >= 0;
    if (header.kind !== "output" || header.backend !== backend) throw new Error("Not a result of this model");
    if (!whole(n) || n < 1 || !Array.isArray(sizes) || !sizes.every(whole) || sum(sizes) !== blobs.length) {
      throw new Error("Malformed result");
    }
    if (engine.kind === "linear") {
      const scores = this.#engine.decrypt(blobs[0]);
      const columns = scores.length / n;
      return Array.from({ length: n }, (_, s) => Array.from(scores.subarray(s * columns, (s + 1) * columns)));
    }
    const layout = this.#layout(n);
    if (sizes.length !== layout.groups) throw new Error("Malformed result");
    const rows = [];
    let at = 0;
    sizes.forEach((size, g) => {
      const vectors = blobs.slice(at, (at += size)).map((b) => this.#engine.decrypt(b));
      rows.push(...layout.read(vectors, Math.min(layout.perGroup, n - g * layout.perGroup)));
    });
    return rows;
  }

  /** The predictions, as the model's `predict`: one for each sample, or an array when there are several outputs. */
  predict(answer) {
    const { predict, classes } = this.#settings;
    const y = this.decrypt(answer).map((row) => decide(predict, row));
    return classes ? y.map((k) => classes[k]) : y;
  }

  /** The probabilities of the classes, as the model's `predict_proba`; for several outputs, a list for each sample. */
  predictProba(answer) {
    const { proba } = this.#settings;
    if (proba === null) throw new Error("this model gives no probabilities");
    return this.decrypt(answer).map((row) => probabilities(proba, row));
  }

  /** Checks the samples, applies the client steps and clips to the ranges of the model. */
  #prepare(samples) {
    const { steps, lower, upper, clip, warn } = this.#settings.inputs;
    let rows = Array.from(samples, (row) => Array.from(row, number));
    for (const step of steps) rows = rows.map((row) => transform(step, row));
    if (rows.length === 0) throw new Error("there are no samples");
    for (const row of rows) {
      if (row.length !== lower.length) throw new Error(`Expected ${lower.length} features, got ${row.length}`);
      if (!row.every(Number.isFinite)) throw new Error("the samples have missing or infinite values");
    }
    if (!clip) return rows;
    const clipped = rows.map((row) => row.map((x, f) => Math.min(Math.max(x, lower[f]), upper[f])));
    const changed = clipped.filter((row, s) => row.some((x, f) => x !== rows[s][f])).length;
    if (changed && warn) {
      console.warn(`${changed} of ${rows.length} samples have values outside the range of the model and were clipped`);
    }
    return clipped;
  }

  #layout(n) {
    const { inputs, layout, engine } = this.#settings;
    const center = inputs.lower.map((low, f) => (low + inputs.upper[f]) / 2);
    return arrange(layout, engine.slots, n, center);
  }

  /** The vector repeated in every slot of the ring. */
  #full(vector) {
    const all = this.#engine.slots;
    if (vector.length === all) return vector;
    const out = new Float64Array(all);
    for (let at = 0; at < all; at += vector.length) out.set(vector, at);
    return out;
  }
}

/** Position of a value among categories, where null is a missing value; -1 for another value. */
const position = (categories, x) => categories.findIndex((c) => (c === null ? Number.isNaN(x) : c === x));

const oneAt = (k, length) => Array.from({ length }, (_, i) => Number(i === k));

function transform(step, row) {
  const width = (step.categories ?? step.values ?? step.factor)?.length ?? row.length;
  if (row.length !== width) throw new Error(`Expected ${width} features, got ${row.length}`);
  switch (step.step) {
    case "binarize":
      return row.map((x) => Number(x > step.threshold));
    case "one_hot":
      return row.flatMap((x, f) => oneAt(Math.min(Math.max(rint(x), 0), step.categories[f] - 1), step.categories[f]));
    case "one_hot_values":
      return row.flatMap((x, f) => {
        const k = position(step.categories[f], x);
        if (k < 0 && step.known_only) throw new Error(`Found unknown category ${x} in feature ${f}`);
        return oneAt(k, step.categories[f].length).filter((_, i) => i !== step.dropped[f]);
      });
    case "lookup":
      return row.flatMap((x, f) => {
        const k = position(step.categories[f], x);
        if (k < 0 && step.other === null) throw new Error(`Found unknown category ${x} in feature ${f}`);
        return (k < 0 ? step.other[f] : step.values[f][k]).map((v) => v ?? NaN);
      });
    case "impute": {
      const missing = step.missing === null ? Number.isNaN : (x) => x === step.missing;
      // a feature without a value had only missing values in the training, and is left out
      return row.flatMap((x, f) => (step.values[f] === null ? [] : missing(x) ? step.values[f] : x));
    }
    case "scale":
      return row.map((x, f) => x * step.factor[f] + step.shift[f]);
    case "function":
      return row.map((x) => FUNCTIONS[step.function](x));
    case "columns":
      return step.parts.flatMap(({ columns, steps }) => {
        if (columns.some((f) => f >= row.length)) throw new Error(`the samples have only ${row.length} features`);
        return steps.reduce((part, s) => transform(s, part), columns.map((f) => row[f]));
      });
    default:
      throw new Error(`unknown step ${step.step}`);
  }
}
