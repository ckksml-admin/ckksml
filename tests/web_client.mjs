// Runs the web client in Node.js, as a page would, for test_web.py:
//     node web_client.mjs FOLDER ask      samples.json -> secret.bin, keys.bin, request.bin
//     node web_client.mjs FOLDER read     secret.bin, answer.bin -> result.json
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const [folder, action] = process.argv.slice(2);
const file = (name) => join(folder, name);
const { ModelClient } = await import(pathToFileURL(file("ckksml.js")));
const bytes = async (name) => new Uint8Array(await readFile(file(name)));
const settings = JSON.parse(await readFile(file("client.json"), "utf8"));
const wasm = await bytes("ckksml_engine_wasm_bg.wasm");

if (action === "ask") {
  const client = await ModelClient.create(settings, wasm);
  await writeFile(file("secret.bin"), client.secretKey());
  await writeFile(file("keys.bin"), client.evaluationKeys());
  await writeFile(file("request.bin"), client.encrypt(JSON.parse(await readFile(file("samples.json"), "utf8"))));
} else {
  const client = await ModelClient.create(settings, wasm, await bytes("secret.bin"));
  const answer = await bytes("answer.bin");
  let proba = null;
  try {
    proba = client.predictProba(answer);
  } catch {}
  const result = { raw: client.decrypt(answer), predict: client.predict(answer), proba };
  await writeFile(file("result.json"), JSON.stringify(result));
}
