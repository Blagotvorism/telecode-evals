// Entry point for Telecode Evals (`target: command`). Reads one example from stdin as JSON.
//
// * request mode (default): prints {"anthropic_request": ...} built by bot.ts; Telecode Evals
//   sends it in a Message Batch (or as a regular call with --fast). No API key is needed here.
// * answer mode with FAKE_LLM=1: answers by itself, without any model — used in CI.

import { buildRequest, fakeAnswer } from "./bot.ts";

async function readStdin(): Promise<string> {
  const chunks: Buffer[] = [];
  for await (const chunk of process.stdin) chunks.push(chunk as Buffer);
  return Buffer.concat(chunks).toString("utf8");
}

interface Item {
  id: string;
  input: string;
}

const payload = JSON.parse(await readStdin());

if ("item" in payload) {
  // request mode: {item, step, previous}
  const item: Item = payload.item;
  if (payload.step === 0) {
    console.log(JSON.stringify({ step: "answer", anthropic_request: buildRequest(String(item.input)) }));
  } else {
    console.log(JSON.stringify({ done: true, output: payload.previous[0].text }));
  }
} else if (process.env.FAKE_LLM === "1") {
  // answer mode: the example itself
  const item: Item = payload;
  console.log(JSON.stringify({ output: fakeAnswer(String(item.input)) }));
} else {
  console.error("answer mode needs FAKE_LLM=1; real calls go through request mode");
  process.exit(2);
}
