// Telecode Evals entry point for a Node.js / TypeScript project (`target: command`).
//
// Copy this file to `evals/eval-entry.ts` in your project and fill in the two TODOs.
// It must call the SAME code as production (prompt building, retrieval, routing) and skip
// Telegram, the database and payments. Node.js 23.6+ runs it without a build step:
//
//   target:
//     type: command
//     command: ["node", "evals/eval-entry.ts"]
//     mode: request          # default: you build the request, Telecode Evals sends it in a batch
//
// Protocol (stdin -> stdout, one JSON object each):
//   request mode: stdin {item, step, previous}
//     -> {"anthropic_request": {...}}          ask Claude (sent in a Message Batch, or --fast)
//     -> {"done": true, "output": ...}         finished (e.g. after the last step)
//   answer mode:  stdin = the example itself
//     -> {"output": ..., "usage": [{"model", "input_tokens", "output_tokens"}]}  or plain text
// Never put temperature/top_p/top_k into the request, and never end with an assistant message.

interface Example {
  id: string;
  input: unknown;
  context?: string | string[];
  meta?: Record<string, unknown>;
}

interface StepResult {
  step: string;
  text: string;
  status: string;
}

async function readStdin(): Promise<string> {
  const chunks: Buffer[] = [];
  for await (const chunk of process.stdin) chunks.push(chunk as Buffer);
  return Buffer.concat(chunks).toString("utf8");
}

// TODO 1: import your production code, e.g.
// import { buildClassifierRequest } from "../src/classifier.ts";
function buildRequest(example: Example): Record<string, unknown> {
  return {
    model: "claude-haiku-5-5",
    max_tokens: 1024,
    system: "TODO: the production system prompt",
    messages: [{ role: "user", content: String(example.input) }],
    output_config: { effort: "low" },
  };
}

// TODO 2: post-process the model answer like production does (parse JSON, map labels...).
function finish(previous: StepResult[]): unknown {
  return previous[previous.length - 1]?.text ?? "";
}

const payload = JSON.parse(await readStdin());

if ("item" in payload) {
  const example: Example = payload.item;
  const previous: StepResult[] = payload.previous;
  if (payload.step === 0) {
    console.log(JSON.stringify({ step: "main", anthropic_request: buildRequest(example) }));
  } else {
    console.log(JSON.stringify({ done: true, output: finish(previous) }));
  }
} else {
  // answer mode, e.g. FAKE_LLM=1 in CI: answer without any model call
  const example: Example = payload;
  console.log(JSON.stringify({ output: `TODO: deterministic answer for ${example.id}` }));
}
