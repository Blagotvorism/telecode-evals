// A tiny "bot": answers questions about a fictional coffee shop from a small knowledge base.
// The production code and the evaluation use the same functions: buildRequest() and fakeAnswer().
// Only erasable TypeScript syntax is used, so Node.js 23.6+ runs this file without a build step.

export interface Fact {
  id: string;
  text: string;
  keywords: string[];
}

export const KNOWLEDGE: Fact[] = [
  { id: "hours", text: "Northwind Coffee is open from 7:00 to 20:00 on weekdays and from 9:00 to 18:00 on weekends.", keywords: ["open", "opening", "hours", "time", "weekdays", "weekends", "close"] },
  { id: "wifi", text: "Free Wi-Fi is available; the network name is NorthwindGuest.", keywords: ["wi-fi", "wifi", "internet", "network", "password"] },
  { id: "milk", text: "Oat, soy and almond milk are available at no extra cost.", keywords: ["milk", "oat", "soy", "almond", "vegan"] },
  { id: "pets", text: "Dogs are welcome on the terrace but not inside the café.", keywords: ["dog", "dogs", "pet", "pets", "animal"] },
  { id: "card", text: "The loyalty card gives one free drink after nine paid drinks.", keywords: ["loyalty", "card", "free", "stamp", "bonus"] },
  { id: "decaf", text: "Every espresso drink can be made with decaf beans.", keywords: ["decaf", "caffeine", "espresso"] },
  { id: "address", text: "The café is at 12 Harbour Street, next to the ferry terminal.", keywords: ["address", "where", "street", "located", "location", "ferry", "terminal"] },
  { id: "pay", text: "Cards and phone payments are accepted; cash is not accepted.", keywords: ["pay", "payment", "payments", "cash", "phone", "card", "cards"] },
];

export interface ClaudeRequest {
  model: string;
  max_tokens: number;
  system: string;
  messages: { role: "user"; content: string }[];
  output_config: { effort: string };
}

const SYSTEM =
  "You are the assistant of Northwind Coffee. Answer only from the facts given. " +
  "If the facts do not contain the answer, say that you do not know. Answer in one or two sentences.";

const STOPWORDS = new Set(["the", "and", "can", "you", "what", "how", "does", "there", "with", "are", "for", "have"]);

function words(text: string): string[] {
  return (text.toLowerCase().match(/[\p{L}\p{N}-]+/gu) ?? []).filter((w) => !STOPWORDS.has(w));
}

/** The facts that share the most words with the question. */
export function findFacts(question: string, limit = 2): Fact[] {
  const asked = new Set(words(question).filter((w) => w.length > 2).map((w) => w.replace(/s$/, "")));
  for (const w of words(question)) asked.add(w);
  return KNOWLEDGE.map((fact) => ({
    fact,
    score:
      words(fact.text).filter((w) => asked.has(w)).length +
      2 * fact.keywords.filter((w) => asked.has(w)).length,
  }))
    .filter((entry) => entry.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, limit)
    .map((entry) => entry.fact);
}

/** The request the bot sends to Claude — built by the same code in production and in evals. */
export function buildRequest(question: string, model = "claude-haiku-5-5"): ClaudeRequest {
  const facts = findFacts(question);
  const context = facts.length ? facts.map((f) => `- ${f.text}`).join("\n") : "- (no matching facts)";
  return {
    model,
    max_tokens: 1024,
    system: SYSTEM,
    messages: [{ role: "user", content: `Facts:\n${context}\n\nQuestion: ${question}` }],
    output_config: { effort: "low" },
  };
}

/** Deterministic answer without a model (FAKE_LLM=1): the best matching fact. */
export function fakeAnswer(question: string): string {
  const [best] = findFacts(question, 1);
  return best ? best.text : "I do not know.";
}
