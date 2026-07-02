import OpenAI from "openai";
import type { Persona, Message, DebateState } from "./types.js";

const OLLAMA_BASE_URL = process.env.OLLAMA_URL ?? "http://localhost:11434/v1";
const MODEL = process.env.OLLAMA_MODEL ?? "llama3.2";

const client = new OpenAI({
  baseURL: OLLAMA_BASE_URL,
  apiKey: "ollama", // Ollama ignores this but the client requires a value
});

const COLORS = ["#4f8ef7", "#e25c5c", "#4caf7d", "#f0a832", "#9b59b6", "#1abc9c", "#e67e22"];

export async function* runDebate(
  topic: string,
  rounds: number,
  agentCount: number,
  mode: "unanimous" | "majority" | "discussion",
  language: string,
  questionStream: AsyncGenerator<string>
): AsyncGenerator<Message> {
  const state: DebateState = {
    topic,
    personas: [],
    history: [],
    round: 0,
    phase: "init",
    votes: {},
    userQuestions: [],
  };

  yield sys(`Thema empfangen: "${topic}". Der Moderator wählt ${agentCount} Perspektiven aus...`);

  const personasRaw = await createPersonas(topic, agentCount, language);
  state.personas = personasRaw.map((p, i) => ({
    ...p,
    id: `agent-${i}`,
    color: COLORS[i % COLORS.length],
  }));

  yield { type: "personas", content: JSON.stringify(state.personas), timestamp: Date.now() };
  yield sys(`${agentCount} Perspektiven festgelegt. Diskussion startet — ${rounds} Runden.`);
  state.phase = "discussion";

  for (let r = 1; r <= rounds; r++) {
    state.round = r;
    yield sys(`--- Runde ${r} von ${rounds} ---`);

    const question = await drainOneQuestion(questionStream, state);
    if (question) {
      yield sys(`Moderator bringt Nutzerfrage ein: "${question}"`);
      state.history.push({ role: "user", content: `[Zuschauerfrage] ${question}` });
    }

    for (const persona of state.personas) {
      const response = await agentSpeak(persona, state, r, rounds, language);
      state.history.push({ role: "assistant", content: response, personaId: persona.id });
      yield {
        type: "message",
        personaId: persona.id,
        personaName: persona.name,
        color: persona.color,
        content: response,
        timestamp: Date.now(),
      };
    }
  }

  if (mode === "discussion") {
    yield sys("--- Diskussion abgeschlossen (kein Abstimmungsmodus) ---");
    yield { type: "done", content: "", timestamp: Date.now() };
    return;
  }

  state.phase = "voting";
  yield sys(`--- Abstimmung (${mode === "unanimous" ? "Einstimmig" : "Mehrheitsmäßig"}) ---`);

  for (const persona of state.personas) {
    const vote = await agentVote(persona, state, language);
    state.votes[persona.id] = vote.vote;
    yield {
      type: "vote",
      personaId: persona.id,
      personaName: persona.name,
      color: persona.color,
      content: `**${vote.vote.toUpperCase()}** — ${vote.reason}`,
      timestamp: Date.now(),
    };
  }

  yield { type: "result", content: tallyVotes(state.votes, state.personas, mode), timestamp: Date.now() };
  yield { type: "done", content: "", timestamp: Date.now() };
}

async function createPersonas(topic: string, count: number, language: string): Promise<Omit<Persona, "id" | "color">[]> {
  const res = await client.chat.completions.create({
    model: MODEL,
    max_tokens: 1000,
    messages: [
      {
        role: "user",
        content: `You are a debate organizer. For the topic "${topic}", choose ${count} diverse, thematically fitting perspectives. All names, roles, and descriptions must be written in ${language}.

Respond ONLY with a valid JSON array — no text before or after:
[
  {"name": "Name", "role": "Short role description", "description": "What this perspective represents (1-2 sentences)"},
  ...
]`,
      },
    ],
  });

  const text = res.choices[0]?.message?.content ?? "";
  const match = text.match(/\[[\s\S]*\]/);
  if (!match) throw new Error(`Personas konnten nicht geparst werden. Antwort: ${text.slice(0, 200)}`);
  return JSON.parse(match[0]);
}

async function agentSpeak(
  persona: Persona,
  state: DebateState,
  round: number,
  totalRounds: number,
  language: string
): Promise<string> {
  const historyText = state.history
    .slice(-12)
    .map((h) => {
      const name = h.personaId
        ? state.personas.find((p) => p.id === h.personaId)?.name ?? "?"
        : "Moderator";
      return `${name}: ${h.content}`;
    })
    .join("\n\n");

  const res = await client.chat.completions.create({
    model: MODEL,
    max_tokens: 300,
    messages: [
      {
        role: "system",
        content: `You are ${persona.name} — ${persona.role}. ${persona.description} Keep your contributions short (2-4 sentences). Reference other participants when possible. Always respond in ${language}.`,
      },
      {
        role: "user",
        content: `Thema: "${state.topic}" | Runde ${round}/${totalRounds}\n\nBisheriger Verlauf:\n${historyText || "(Du bist der erste)"}\n\nDein Beitrag:`,
      },
    ],
  });

  return res.choices[0]?.message?.content ?? "";
}

async function agentVote(
  persona: Persona,
  state: DebateState,
  language: string
): Promise<{ vote: string; reason: string }> {
  const historyText = state.history
    .map((h) => {
      const name = h.personaId
        ? state.personas.find((p) => p.id === h.personaId)?.name ?? "?"
        : "Moderator";
      return `${name}: ${h.content}`;
    })
    .join("\n\n");

  const res = await client.chat.completions.create({
    model: MODEL,
    max_tokens: 150,
    messages: [
      {
        role: "system",
        content: `Du bist ${persona.name} — ${persona.role}. ${persona.description}`,
      },
      {
        role: "user",
        content: `Topic: "${state.topic}"\n\nDiscussion:\n${historyText}\n\nDo you agree with the topic or reject it? Write the reason in ${language}.\n\nRespond ONLY with valid JSON:\n{"vote": "Yes" or "No", "reason": "Short reason (1 sentence)"}`,
      },
    ],
  });

  const text = res.choices[0]?.message?.content ?? "{}";
  const match = text.match(/\{[\s\S]*\}/);
  if (!match) return { vote: "Enthaltung", reason: "Keine Angabe" };
  try {
    return JSON.parse(match[0]);
  } catch {
    return { vote: "Enthaltung", reason: "Parse-Fehler" };
  }
}

function tallyVotes(
  votes: Record<string, string>,
  personas: Persona[],
  mode: "unanimous" | "majority"
): string {
  const counts: Record<string, number> = {};
  for (const v of Object.values(votes)) counts[v] = (counts[v] ?? 0) + 1;

  const total = personas.length;
  const summary = Object.entries(counts).map(([v, c]) => `${v}: ${c}/${total}`).join(", ");

  if (mode === "unanimous") {
    const allSame = new Set(Object.values(votes)).size === 1;
    return allSame
      ? `Einstimmig: ✅ ${Object.values(votes)[0]}`
      : `Einstimmig: ❌ Kein Konsens (${summary})`;
  } else {
    const [winner] = Object.entries(counts).sort((a, b) => b[1] - a[1]);
    return winner[1] > total / 2
      ? `Mehrheitsentscheid: ✅ ${winner[0]} (${summary})`
      : `Mehrheitsentscheid: ❌ Keine klare Mehrheit (${summary})`;
  }
}

async function drainOneQuestion(
  stream: AsyncGenerator<string>,
  state: DebateState
): Promise<string | null> {
  if (state.userQuestions.length > 0) return state.userQuestions.shift() ?? null;
  const result = await Promise.race([
    stream.next(),
    new Promise<null>((r) => setTimeout(() => r(null), 50)),
  ]);
  if (result && typeof result === "object" && "value" in result && result.value) {
    return result.value as string;
  }
  return null;
}

function sys(content: string): Message {
  return { type: "system", content, timestamp: Date.now() };
}
