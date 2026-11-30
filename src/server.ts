import express from "express";
import path from "path";
import { fileURLToPath } from "url";
import { JUDGE_MODEL, MODEL, runDebate } from "./debate.js";
import {
  createSession,
  deleteSession,
  exportFilename,
  finishSession,
  isValidId,
  listSessions,
  loadSession,
  recordMessage,
  toMarkdown,
} from "./sessions.js";
import type { DebateMode, DebateOptions, Message } from "./types.js";

const app = express();
const __dirname = path.dirname(fileURLToPath(import.meta.url));

app.use(express.json());
app.use(express.static(path.join(__dirname, "../public")));

// question queues, stop flags and SSE clients keyed by debate id
const questionQueues = new Map<string, string[]>();
const stopRequests = new Set<string>();
const skipRequests = new Set<string>();
const sseClients = new Map<string, express.Response>();
const messageBuffers = new Map<string, Message[]>();

app.post("/api/debate/start", (req, res) => {
  const {
    topic,
    agentCount = 5,
    mode = "conclusion",
    language = "Deutsch",
    maxMessages = 60,
  } = req.body as {
    topic: string;
    agentCount: number;
    mode: DebateMode;
    language: string;
    maxMessages: number;
  };

  if (!topic?.trim()) {
    res.status(400).json({ error: "Thema fehlt" });
    return;
  }

  const id = crypto.randomUUID();
  const opts: DebateOptions = {
    topic: topic.trim(),
    agentCount: clamp(agentCount, 2, 7),
    mode,
    language,
    maxMessages: clamp(maxMessages, 10, 200),
  };
  questionQueues.set(id, []);
  messageBuffers.set(id, []);
  createSession(id, opts, JUDGE_MODEL === MODEL ? MODEL : `${MODEL} + ${JUDGE_MODEL} (Urteile)`);
  res.json({ id });

  void runDebateLoop(id, opts);
});

app.post("/api/debate/:id/question", (req, res) => {
  const { id } = req.params;
  const { question } = req.body as { question: string };
  const queue = questionQueues.get(id);
  if (!queue) {
    res.status(404).json({ error: "Debatte nicht gefunden" });
    return;
  }
  if (!question?.trim()) {
    res.status(400).json({ error: "Frage fehlt" });
    return;
  }
  queue.push(question);
  // Shown immediately by the client that sent it, so only recorded, not emitted
  recordMessage(id, { type: "user", content: question, timestamp: Date.now() });
  res.json({ ok: true });
});

app.post("/api/debate/:id/stop", (req, res) => {
  const { id } = req.params;
  if (!questionQueues.has(id)) {
    res.status(404).json({ error: "Debatte nicht gefunden" });
    return;
  }
  stopRequests.add(id);
  res.json({ ok: true });
});

app.post("/api/debate/:id/skip", (req, res) => {
  const { id } = req.params;
  if (!questionQueues.has(id)) {
    res.status(404).json({ error: "Debatte nicht gefunden" });
    return;
  }
  skipRequests.add(id);
  res.json({ ok: true });
});

app.get("/api/debate/:id/events", (req, res) => {
  const { id } = req.params;

  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");
  res.flushHeaders();

  // Flush any messages that arrived before the client connected
  const buffered = messageBuffers.get(id) ?? [];
  for (const msg of buffered) {
    res.write(`data: ${JSON.stringify(msg)}\n\n`);
  }
  messageBuffers.delete(id);

  sseClients.set(id, res);

  req.on("close", () => {
    sseClients.delete(id);
  });
});

app.get("/api/sessions", async (_req, res) => {
  res.json(await listSessions());
});

app.get("/api/sessions/:id", async (req, res) => {
  const session = await loadSession(req.params.id);
  if (!session) {
    res.status(404).json({ error: "Sitzung nicht gefunden" });
    return;
  }
  res.json(session);
});

app.get("/api/sessions/:id/export", async (req, res) => {
  const session = await loadSession(req.params.id);
  if (!session) {
    res.status(404).json({ error: "Sitzung nicht gefunden" });
    return;
  }
  const asJson = req.query.format === "json";
  const filename = exportFilename(session, asJson ? "json" : "md");
  res.setHeader("Content-Disposition", `attachment; filename="${filename}"`);
  res.type(asJson ? "application/json" : "text/markdown; charset=utf-8");
  res.send(asJson ? JSON.stringify(session, null, 2) : toMarkdown(session));
});

app.delete("/api/sessions/:id", async (req, res) => {
  if (!isValidId(req.params.id) || questionQueues.has(req.params.id)) {
    res.status(400).json({ error: "Laufende oder ungültige Sitzung" });
    return;
  }
  res.json({ ok: await deleteSession(req.params.id) });
});

function emit(id: string, msg: Message) {
  recordMessage(id, msg);
  const client = sseClients.get(id);
  if (client) {
    client.write(`data: ${JSON.stringify(msg)}\n\n`);
  } else {
    messageBuffers.get(id)?.push(msg);
  }
}

async function runDebateLoop(id: string, opts: DebateOptions) {
  const queue = questionQueues.get(id)!;
  const control = {
    takeQuestions: () => queue.splice(0),
    stopRequested: () => stopRequests.has(id),
    skipRequested: () => skipRequests.delete(id),
  };

  try {
    for await (const msg of runDebate(opts, control)) {
      emit(id, msg);
      if (msg.type === "done" || msg.type === "error") break;
    }
  } catch (err) {
    emit(id, {
      type: "error",
      content: err instanceof Error ? err.message : "Unbekannter Fehler",
      timestamp: Date.now(),
    });
  } finally {
    questionQueues.delete(id);
    stopRequests.delete(id);
    skipRequests.delete(id);
    void finishSession(id);
    setTimeout(() => {
      sseClients.get(id)?.end();
      sseClients.delete(id);
      messageBuffers.delete(id);
    }, 500);
  }
}

function clamp(n: number, min: number, max: number) {
  return Math.max(min, Math.min(max, Math.round(Number(n) || min)));
}

const PORT = process.env.PORT ?? 3000;
app.listen(PORT, () => {
  console.log(`Agent Debate läuft auf http://localhost:${PORT}`);
  console.log(`Modell: ${MODEL}${JUDGE_MODEL !== MODEL ? `, Urteile: ${JUDGE_MODEL}` : ""}`);
});
