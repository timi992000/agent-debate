import express from "express";
import path from "path";
import { fileURLToPath } from "url";
import { runDebate } from "./debate.js";
import type { Message } from "./types.js";

const app = express();
const __dirname = path.dirname(fileURLToPath(import.meta.url));

app.use(express.json());
app.use(express.static(path.join(__dirname, "../public")));

// question queues and SSE clients keyed by debate id
const questionQueues = new Map<string, string[]>();
const sseClients = new Map<string, express.Response>();
const messageBuffers = new Map<string, Message[]>();

app.post("/api/debate/start", (req, res) => {
  const {
    topic,
    rounds = 3,
    agentCount = 5,
    mode = "majority",
    language = "Deutsch",
  } = req.body as {
    topic: string;
    rounds: number;
    agentCount: number;
    mode: "unanimous" | "majority" | "discussion";
    language: string;
  };

  if (!topic?.trim()) {
    res.status(400).json({ error: "Thema fehlt" });
    return;
  }

  const id = crypto.randomUUID();
  questionQueues.set(id, []);
  messageBuffers.set(id, []);
  res.json({ id });

  void runDebateLoop(id, topic, rounds, agentCount, mode, language);
});

app.post("/api/debate/:id/question", (req, res) => {
  const { id } = req.params;
  const { question } = req.body as { question: string };
  const queue = questionQueues.get(id);
  if (!queue) {
    res.status(404).json({ error: "Debatte nicht gefunden" });
    return;
  }
  queue.push(question);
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

function emit(id: string, msg: Message) {
  const client = sseClients.get(id);
  if (client) {
    client.write(`data: ${JSON.stringify(msg)}\n\n`);
  } else {
    messageBuffers.get(id)?.push(msg);
  }
}

async function runDebateLoop(
  id: string,
  topic: string,
  rounds: number,
  agentCount: number,
  mode: "unanimous" | "majority" | "discussion",
  language: string
) {
  const queue = questionQueues.get(id)!;

  async function* questionStream(): AsyncGenerator<string> {
    while (true) {
      if (queue.length > 0) {
        yield queue.shift()!;
      } else {
        await new Promise<void>((r) => setTimeout(r, 100));
      }
    }
  }

  try {
    for await (const msg of runDebate(topic, rounds, agentCount, mode, language, questionStream())) {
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
    setTimeout(() => {
      sseClients.get(id)?.end();
      sseClients.delete(id);
      messageBuffers.delete(id);
    }, 500);
  }
}

const PORT = process.env.PORT ?? 3000;
app.listen(PORT, () => {
  console.log(`Agent Debate läuft auf http://localhost:${PORT}`);
});
