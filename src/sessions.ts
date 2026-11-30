import fs from "fs/promises";
import path from "path";
import { fileURLToPath } from "url";
import type { DebateOptions, Message, Persona } from "./types.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = process.env.DATA_DIR ?? path.join(__dirname, "../data/sessions");

export interface Session {
  id: string;
  options: DebateOptions;
  model: string;
  createdAt: number;
  updatedAt: number;
  status: "running" | "done" | "error";
  personas: Persona[];
  /** Everything shown in the chat, including user questions; no transient "typing" events. */
  messages: Message[];
}

export interface SessionSummary {
  id: string;
  topic: string;
  createdAt: number;
  status: Session["status"] | "aborted";
  messageCount: number;
  personas: string[];
}

const ID_PATTERN = /^[0-9a-f-]{36}$/;

/** Sessions of debates running in this process; persisted after every change. */
const active = new Map<string, Session>();
const writeQueues = new Map<string, Promise<void>>();

export function isValidId(id: string): boolean {
  return ID_PATTERN.test(id);
}

export function createSession(id: string, options: DebateOptions, model: string): Session {
  const session: Session = {
    id,
    options,
    model,
    createdAt: Date.now(),
    updatedAt: Date.now(),
    status: "running",
    personas: [],
    messages: [],
  };
  active.set(id, session);
  persist(session);
  return session;
}

export function recordMessage(id: string, msg: Message): void {
  const session = active.get(id);
  if (!session || msg.type === "typing") return;

  if (msg.type === "personas") session.personas = JSON.parse(msg.content);
  else if (msg.type === "done") session.status = "done";
  else if (msg.type === "error") session.status = "error";

  if (msg.type !== "done") session.messages.push(msg);
  session.updatedAt = Date.now();
  persist(session);
}

export async function finishSession(id: string): Promise<void> {
  const session = active.get(id);
  if (!session) return;
  if (session.status === "running") session.status = "error";
  persist(session);
  await writeQueues.get(id);
  active.delete(id);
}

export async function loadSession(id: string): Promise<Session | null> {
  if (!isValidId(id)) return null;
  const live = active.get(id);
  if (live) return live;
  try {
    return JSON.parse(await fs.readFile(fileFor(id), "utf8")) as Session;
  } catch {
    return null;
  }
}

export async function listSessions(): Promise<SessionSummary[]> {
  let files: string[];
  try {
    files = await fs.readdir(DATA_DIR);
  } catch {
    return [];
  }

  const sessions = await Promise.all(
    files.filter((f) => f.endsWith(".json")).map((f) => loadSession(f.slice(0, -5)))
  );

  return sessions
    .filter((s): s is Session => s !== null)
    .map((s): SessionSummary => ({
      id: s.id,
      topic: s.options.topic,
      createdAt: s.createdAt,
      // "running" on disk without a live debate means the server stopped mid-debate
      status: s.status === "running" && !active.has(s.id) ? "aborted" : s.status,
      messageCount: s.messages.filter((m) => m.type === "message").length,
      personas: s.personas.map((p) => p.name),
    }))
    .sort((a, b) => b.createdAt - a.createdAt);
}

export async function deleteSession(id: string): Promise<boolean> {
  if (!isValidId(id) || active.has(id)) return false;
  try {
    await fs.unlink(fileFor(id));
    return true;
  } catch {
    return false;
  }
}

export function exportFilename(session: Session, ext: string): string {
  const d = new Date(session.createdAt);
  const date = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
  const slug = session.options.topic
    .toLowerCase()
    .replace(/ä/g, "ae").replace(/ö/g, "oe").replace(/ü/g, "ue").replace(/ß/g, "ss")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "")
    .slice(0, 50);
  return `debatte-${date}-${slug || session.id.slice(0, 8)}.${ext}`;
}

export function toMarkdown(session: Session): string {
  const { options } = session;
  const nameOf = (id?: string) => session.personas.find((p) => p.id === id)?.name ?? "?";
  const modeLabel = { conclusion: "Nur Fazit", majority: "Fazit + Mehrheit", unanimous: "Fazit + Einstimmig" }[options.mode];

  const out: string[] = [
    `# ${options.topic.split("\n")[0]}`,
    "",
    `- **Datum:** ${new Date(session.createdAt).toLocaleString("de-DE")}`,
    `- **Modell:** ${session.model}`,
    `- **Sprache:** ${options.language}`,
    `- **Abschluss:** ${modeLabel}`,
    `- **Beiträge:** ${session.messages.filter((m) => m.type === "message").length}`,
    "",
  ];

  if (options.topic.includes("\n")) out.push("## Thema", "", options.topic, "");

  out.push("## Teilnehmer", "");
  for (const p of session.personas) out.push(`- **${p.name}** — ${p.role}. ${p.description}`);
  out.push("", "## Diskussion", "");

  let section: "discussion" | "plans" | "votes" = "discussion";
  for (const m of session.messages) {
    switch (m.type) {
      case "message":
        out.push(`**${m.personaName ?? nameOf(m.personaId)}:** ${m.content}`, "");
        break;
      case "user":
        out.push(`> **Du:** ${m.content}`, "");
        break;
      case "moderator":
        out.push(`> **Moderator:** ${m.content.replace(/\n/g, "\n> ")}`, "");
        break;
      case "clarify":
        out.push(`> **Rückfragen des Moderators:**`, `> ${m.content.replace(/\n/g, "\n> ")}`, "");
        break;
      case "confirm":
        out.push(`> **Deine Vorgaben:**`, `> ${m.content.replace(/\n/g, "\n> ")}`, "");
        break;
      case "plan":
        if (section !== "plans") {
          out.push("## Konkrete Pläne", "");
          section = "plans";
        }
        out.push(`### Plan von ${m.personaName ?? nameOf(m.personaId)}`, "", m.content, "");
        break;
      case "system":
        // Skip progress notices ("...") and section dividers ("---"); the headings cover those
        if (section === "discussion" && !m.content.endsWith("...") && !m.content.startsWith("---")) {
          out.push(`*${m.content}*`, "");
        }
        break;
      case "conclusion":
        out.push("## Fazit", "", m.content, "");
        break;
      case "vote":
        if (section !== "votes") {
          out.push("## Abstimmung", "");
          section = "votes";
        }
        out.push(`- **${m.personaName ?? nameOf(m.personaId)}:** ${m.content}`);
        break;
      case "result":
        out.push("", `**Ergebnis:** ${m.content}`, "");
        break;
      case "error":
        out.push(`> **Fehler:** ${m.content}`, "");
        break;
    }
  }

  return out.join("\n").trimEnd() + "\n";
}

function fileFor(id: string): string {
  return path.join(DATA_DIR, `${id}.json`);
}

/** Serializes writes per session and writes atomically (tmp + rename). */
function persist(session: Session): void {
  const snapshot = JSON.stringify(session, null, 2);
  const prev = writeQueues.get(session.id) ?? Promise.resolve();
  const next = prev
    .then(async () => {
      await fs.mkdir(DATA_DIR, { recursive: true });
      const tmp = `${fileFor(session.id)}.tmp`;
      await fs.writeFile(tmp, snapshot);
      await fs.rename(tmp, fileFor(session.id));
    })
    .catch((err) => console.error(`Session ${session.id} konnte nicht gespeichert werden:`, err));
  writeQueues.set(session.id, next);
}
