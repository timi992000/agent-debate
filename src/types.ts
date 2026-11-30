export interface Persona {
  id: string;
  name: string;
  role: string;
  description: string;
  color: string;
}

export interface Message {
  type: "message" | "plan" | "user" | "moderator" | "clarify" | "confirm" | "system" | "typing" | "vote" | "result" | "conclusion" | "personas" | "error" | "done";
  personaId?: string;
  personaName?: string;
  color?: string;
  content: string;
  timestamp: number;
}

export type DebateMode = "conclusion" | "majority" | "unanimous";

export interface DebateOptions {
  topic: string;
  agentCount: number;
  mode: DebateMode;
  language: string;
  maxMessages: number;
}

/** How the server feeds user input into a running debate. Polled between turns. */
export interface DebateControl {
  takeQuestions(): string[];
  stopRequested(): boolean;
  /** The user skipped the current question to them. Consumes the request, so it only skips one question. */
  skipRequested(): boolean;
}

/** "debate": a thesis to argue about. "request": someone asks for advice or a solution. */
export type TopicKind = "debate" | "request";

export interface HistoryEntry {
  /** Persona id, "user" for audience questions, or "moderator" for moderator interjections. */
  speaker: string;
  content: string;
}

/** A concrete approach proposed during a request discussion. */
export interface ProposedOption {
  name: string;
  description: string;
  proposedBy: string;
}

export interface DebateState {
  topic: string;
  kind: TopicKind;
  personas: Persona[];
  history: HistoryEntry[];
  /** Rolling summary of history[0 .. summarizedUpTo). */
  summary: string;
  summarizedUpTo: number;
  /** Request mode: what the moderator asked up front, and the user's answer (empty if skipped). */
  clarifyingQuestions: string;
  userAnswers: string;
  /** Everything the user wrote themselves (request, answers, corrections) — the only valid source for constraint quotes. */
  userStatements: string[];
  /** Request mode: the user's hard constraints, extracted from request and answers. */
  constraints: string[];
  /** Request mode: every option proposed so far, so early ideas survive into the conclusion. */
  options: ProposedOption[];
  optionsUpTo: number;
  votes: Record<string, string>;
}
