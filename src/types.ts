export interface Persona {
  id: string;
  name: string;
  role: string;
  description: string;
  color: string;
}

export interface Message {
  type: "message" | "system" | "vote" | "result" | "personas" | "error" | "done";
  personaId?: string;
  personaName?: string;
  color?: string;
  content: string;
  timestamp: number;
}

export interface DebateState {
  topic: string;
  personas: Persona[];
  history: { role: "user" | "assistant"; content: string; personaId?: string }[];
  round: number;
  phase: "init" | "discussion" | "voting" | "done";
  votes: Record<string, string>;
  userQuestions: string[];
}
