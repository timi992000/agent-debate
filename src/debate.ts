import OpenAI from "openai";
import type {
  Persona,
  Message,
  DebateState,
  DebateOptions,
  DebateControl,
  HistoryEntry,
  ProposedOption,
  TopicKind,
} from "./types.js";

const OLLAMA_BASE_URL = process.env.OLLAMA_URL ?? "http://localhost:11434/v1";
export const MODEL = process.env.OLLAMA_MODEL ?? "gemma4";
// Thinking models (gemma4, gpt-oss, qwen3 …) otherwise burn the token budget before answering.
const REASONING_EFFORT = process.env.OLLAMA_REASONING_EFFORT ?? "none";
const DEBUG = !!process.env.DEBATE_DEBUG;

const client = new OpenAI({
  baseURL: OLLAMA_BASE_URL,
  apiKey: "ollama", // Ollama ignores this but the client requires a value
});

/**
 * Stronger model for the few judgment calls (clarifying questions, moderator checks, reality check,
 * plans, conclusion); the frequent conversational calls stay on MODEL. Ollama swaps models on demand
 * (~10 s per swap), so judgment calls must stay rare.
 */
export const JUDGE_MODEL = await resolveJudgeModel();
const JUDGE_REASONING_EFFORT =
  JUDGE_MODEL === MODEL ? REASONING_EFFORT : (process.env.OLLAMA_JUDGE_REASONING_EFFORT ?? "low");

async function resolveJudgeModel(): Promise<string> {
  if (process.env.OLLAMA_JUDGE_MODEL) return process.env.OLLAMA_JUDGE_MODEL;
  try {
    const { data } = await client.models.list();
    if (data.some((m) => m.id === "gpt-oss:20b")) return "gpt-oss:20b";
  } catch {
    // Ollama not reachable yet — fall back to the conversation model
  }
  return MODEL;
}

const COLORS = ["#4f8ef7", "#e25c5c", "#4caf7d", "#f0a832", "#9b59b6", "#1abc9c", "#e67e22"];

/** Entries kept verbatim in prompts; older ones are folded into the rolling summary. */
const RECENT_WINDOW = 10;
const SUMMARY_BATCH = 6;
/** Consecutive "nothing to add" answers after which the discussion is considered exhausted. */
const MAX_CONSECUTIVE_PASSES = 3;
/** Messages between moderator progress checks. */
const CHECK_INTERVAL = 10;
/** Request mode: how many options get a concrete plan at the end. */
const MAX_PLANS = 3;
/** Upper bound when retrying truncated judge calls. */
const MAX_JUDGE_TOKENS = 16000;
/** Request mode: how long to wait for answers to the clarifying questions before continuing. */
const CLARIFY_TIMEOUT_MS = 15 * 60 * 1000;
/** Hard caps on contribution length; small models drift into long, multi-paragraph answers. */
const MAX_SENTENCES = 5;
const MAX_WORDS = 80;
/** Words ending in "." that don't end a sentence (lowercased, without the final dot). */
const ABBREVIATIONS = new Set(["z.b", "b", "d.h", "h", "u.a", "a", "bzw", "ca", "etc", "usw", "vgl", "ggf", "evtl", "inkl", "bspw", "dr", "prof", "nr", "e.g", "i.e", "vs", "mio", "mrd", "z"]);
/** Word-trigram overlap above which a contribution counts as a repeat of an earlier one. */
const DUPLICATE_THRESHOLD = 0.5;

export async function* runDebate(opts: DebateOptions, control: DebateControl): AsyncGenerator<Message> {
  const { topic, agentCount, mode, language, maxMessages } = opts;
  const state: DebateState = {
    topic,
    kind: "debate",
    personas: [],
    history: [],
    summary: "",
    summarizedUpTo: 0,
    clarifyingQuestions: "",
    userAnswers: "",
    constraints: [],
    options: [],
    optionsUpTo: 0,
    votes: {},
  };

  yield sys(`Thema empfangen. Der Moderator wählt ${agentCount} Perspektiven aus...`);

  const setup = await createPersonas(topic, agentCount, language);
  state.kind = setup.kind;
  state.personas = setup.personas.slice(0, agentCount).map((p, i) => ({
    ...p,
    id: `agent-${i}`,
    color: COLORS[i % COLORS.length],
  }));

  yield { type: "personas", content: JSON.stringify(state.personas), timestamp: Date.now() };
  yield sys(
    state.kind === "request"
      ? "Anliegen erkannt — die Runde berät dich. Wirf jederzeit Antworten oder Rückfragen ein."
      : "Die Diskussion ist eröffnet."
  );

  if (state.kind === "request") {
    // Without knowing time, skills, or what an ambiguous constraint means, advisors just guess.
    const questions = await askClarifyingQuestions(state, language);
    if (questions) {
      state.clarifyingQuestions = questions;
      yield { type: "clarify", content: questions, timestamp: Date.now() };
      const answer = await waitForAnswer(control);
      if (answer) {
        state.userAnswers = answer;
        state.history.push({ speaker: "user", content: answer });
      } else if (!control.stopRequested()) {
        yield sys("Weiter ohne Antworten auf die Rückfragen.");
      }
    }
    if (!control.stopRequested()) {
      state.constraints = await extractConstraints(state, language);
      if (state.constraints.length > 0) {
        const text = `Ich halte deine Vorgaben fest — daran wird jeder Vorschlag gemessen:\n${state.constraints.map((c) => `- ${c}`).join("\n")}`;
        yield { type: "moderator", content: text, timestamp: Date.now() };
      }
    }
  }

  // A real discussion needs some back-and-forth before the moderator may call it.
  const minMessages = Math.min(maxMessages, agentCount * 2);
  let spoken = 0;
  let consecutivePasses = 0;
  let nextCheckAt = Math.max(minMessages, CHECK_INTERVAL);
  let stalledChecks = 0;
  const passedSinceLastMessage = new Set<string>();

  while (true) {
    if (control.stopRequested()) {
      yield sys("Diskussion auf deinen Wunsch beendet.");
      break;
    }

    const questions = control.takeQuestions();
    for (const q of questions) state.history.push({ speaker: "user", content: q });
    if (questions.length > 0) {
      consecutivePasses = 0;
      stalledChecks = 0;
      passedSinceLastMessage.clear();
    }

    if (spoken >= maxMessages) {
      yield sys(`Maximale Länge von ${maxMessages} Beiträgen erreicht.`);
      break;
    }

    const userQuestionPending = state.history.at(-1)?.speaker === "user";
    const canEnd = spoken >= minMessages && !userQuestionPending;
    if (canEnd && consecutivePasses >= MAX_CONSECUTIVE_PASSES) {
      yield sys("Niemand hat mehr etwas Neues beizutragen.");
      break;
    }

    // The moderator periodically steps in: steer back on track, or close a discussion that has stalled.
    if (spoken >= nextCheckAt && !userQuestionPending) {
      nextCheckAt = spoken + CHECK_INTERVAL;
      const check = await moderatorCheck(state, language);
      const finished = check.status === "exhausted" || check.status === "consensus";
      if (finished || (check.status !== "productive" && stalledChecks >= 1)) {
        yield sys(`Moderator beendet die Diskussion${check.note ? `: ${check.note}` : "."}`);
        break;
      }
      if (check.status === "productive") {
        stalledChecks = 0;
      } else {
        stalledChecks++;
        if (check.interjection) {
          state.history.push({ speaker: "moderator", content: check.interjection });
          yield { type: "moderator", content: check.interjection, timestamp: Date.now() };
        }
      }
    }

    const decision = await chooseNextSpeaker(state, canEnd, passedSinceLastMessage, language);
    if (decision.end && canEnd) {
      yield sys(`Moderator beendet die Diskussion${decision.endReason ? `: ${decision.endReason}` : "."}`);
      break;
    }

    const persona = decision.persona;
    yield { type: "typing", personaId: persona.id, personaName: persona.name, color: persona.color, content: "", timestamp: Date.now() };

    const text = await agentSpeak(persona, state, decision.reason, language);
    if (text === null) {
      consecutivePasses++;
      passedSinceLastMessage.add(persona.id);
      continue;
    }

    consecutivePasses = 0;
    passedSinceLastMessage.clear();
    spoken++;
    state.history.push({ speaker: persona.id, content: text });
    yield {
      type: "message",
      personaId: persona.id,
      personaName: persona.name,
      color: persona.color,
      content: text,
      timestamp: Date.now(),
    };

    await maybeSummarize(state, language);
    if (state.kind === "request") await trackOptions(state, language, SUMMARY_BATCH);
  }

  if (spoken === 0) {
    // Nothing was said — a conclusion would be pure invention.
    yield sys("Es wurden keine Beiträge geschrieben, daher gibt es kein Fazit.");
    yield { type: "done", content: "", timestamp: Date.now() };
    return;
  }

  if (state.kind === "request") {
    yield* finishRequest(state, mode !== "conclusion", language);
  } else {
    yield sys("Der Moderator fasst zusammen...");
    yield { type: "conclusion", content: await writeConclusion(state, [], [], [], language), timestamp: Date.now() };
    if (mode !== "conclusion") {
      yield sys(`--- Abstimmung (${mode === "unanimous" ? "Einstimmig" : "Mehrheit"}) ---`);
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
    }
  }

  yield { type: "done", content: "", timestamp: Date.now() };
}

async function chat(
  messages: OpenAI.Chat.ChatCompletionMessageParam[],
  maxTokens: number,
  judge = false
): Promise<string> {
  // Reasoning tokens count against max_tokens, so long judge outputs can get cut off mid-answer;
  // retry with a bigger budget instead of returning a truncated plan or an empty conclusion.
  for (let budget = maxTokens; ; budget *= 2) {
    const res = await client.chat.completions.create({
      model: judge ? JUDGE_MODEL : MODEL,
      max_tokens: budget,
      messages,
      // Ollama accepts "none", which the SDK's types don't know about.
      reasoning_effort: (judge ? JUDGE_REASONING_EFFORT : REASONING_EFFORT) as OpenAI.ReasoningEffort,
    });
    const choice = res.choices[0];
    if (!judge || choice?.finish_reason !== "length" || budget >= MAX_JUDGE_TOKENS) {
      return choice?.message?.content?.trim() ?? "";
    }
    if (DEBUG) console.log(`[chat] truncated at ${budget} tokens, retrying`);
  }
}

interface Assessment {
  option: ProposedOption;
  payer: string;
  keep: boolean;
  reason: string;
  fit: number;
}

interface Plan {
  option: string;
  persona: Persona;
  plan: string;
}

/** Request mode, after the discussion: reality check → concrete plans → recommendations → conclusion. */
async function* finishRequest(state: DebateState, withRecommendations: boolean, language: string): AsyncGenerator<Message> {
  await trackOptions(state, language, 1);

  yield sys("Der Moderator prüft die Optionen auf Realitätstauglichkeit...");
  const assessed = await assessOptions(state, language);
  if (assessed.length > 0) {
    const lines = assessed.map((a) =>
      a.keep ? `✅ **${a.option.name}** — zahlt: ${a.payer}` : `❌ **${a.option.name}** — ${a.reason}`
    );
    yield { type: "moderator", content: `Realitätscheck:\n${lines.join("\n")}`, timestamp: Date.now() };
  }

  const picks = pickForPlans(state, assessed);
  const plans: Plan[] = [];
  if (picks.length === 0) {
    yield sys("Keine Option hat den Realitätscheck bestanden.");
  } else {
    yield sys(`--- Konkretisierung: ${picks.length === 1 ? "ein konkreter Plan" : `${picks.length} konkrete Pläne`} ---`);
    for (const pick of picks) {
      yield { type: "typing", personaId: pick.persona.id, personaName: pick.persona.name, color: pick.persona.color, content: "", timestamp: Date.now() };
      let plan = await writePlan(pick.persona, pick.assessment, state, language);
      if (!plan) continue;
      // Second pair of eyes: catches constraint violations and invented user skills, then one revision.
      const issues = await reviewPlan(plan, pick.assessment, state, language);
      if (issues.length > 0) {
        const revised = await writePlan(pick.persona, pick.assessment, state, language, plan, issues);
        // A revision that got cut off is worse than the reviewed draft
        if (isCompletePlan(revised) || !isCompletePlan(plan)) plan = revised || plan;
      }
      plans.push({ option: pick.assessment.option.name, persona: pick.persona, plan });
      yield {
        type: "plan",
        personaId: pick.persona.id,
        personaName: pick.persona.name,
        color: pick.persona.color,
        content: `**${pick.assessment.option.name}**\n\n${plan}`,
        timestamp: Date.now(),
      };
    }
  }

  const recommendations: { persona: Persona; option: string; reason: string }[] = [];
  if (withRecommendations && plans.length > 1) {
    yield sys("--- Top-Empfehlung jedes Teilnehmers ---");
    for (const persona of state.personas) {
      const rec = await agentRecommend(persona, state, plans, language);
      recommendations.push({ persona, ...rec });
      yield {
        type: "vote",
        personaId: persona.id,
        personaName: persona.name,
        color: persona.color,
        content: `**${rec.option}** — ${rec.reason}`,
        timestamp: Date.now(),
      };
    }
  }

  yield sys("Der Moderator fasst zusammen...");
  yield {
    type: "conclusion",
    content: await writeConclusion(state, plans, assessed, recommendations, language),
    timestamp: Date.now(),
  };
}

async function askClarifyingQuestions(state: DebateState, language: string): Promise<string> {
  return chat(
    [
      {
        role: "user",
        content: `A user asks a panel of advisors for help:
"""${state.topic}"""

Before the advisors start, you as the moderator ask the user 2-4 short questions whose answers would most change the recommendations — e.g. available time per week, concrete skills and tools, budget, or what an ambiguous wish exactly means. Don't ask about anything the user already stated clearly.
Write in ${language}, address the user as "du", as a numbered list. Output only the questions.`,
      },
    ],
    1000,
    true
  );
}

async function waitForAnswer(control: DebateControl): Promise<string | null> {
  const deadline = Date.now() + CLARIFY_TIMEOUT_MS;
  while (Date.now() < deadline) {
    if (control.stopRequested() || control.skipRequested()) return null;
    const answers = control.takeQuestions();
    if (answers.length > 0) return answers.join("\n\n");
    await new Promise((r) => setTimeout(r, 300));
  }
  return null;
}

async function extractConstraints(state: DebateState, language: string): Promise<string[]> {
  const text = await chat(
    [
      {
        role: "user",
        content: `A user asks for advice:
"""${state.topic}"""
${state.userAnswers ? `\nThe user answered clarifying questions:\nQuestions:\n${state.clarifyingQuestions}\nAnswer:\n${state.userAnswers}\n` : ""}
List the user's goals and hard constraints that every recommendation must respect — only what the user actually stated or clearly implied, never assumptions. Include stated skills, time, budget, and preferences. Each as one short sentence in ${language}. Max. 8.

Respond ONLY with JSON: {"constraints": ["..."]}`,
      },
    ],
    1000,
    true
  );
  const parsed = parseJson<{ constraints?: string[] }>(text);
  return (parsed?.constraints ?? []).filter((c) => typeof c === "string" && c.trim()).slice(0, 8);
}

/** Skeptical review of every collected option: who actually pays, and does it respect the constraints? */
async function assessOptions(state: DebateState, language: string): Promise<Assessment[]> {
  if (state.options.length === 0) return [];
  const list = state.options.map((o, i) => `${i + 1}. ${o.name} (${o.proposedBy}): ${o.description}`).join("\n");

  const text = await chat(
    [
      {
        role: "user",
        content: `Advisors discussed this request from a user:
"""${state.topic}"""

${userInfoBlock(state)}

Options that came up:
${list}

Assess every option skeptically, like an experienced founder would:
- Several options are often variations of the same idea. Keep only the best-described one of each group; drop the others with reason "Variante von <name>".
- Who exactly pays the user for this, and why would they? If there is no plausible paying customer or source of money, drop it.
- Does it violate any of the user's constraints? If so, drop it and name the constraint.
- Does it rely on skills, knowledge, money, or an audience the user hasn't said they have? Lower the fit and say so.
- fit: 1 (poor) to 5 (excellent) for this particular user.
Be strict: keep at most 4 options, and prefer genuinely different approaches.
Write "payer" and "reason" in ${language}, one sentence each.

Respond ONLY with JSON: {"assessments": [{"option": <number>, "payer": "...", "verdict": "keep" or "drop", "reason": "...", "fit": <1-5>}]}`,
      },
    ],
    6000,
    true
  );

  const parsed = parseJson<{ assessments?: { option?: number | string; payer?: string; verdict?: string; reason?: string; fit?: number }[] }>(text);
  if (DEBUG) console.log("[assess]", text.replace(/\s+/g, " "));
  const out: Assessment[] = [];
  for (const a of parsed?.assessments ?? []) {
    const option = state.options[Number(a.option) - 1];
    if (!option || out.some((x) => x.option === option)) continue;
    out.push({
      option,
      payer: a.payer?.trim() ?? "",
      keep: a.verdict === "keep",
      reason: a.reason?.trim() ?? "",
      fit: Number(a.fit) || 0,
    });
  }
  return out;
}

/** Best-fitting kept options; each plan goes to whoever proposed it, spreading plans across advisors. */
function pickForPlans(state: DebateState, assessed: Assessment[]): { assessment: Assessment; persona: Persona }[] {
  const used = new Set<string>();
  return assessed
    .filter((a) => a.keep)
    .sort((a, b) => b.fit - a.fit)
    .slice(0, MAX_PLANS)
    .map((assessment) => {
      const proposer = resolvePersona(assessment.option.proposedBy, state.personas);
      const persona =
        proposer && !used.has(proposer.id) ? proposer : (state.personas.find((p) => !used.has(p.id)) ?? state.personas[0]);
      used.add(persona.id);
      return { assessment, persona };
    });
}

/** Request mode: one advisor turns an option into an actionable plan; with `issues`, revises a draft. */
async function writePlan(
  persona: Persona,
  assessment: Assessment,
  state: DebateState,
  language: string,
  draft?: string,
  issues?: string[]
): Promise<string> {
  const { option } = assessment;
  const revision = draft
    ? `\n\nYour previous draft:\n${draft}\n\nA reviewer found these problems — fix all of them, keep everything else:\n${issues!.map((i) => `- ${i}`).join("\n")}`
    : "";
  return chat(
    [
      {
        role: "system",
        content: `You are ${persona.name} — ${persona.role}. ${persona.description}
You give the user a concrete, actionable plan. Address them as "du". The user does every step — you can't do anything for them. Always respond in ${language}.`,
      },
      {
        role: "user",
        content: `Anliegen des Nutzers: """${state.topic}"""

${contextBlock(state, persona.id)}

Write a concrete plan for this option: **${option.name}** — ${option.description}
Who pays (from the moderator's reality check): ${assessment.payer || "unklar — make it concrete"}

Rules:
- Every step must respect the user's constraints listed above. If a usual step would break one (e.g. building a public profile when the user doesn't want to present themselves), choose an alternative.
- Never assume skills, knowledge, money, contacts or an audience the user hasn't mentioned. If something is needed that the user may lack, make learning or acquiring it an explicit step.
- Be specific everywhere. Not "find a niche" but 2-3 example niches. Not "a platform" but which platforms by name. Not "a product" but an example product with a price.
- Money flows TO the user. The user earns by doing work, selling something, or being paid for a service — never by paying others (e.g. on a crowdwork platform the user is the worker who completes tasks, not the one who posts them).
- Only name platforms, tools and features you are confident exist; mark anything to double-check (fees, availability in Germany, requirements) with "(prüfen)".
- No tables; use bullet points.

Use exactly these bold headings:
**Was genau** — the concrete thing the user offers/builds/does, with an example
**Wo & womit** — named platforms, tools, accounts needed
**Erste Woche** — the full week, Tag 1 to Tag 7 (days may be grouped), with time per step
**Der erste Euro** — who pays, how it happens concretely, when to expect it, how much
**Realistisch im ersten Monat** — hours invested and euros earned (range)
**Stolpersteine** — the 2-3 most likely problems and how to avoid them
Max. 350 words. Output only the plan.${revision}`,
      },
    ],
    6000,
    true
  );
}

/** The plan prompt's last section; if it's missing, the model was cut off. */
function isCompletePlan(plan: string): boolean {
  return /Stolpersteine/i.test(plan) && plan.trim().length > 300;
}

async function reviewPlan(plan: string, assessment: Assessment, state: DebateState, language: string): Promise<string[]> {
  const text = await chat(
    [
      {
        role: "user",
        content: `Review this plan for a user critically.

Request: """${state.topic}"""

${userInfoBlock(state)}

Plan for "${assessment.option.name}":
${plan}

List concrete problems only, if any:
- a step that violates one of the user's constraints
- skills, knowledge, money, contacts or an audience the plan assumes but the user never mentioned
- money flowing the wrong way (the user paying others instead of being paid), an unclear or implausible source of the first euro, or unrealistic numbers
- an optimistic timeline: selling on an own website, Gumroad or Payhip without an existing audience usually takes weeks until the first sale; only marketplaces with built-in demand (e.g. Fiverr, crowdwork platforms) are faster
- contradictions, e.g. selling something the plan also gives away for free
- platforms or features that likely don't exist and aren't marked "(prüfen)"
- vague steps without a concrete example, or a first week that doesn't cover 7 days
Write each problem as one sentence in ${language}. If the plan is fine, return an empty list.

Respond ONLY with JSON: {"issues": []}`,
      },
    ],
    4000,
    true
  );
  const parsed = parseJson<{ issues?: string[] }>(text);
  const issues = (parsed?.issues ?? []).filter((i) => typeof i === "string" && i.trim());
  if (DEBUG) console.log(`[review ${assessment.option.name}]`, issues.join(" | ") || "ok");
  return issues;
}

async function createPersonas(
  topic: string,
  count: number,
  language: string
): Promise<{ kind: TopicKind; personas: Omit<Persona, "id" | "color">[] }> {
  const text = await chat(
    [
      {
        role: "user",
        content: `You are organizing a realistic discussion. The input below comes from a user:

"""${topic}"""

First decide what kind of input this is:
- "debate": a topic or thesis people can argue for or against.
- "request": the user is looking for advice, a solution, an approach, or has a requirement to fulfil.

Then choose ${count} people:
- For "debate": people who would realistically have a stake in it and genuinely different viewpoints (not just pro/contra).
- For "request": advisors with different relevant expertise who each favour a different concrete approach. They advise the user, they are not a team working on it together. They take the user's stated constraints and goals seriously and do not argue against them.

Each "name" must be a realistic personal first and last name (e.g. "Anna Meier"), never a job title; give everyone a different first name. All names, roles, and descriptions must be written in ${language}.

Respond ONLY with valid JSON — no text before or after:
{"kind": "debate" or "request", "personas": [
  {"name": "Name", "role": "Short role description", "description": "Their stance or preferred approach and what they care about (1-2 sentences)"}
]}`,
      },
    ],
    1500
  );

  const parsed = parseJson<{ kind?: string; personas?: Omit<Persona, "id" | "color">[] }>(text);
  if (parsed?.personas?.length) {
    return { kind: parsed.kind === "request" ? "request" : "debate", personas: parsed.personas };
  }
  // Some models answer with just the array
  const match = text.match(/\[[\s\S]*\]/);
  if (!match) throw new Error(`Personas konnten nicht geparst werden. Antwort: ${text.slice(0, 200)}`);
  return { kind: "debate", personas: JSON.parse(match[0]) };
}

async function chooseNextSpeaker(
  state: DebateState,
  canEnd: boolean,
  passed: Set<string>,
  language: string
): Promise<{ persona: Persona; reason: string; end: boolean; endReason: string }> {
  const lastSpeaker = state.history.findLast((h) => h.speaker.startsWith("agent-"))?.speaker;
  const candidates = state.personas.filter((p) => p.id !== lastSpeaker && !passed.has(p.id));
  const pool = candidates.length > 0 ? candidates : state.personas.filter((p) => p.id !== lastSpeaker);

  const participants = pool
    .map((p) => {
      const ago = messagesSinceSpoke(state, p.id);
      const count = state.history.filter((h) => h.speaker === p.id).length;
      const silence = ago === null ? "hat noch nichts gesagt" : `${count} Beiträge, zuletzt vor ${ago} Beiträgen`;
      return `- ${p.id}: ${p.name} (${p.role}) — ${silence}`;
    })
    .join("\n");

  const last = state.history.at(-1)?.speaker;

  const text = await chat(
    [
      {
        role: "user",
        content: `You moderate a lively, realistic ${state.kind === "request" ? "advice round for this request from the user" : "discussion about"}:
"""${state.topic}"""

${contextBlock(state)}

Who may speak next:
${participants}

Who would most naturally jump in right now, as in a real conversation? Not everyone has to speak regularly. People who were addressed directly, whose position was just challenged, or who have a genuinely new angle speak first. Someone may also pick up an earlier point that was left unanswered. A short exchange between two people is fine, but if the same two have been going back and forth for a while, someone who has been quiet will usually cut in.${last === "user" ? "\nThe user just asked a question — pick whoever is best suited to answer it." : ""}${last === "moderator" ? "\nYou just asked the round a guiding question — pick whoever can answer it most concretely." : ""}
${canEnd ? 'Set "end" to true only if the discussion is going in circles, a clear consensus has been reached, or everything relevant has been said.' : 'The discussion must continue, "end" must be false.'}

Respond ONLY with JSON: {"next": "<id from the list>", "reason": "<what they should react to, one short sentence in ${language}>", "end": false, "endReason": "<only if end is true: why the discussion is over, one sentence in ${language}>"}`,
      },
    ],
    800
  );

  const parsed = parseJson<{ next?: string; reason?: string; end?: boolean; endReason?: string }>(text);
  const resolved = resolvePersona(parsed?.next ?? text, pool);
  const persona = resolved ?? longestSilent(state, pool);
  if (DEBUG) console.log("[moderator]", resolved ? "" : "(fallback)", text.replace(/\s+/g, " "));
  return { persona, reason: parsed?.reason ?? "", end: parsed?.end === true, endReason: parsed?.endReason?.trim() ?? "" };
}

const CHECK_STATUSES = ["productive", "circling", "drifting", "consensus", "exhausted"] as const;
type CheckStatus = (typeof CHECK_STATUSES)[number];

/** Periodic look at the last stretch of the discussion: is it still getting anywhere? */
async function moderatorCheck(
  state: DebateState,
  language: string
): Promise<{ status: CheckStatus; interjection: string; note: string }> {
  const text = await chat(
    [
      {
        role: "user",
        content: `You moderate ${state.kind === "request" ? "an advice round. The user's request" : "a discussion. The topic"}:
"""${state.topic}"""

${contextBlock(state)}

Judge the most recent stretch of the conversation honestly:
- "productive": new arguments or concrete ideas are still coming up${state.kind === "request" ? " that help the user with their actual request" : ""}.
- "circling": the same points are being repeated or rephrased without progress.
- "drifting": the conversation has moved away from ${state.kind === "request" ? "what the user actually asked for (e.g. abstract talk instead of concrete, actionable options)" : "the actual topic"}.
- "consensus": the participants essentially agree and are mostly restating that agreement.
- "exhausted": everything relevant has been said; continuing adds nothing.
Fake progress is not progress: participants dividing up tasks, promising to research or deliver something, or acting like a project team count as "drifting" — they are only talking, ${state.kind === "request" ? "the user is the one who will act" : "nobody will act on anything"}.

If "circling" or "drifting", write a short interjection as the moderator (1-3 sentences, in ${language}, addressing the participants): name in a few words where things stand, then ask ONE pointed question — either bringing them back to ${state.kind === "request" ? "concrete options for the user (what exactly, where, effort, time until a first result)" : "the core of the topic or an unresolved point"}, or exposing a gap nobody has addressed${state.kind === "request" ? " (e.g. where exactly the money or result comes from in the favoured approach)" : ""}. Never ask anyone to volunteer, take on a task, or do something outside this conversation.
In "note", give a short reason (one sentence, in ${language}).

Respond ONLY with JSON: {"status": "productive" | "circling" | "drifting" | "consensus" | "exhausted", "interjection": "", "note": ""}`,
      },
    ],
    1500,
    true
  );

  const parsed = parseJson<{ status?: string; interjection?: string; note?: string }>(text);
  if (DEBUG) console.log("[check]", text.replace(/\s+/g, " "));
  const status = CHECK_STATUSES.find((s) => s === parsed?.status) ?? "productive";
  return { status, interjection: parsed?.interjection?.trim() ?? "", note: parsed?.note?.trim() ?? "" };
}

async function agentSpeak(persona: Persona, state: DebateState, cue: string, language: string): Promise<string | null> {
  const last = state.history.at(-1);
  const instruction =
    last?.speaker === "user"
      ? `${state.kind === "request" ? "Der Fragesteller" : "Jemand aus dem Publikum"} hat gerade geschrieben: "${last.content}" — geh direkt darauf ein, aus deiner Sicht.`
      : last?.speaker === "moderator"
        ? `Der Moderator hat gerade gefragt: "${last.content}" — beantworte das konkret aus deiner Sicht.`
        : cue
          ? `(Worauf du jetzt eingehen könntest — nicht wörtlich zitieren: ${cue})`
          : "";

  const roleText =
    state.kind === "request"
      ? `You are one of several advisors helping the user with their request. The user is listening and may chime in; address them as "du". You are not a team building something together — you each recommend what you believe works best. Propose concrete options with real examples (which platform or tool, what exactly to offer or build, a sample niche, a price, effort, time until a first result) and critique the others' proposals concretely, especially where exactly the money or result would come from. Respect the user's stated constraints.
This is only a conversation: you cannot research, build, or deliver anything yourself, and you never promise to. Every action is something the user does. Never assume skills, knowledge, money or contacts the user hasn't mentioned.`
      : `You are in a real, informal discussion — not a formal debate.`;

  const messages: OpenAI.Chat.ChatCompletionMessageParam[] = [
    {
      role: "system",
      content: `You are ${persona.name} — ${persona.role}. ${persona.description}

${roleText}
Talk like a real person: react to what was just said, or come back to an earlier point you still disagree with. Address others by name, ask counter-questions, concede when you're convinced, push back when you're not. Stay true to your perspective.
In the transcript, your own earlier contributions are marked "Du (${persona.name})". Never address yourself or talk about yourself in the third person.
Don't summarize the discussion or restate what everyone agrees on — that's the moderator's job; contribute your own point.
One short paragraph: usually 1-3 sentences, at most ~${MAX_WORDS - 20} words. No greetings, no "As a ..., I think". Never repeat what you or others already said — add something new or reply PASS.
If you honestly have nothing new to add right now, reply with exactly: PASS
Always respond in ${language}.`,
    },
    {
      role: "user",
      content: `Thema: """${state.topic}"""

${contextBlock(state, persona.id)}

${instruction}
Dein Beitrag:`,
    },
  ];

  // One retry when the draft addresses itself or repeats an earlier contribution. The retry gets a
  // stricter rule in the system prompt rather than a complaint in the conversation — feedback as a
  // chat turn makes models apologize publicly ("Sorry, my mistake …").
  for (let attempt = 0; attempt < 2; attempt++) {
    const text = cleanContribution(await chat(messages, 800), persona);
    if (text === null) return null;

    const problem = selfReference(text, persona, state.personas)
      ? `Refer to yourself only as "ich" — your own name "${persona.name}" must not appear in your answer.`
      : isRepeat(text, state)
        ? "Do not reuse sentences from the transcript. Say something genuinely new in your own words, or reply PASS."
        : null;

    if (!problem) return text;
    if (DEBUG) console.log(`[rejected ${persona.name}]`, problem, "|", text.replace(/\s+/g, " "));
    messages[0] = { role: "system", content: `${messages[0].content}\nIMPORTANT: ${problem}` };
  }
  return null;
}

/** Strips self-name prefixes and PASS markers, and caps the length. Returns null for a pass. */
function cleanContribution(text: string, persona: Persona): string | null {
  // Models sometimes prefix their own name ("Anna:" / "**Anna Müller**:" / "Du (Anna Müller):")
  const namePrefix = persona.name.split(/\s+/).map(escapeRegExp).join("|");
  let cleaned = text
    .replace(new RegExp(`^\\**(?:Du\\s*\\()?(?:${namePrefix})(?:\\s+\\S+)?\\)?\\**\\s*:\\s*`, "i"), "")
    .trim();
  // Leading transcript label: "Du (Max Bauer): …" or "Du (Max Bauer) Ich finde …" — but keep
  // "Du (Ben Müller) sprichst …", where "Du" is part of the sentence (handled below).
  cleaned = cleaned.replace(/^\**Du\s*\([^)]*\)\**\s*(?::\s*|(?=[A-ZÄÖÜ]))/, "").trim();
  if (/^PASS\b/i.test(cleaned)) return null;
  cleaned = cleaned
    .replace(/\s*\bPASS\b\.?/g, "")
    // Transcript label leaking into the text: "Du (Ben Müller) sprichst …"
    .replace(/\b(Du|du)\s*\([^)]*\)/g, "$1")
    .trim();
  if (!cleaned) return null;

  const sentences = splitSentences(cleaned.replace(/\s+/g, " "));
  const kept: string[] = [];
  let words = 0;
  for (const s of sentences) {
    const n = s.split(" ").length;
    if (kept.length > 0 && (kept.length >= MAX_SENTENCES || words + n > MAX_WORDS)) break;
    kept.push(s);
    words += n;
  }
  return kept.join(" ");
}

/** Splits at sentence ends, ignoring abbreviations ("z.B.", "Dr.") and numbers ("2.", "2.5"). */
function splitSentences(text: string): string[] {
  const out: string[] = [];
  let start = 0;
  for (const m of text.matchAll(/[.!?]+["“”»*)]*\s+/g)) {
    const end = m.index + m[0].length;
    const lastWord = text.slice(start, m.index + 1).split(" ").at(-1) ?? "";
    const bare = lastWord.toLowerCase().replace(/^[("„*]+/, "").replace(/\.$/, "");
    if (m[0].startsWith(".") && (ABBREVIATIONS.has(bare) || /^\d+$/.test(bare))) continue;
    out.push(text.slice(start, end).trim());
    start = end;
  }
  if (start < text.length) out.push(text.slice(start).trim());
  return out;
}

/** True if the text mentions the speaker's own first name — people don't say their own name. */
function selfReference(text: string, persona: Persona, personas: Persona[]): boolean {
  const own = firstName(persona.name);
  // Only the first name: surnames ("Klein", "Koch") and role-like names ("Content Strategist") are ordinary words
  if (!own || personas.some((p) => p.id !== persona.id && firstName(p.name) === own)) return false;
  // Case-sensitive, so a name that is also a word ("Mark") doesn't trigger on "mark"
  return new RegExp(`(?<![\\p{L}])${escapeRegExp(own)}(?![\\p{L}])`, "u").test(text);
}

const NAME_PREFIXES = new Set(["der", "die", "das", "herr", "frau", "mr", "mrs", "ms"]);

function firstName(name: string): string | undefined {
  return name
    .split(/\s+/)
    .find((t) => t.length > 1 && !t.endsWith(".") && !NAME_PREFIXES.has(t.toLowerCase()));
}

function isRepeat(text: string, state: DebateState): boolean {
  const shingles = (s: string) => {
    const words = s.toLowerCase().replace(/[^\p{L}\p{N}\s]/gu, " ").split(/\s+/).filter(Boolean);
    const out = new Set<string>();
    for (let i = 0; i + 2 < words.length; i++) out.add(`${words[i]} ${words[i + 1]} ${words[i + 2]}`);
    return out;
  };
  const a = shingles(text);
  if (a.size < 4) return false; // too short to judge
  return state.history.slice(-25).some((h) => {
    const b = shingles(h.content);
    let common = 0;
    for (const s of a) if (b.has(s)) common++;
    return common / Math.min(a.size, b.size || 1) > DUPLICATE_THRESHOLD;
  });
}

/** Folds history that has scrolled out of the recent window into the rolling summary. */
async function maybeSummarize(state: DebateState, language: string): Promise<void> {
  const foldUpTo = state.history.length - RECENT_WINDOW;
  if (foldUpTo - state.summarizedUpTo < SUMMARY_BATCH) return;

  const chunk = transcript(state, state.history.slice(state.summarizedUpTo, foldUpTo));
  const text = await chat(
    [
      {
        role: "user",
        content: `Update the running summary of a discussion about """${state.topic}""".

Previous summary:
${state.summary || "(none yet)"}

New contributions:
${chunk}

Write the updated summary in ${language}: for each participant their current position and key arguments${state.kind === "request" ? " or proposed options" : ""}, plus which points are agreed, which are disputed, and which questions are still open. Max. 250 words. Output only the summary.`,
      },
    ],
    1200
  );

  if (text) {
    state.summary = text;
    state.summarizedUpTo = foldUpTo;
  }
}

/**
 * Request mode: merges options proposed in history[optionsUpTo..] into state.options.
 * Runs once at least `minNew` new entries exist, so early ideas aren't lost to summarization.
 */
async function trackOptions(state: DebateState, language: string, minNew: number): Promise<void> {
  const entries = state.history.slice(state.optionsUpTo);
  if (entries.length < minNew) return;

  const known = state.options.map((o) => `- ${o.name} (${o.proposedBy}): ${o.description}`).join("\n");
  const text = await chat(
    [
      {
        role: "user",
        content: `Advisors are discussing this request from a user:
"""${state.topic}"""

Options collected so far:
${known || "(none yet)"}

New contributions:
${transcript(state, entries)}

Return the complete, updated list of distinct concrete options (approaches the user could pursue). Keep every existing option, add new ones, merge duplicates, and enrich descriptions with concrete details from the new contributions (platforms, tools, examples, prices). Max. 10 options. Write in ${language}.

Respond ONLY with JSON: {"options": [{"name": "Short name", "description": "What exactly, with concrete details (1-2 sentences)", "proposedBy": "Name of the advisor"}]}`,
      },
    ],
    1500
  );

  const parsed = parseJson<{ options?: ProposedOption[] }>(text);
  if (parsed?.options?.length) {
    state.options = parsed.options.filter((o) => o?.name).slice(0, 10);
    state.optionsUpTo = state.history.length;
  }
  if (DEBUG) console.log("[options]", state.options.map((o) => o.name).join(" | "));
}

async function writeConclusion(
  state: DebateState,
  plans: Plan[],
  assessed: Assessment[],
  recommendations: { persona: Persona; option: string; reason: string }[],
  language: string
): Promise<string> {
  const sections =
    state.kind === "request"
      ? `**Empfehlung** — which of the concrete plans the user should start with and why, given their constraints (2-3 sentences). It must be one of the plans; follow the advisors' top recommendations unless you have a clear reason, and then say why you deviate.
**Heute & diese Woche** — a numbered checklist of the first 5 concrete actions for the user, taken from the recommended plan (specific: which site, what to create, what price). Use the plan's platforms, prices and numbers exactly — don't invent new ones.
**Alternativen** — the other plans in one line each: what · effort · time until first euro · main risk
**Verworfen** — the options dropped in the reality check, one short line each with the reason
**Offen / prüfen** — facts the user should verify before starting (fees, requirements, availability)
Every action is for the user — the advisors cannot do anything. Use only facts the user actually stated; never attribute skills, knowledge, money or contacts to the user that they didn't mention. Address the user informally (in German: "du", not "Sie").`
      : `**Einigkeit** — what the participants agree on
**Streitpunkte** — what remains disputed, and who stands where
**Offene Fragen** — what would need clarification
**Fazit** — your balanced conclusion and recommendation (2-4 sentences)`;

  const text = await chat(
    [
      {
        role: "user",
        content: `You moderated ${state.kind === "request" ? "an advice round for this request from the user" : "a discussion about"}:
"""${state.topic}"""

Participants: ${state.personas.map((p) => `${p.name} (${p.role})`).join(", ")}

${contextBlock(state)}
${assessed.length ? `\nReality check of all options:\n${assessed.map((a) => `- ${a.option.name}: ${a.keep ? "keep" : "DROPPED"} (fit ${a.fit}/5) — payer: ${a.payer}; ${a.reason}`).join("\n")}\n` : ""}${plans.length ? `\nConcrete plans written by the advisors:\n\n${plans.map((p) => `### ${p.option} (${p.persona.name})\n${p.plan}`).join("\n\n")}\n` : ""}${recommendations.length ? `\nEach advisor's top recommendation:\n${recommendations.map((r) => `- ${r.persona.name}: ${r.option} — ${r.reason}`).join("\n")}\n` : ""}
Write the closing summary in ${language}, using exactly these sections with bold headings:
${sections}
Translate the headings if the language is not German. Use short bullet points ("- "), no tables. Output only the summary.`,
      },
    ],
    6000,
    true
  );
  return text || "(Kein Fazit erhalten)";
}

async function agentVote(
  persona: Persona,
  state: DebateState,
  language: string
): Promise<{ vote: string; reason: string }> {
  const text = await chat(
    [
      {
        role: "system",
        content: `You are ${persona.name} — ${persona.role}. ${persona.description}`,
      },
      {
        role: "user",
        content: `Topic: """${state.topic}"""\n\n${contextBlock(state, persona.id)}\n\nDo you agree with the topic or reject it? Write the reason in ${language}.\n\nRespond ONLY with valid JSON:\n{"vote": "Yes" or "No", "reason": "Short reason (1 sentence)"}`,
      },
    ],
    600
  );

  const parsed = parseJson<{ vote?: string; reason?: string }>(text);
  if (!parsed?.vote) return { vote: "Enthaltung", reason: "Keine Angabe" };
  return { vote: parsed.vote, reason: parsed.reason ?? "" };
}

async function agentRecommend(
  persona: Persona,
  state: DebateState,
  plans: Plan[],
  language: string
): Promise<{ option: string; reason: string }> {
  const text = await chat(
    [
      {
        role: "system",
        content: `You are ${persona.name} — ${persona.role}. ${persona.description}`,
      },
      {
        role: "user",
        content: `Request: """${state.topic}"""\n\n${userInfoBlock(state)}\n\nThe concrete plans:\n\n${plans.map((p, i) => `${i + 1}. ${p.option}\n${p.plan}`).join("\n\n")}\n\nWhich ONE of these plans would you recommend to the user first, from your perspective? Answer in ${language}, addressing the user informally (German: "du"). The user does every step; you can't do anything for them.\n\nRespond ONLY with valid JSON:\n{"plan": <number>, "reason": "Why, and the very first concrete step the user takes today (1-2 sentences)"}`,
      },
    ],
    1500,
    true
  );

  const parsed = parseJson<{ plan?: number | string; reason?: string }>(text);
  const plan = plans[Number(parsed?.plan) - 1];
  if (!plan) return { option: "Keine Angabe", reason: "" };
  return { option: plan.option, reason: parsed?.reason ?? "" };
}

function tallyVotes(votes: Record<string, string>, personas: Persona[], mode: "unanimous" | "majority"): string {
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

/**
 * Summary of older history plus the not-yet-summarized entries verbatim.
 * With `selfId`, that persona's own lines are marked "Du (...)" so small models keep track of who they are.
 */
function contextBlock(state: DebateState, selfId?: string): string {
  const recent = transcript(state, state.history.slice(state.summarizedUpTo), selfId);
  return [
    userInfoBlock(state),
    state.summary ? `Zusammenfassung des bisherigen Verlaufs:\n${state.summary}` : "",
    `Aktueller Verlauf (neueste zuletzt):\n${recent || "(Noch hat niemand etwas gesagt.)"}`,
  ]
    .filter(Boolean)
    .join("\n\n");
}

/** Request mode: the user's constraints and answers, which must never scroll out of a prompt. */
function userInfoBlock(state: DebateState): string {
  if (state.kind !== "request") return "";
  return [
    state.constraints.length
      ? `Vorgaben des Nutzers (jeder Vorschlag muss sie einhalten):\n${state.constraints.map((c) => `- ${c}`).join("\n")}`
      : "",
    state.userAnswers
      ? `Rückfragen an den Nutzer:\n${state.clarifyingQuestions}\nAntwort des Nutzers:\n${state.userAnswers}`
      : "",
  ]
    .filter(Boolean)
    .join("\n\n");
}

function transcript(state: DebateState, entries: HistoryEntry[], selfId?: string): string {
  const userLabel = state.kind === "request" ? "Fragesteller" : "Zuschauerfrage";
  return entries
    .map((h) => {
      if (h.speaker === "user") return `${userLabel}: ${h.content}`;
      if (h.speaker === "moderator") return `Moderator: ${h.content}`;
      const name = state.personas.find((p) => p.id === h.speaker)?.name ?? "?";
      return `${h.speaker === selfId ? `Du (${name})` : name}: ${h.content}`;
    })
    .join("\n\n");
}

function messagesSinceSpoke(state: DebateState, personaId: string): number | null {
  const idx = state.history.findLastIndex((h) => h.speaker === personaId);
  return idx === -1 ? null : state.history.length - 1 - idx;
}

function longestSilent(state: DebateState, pool: Persona[]): Persona {
  return pool.reduce((best, p) => {
    const a = messagesSinceSpoke(state, p.id) ?? Infinity;
    const b = messagesSinceSpoke(state, best.id) ?? Infinity;
    return a > b ? p : best;
  });
}

/** Models don't always echo the id; accept the id or (part of) the name anywhere in the answer. */
function resolvePersona(answer: string, pool: Persona[]): Persona | undefined {
  const norm = (s: string) => s.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
  const a = norm(answer);
  return (
    pool.find((p) => norm(p.id) === a) ??
    pool.find((p) => a.includes(norm(p.id))) ??
    pool.find((p) => a.includes(norm(p.name))) ??
    pool.find((p) => norm(p.name).split(" ").some((part) => part.length > 2 && a.split(" ").includes(part)))
  );
}

function parseJson<T>(text: string): T | null {
  const match = text.match(/\{[\s\S]*\}/);
  if (!match) return null;
  try {
    return JSON.parse(match[0]) as T;
  } catch {
    return null;
  }
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function sys(content: string): Message {
  return { type: "system", content, timestamp: Date.now() };
}
