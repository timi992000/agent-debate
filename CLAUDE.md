# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Multi-agent discussion web app: the user submits a topic, thesis, or requirement; a "moderator" LLM call generates fitting personas, who then discuss freely (no rounds, no fixed speaking order) until the moderator, the user, or a message limit ends it. It closes with a moderator conclusion and optionally a vote. Runs fully locally against Ollama through its OpenAI-compatible API. UI text, README and user-facing strings are in German.

## Commands

```bash
ollama serve && ollama pull gemma4   # prerequisite: local Ollama with a model
npm install
npm run dev      # tsx watch src/server.ts → http://localhost:3000
npm run build    # tsc → dist/
npm start        # node dist/server.js
npx tsc --noEmit # type-check only
```

There is no test suite or linter. To verify behavior, run the server and drive a debate via curl (`POST /api/debate/start`, then read `GET /api/debate/:id/events`). Set `DEBATE_DEBUG=1` to log each moderator decision (and whether the fallback was used) to the server console.

Env vars: `OLLAMA_URL` (default `http://localhost:11434/v1`), `OLLAMA_MODEL` (default `gemma4`), `OLLAMA_REASONING_EFFORT` (default `none`), `OLLAMA_JUDGE_MODEL` (default: `gpt-oss:20b` if installed, else `OLLAMA_MODEL`), `OLLAMA_JUDGE_REASONING_EFFORT` (default `low`), `PORT` (default `3000`), `DATA_DIR` (default `data/sessions`, gitignored — point it at a temp dir when testing).

## Architecture

- `src/debate.ts` — `runDebate(opts, control)` is an **async generator** yielding `Message`s for the whole lifecycle. `createPersonas` also classifies the input as `kind: "debate"` (a thesis to argue) or `"request"` (the user wants advice/a solution). The kind changes most prompts. Request mode starts with a clarify phase: the moderator posts `clarify` questions and `waitForAnswer` blocks (polling `control`, up to `CLARIFY_TIMEOUT_MS`) until the user answers or hits skip (`POST /api/debate/:id/skip`); `extractConstraints` then turns request + answers into `state.constraints`, which `userInfoBlock` injects into every prompt so they never scroll out. In request mode personas are advisors addressing the user as "du" who may not pretend to act outside the conversation (models otherwise drift into role-playing a project team that "will research and deliver"), and instead of a yes/no vote each persona names a top recommendation (`agentRecommend`, no tally). The core is a turn loop:
  1. Pull queued user questions from `control.takeQuestions()` into history; check `control.stopRequested()`.
  2. Every `CHECK_INTERVAL` messages, `moderatorCheck` rates the recent stretch (`productive | circling | drifting | consensus | exhausted`). Circling/drifting posts a visible `moderator` interjection (also added to history as speaker `"moderator"`, so the next speaker answers it); a second non-productive check in a row, `consensus`, or `exhausted` ends the discussion.
  3. `chooseNextSpeaker` — one moderator LLM call picks the next speaker (excluding the last speaker and anyone who just passed) and may set `end`. Ending is only honored after `agentCount * 2` messages and not while a user question is unanswered.
  4. `agentSpeak` — the persona replies, or answers `PASS` (returns `null`, not shown). `MAX_CONSECUTIVE_PASSES` passes in a row end the discussion. Output goes through `cleanContribution` (strips name prefixes, stray `PASS`, leaked `Du (…)` labels; caps at `MAX_SENTENCES`/`MAX_WORDS` with abbreviation-aware `splitSentences`). Drafts where the persona names itself (`selfReference`, first name only) or copies an earlier message (`isRepeat`, word-trigram overlap) are regenerated once with an extra rule appended to the *system* prompt — not as a chat turn, which makes models apologize in-character.
  5. Request mode: `trackOptions` merges every proposed option into `state.options` (batched), so early ideas survive the rolling summary.
  6. `maybeSummarize` folds history older than `RECENT_WINDOW` into `state.summary`, so prompts stay bounded on long debates. All prompts build context via `contextBlock()` (summary + unsummarized entries); passing `selfId` labels that persona's own lines `Du (Name)`, which is what keeps small models from confusing who they are.
  After the loop: no messages → no conclusion (it would be invented). Request mode then runs `finishRequest`: `assessOptions` reality-checks every tracked option (who pays, constraint violations, fit 1–5; posted as a moderator message), `pickForPlans` takes the best kept ones, `writePlan` writes a structured plan per option (`type: "plan"`, not length-capped), `reviewPlan` lists problems and triggers one revision, advisors pick their favourite *plan* (`agentRecommend`), and `writeConclusion` builds the action checklist from plans, assessments and recommendations. Debate mode: conclusion, then optional yes/no votes.
- **Two models.** `chat(messages, maxTokens, judge)` routes frequent conversational calls (speaker choice, contributions, summaries, option tracking) to `MODEL` and the rare judgment calls (clarifying questions, constraints, `moderatorCheck`, reality check, plans + review, recommendations, conclusion) to `JUDGE_MODEL`, resolved at startup via top-level await. Ollama swaps models on demand (~10 s each on 24 GB), so don't move per-turn calls to the judge. Reasoning tokens count against `max_tokens`, so judge calls that end with `finish_reason: "length"` are retried with a doubled budget (up to `MAX_JUDGE_TOKENS`); a plan revision that still comes back incomplete (`isCompletePlan`) is discarded in favour of the draft.
- All LLM calls go through `chat()`, which always sends `reasoning_effort`. This matters: thinking models (gemma4, gpt-oss) otherwise spend the whole `max_tokens` budget on reasoning and return empty or truncated content. Keep `max_tokens` generous; length is controlled by the prompt.
- Model output is not trusted to be well-formed: JSON is extracted by regex (often wrapped in ```json fences), and `resolvePersona` accepts an id or a persona name anywhere in the answer because models frequently return names instead of `agent-N`. Unresolvable answers fall back to `longestSilent`.
- `src/server.ts` — Express. `POST /api/debate/start` returns an id immediately and runs the generator in the background. `GET /api/debate/:id/events` is SSE; messages emitted before the client connects are buffered in `messageBuffers`. `POST /api/debate/:id/question` and `POST /api/debate/:id/stop` feed the `DebateControl` object (question queue + stop flag), which the turn loop polls between turns — a stop takes effect after the current LLM call. All state is in-memory `Map`s, cleaned up shortly after `done`/`error`.
- `src/sessions.ts` — persistence. `emit()` in the server passes every message to `recordMessage`, which keeps the live session in memory and rewrites `<DATA_DIR>/<id>.json` after each change (serialized per session, tmp file + rename). User questions are recorded as `type: "user"` messages; `typing` is never stored. A file still marked `running` with no live debate is reported as `aborted` (server stopped mid-debate). `toMarkdown` renders the export. Session ids are validated against a UUID pattern before touching the filesystem. Routes: `GET /api/sessions`, `GET /api/sessions/:id`, `GET /api/sessions/:id/export?format=md|json`, `DELETE /api/sessions/:id` (refused while running).
- `src/types.ts` — `Message.type` is the contract between backend and frontend (also rendered by `toMarkdown` in `sessions.ts`). `typing` announces the chosen speaker before their LLM call (may be followed by nothing if they pass); `personas` carries the persona array as a JSON string in `content`.
- `public/index.html` — vanilla HTML/CSS/JS, no build step. It switches on `msg.type`; adding a message type requires updating both `types.ts` and this file. User questions are rendered locally on send, not echoed over SSE. Archived sessions are replayed through the same `handleMessage` (read-only: question bar and typing indicator hidden).

Local imports use `.js` extensions (ESM, `"type": "module"`, `moduleResolution: bundler`). TS target is ES2023 (`findLast` etc.).
