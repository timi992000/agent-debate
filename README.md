# Agent Debate

Lass KI-Agents über ein Thema streiten. Du gibst eine These oder Anforderung vor — ein Moderator-Agent wählt passende Perspektiven aus, und die Agents diskutieren frei wie in einer echten Runde: Wer etwas zu sagen hat, meldet sich, wer nichts beizutragen hat, bleibt still. Die Diskussion läuft, bis alles gesagt ist, und endet mit einem Fazit.

Läuft vollständig lokal mit [Ollama](https://ollama.com). Kein API-Key nötig.

## Features

- **Themenbasierte Personas** — der Moderator wählt automatisch passende Rollen je nach Thema
- **Freie Diskussion statt Runden** — der Moderator entscheidet nach jedem Beitrag, wer als Nächstes das Wort ergreift; Agents können auch passen
- **Offenes Ende** — der Moderator beendet die Diskussion, wenn sie sich im Kreis dreht oder alles gesagt ist; alternativ per „Beenden“-Button oder bei Erreichen der maximalen Beitragszahl (10–200)
- **These oder Anliegen** — bei einer Streitfrage wird debattiert; bei einem Anliegen („Suche nach…“, Anforderung) berät die Runde dich mit konkreten Optionen
- **Aktiver Moderator** — greift ein, wenn sich die Diskussion im Kreis dreht oder vom Thema abkommt, und beendet sie, wenn nichts Neues mehr kommt
- **Rückfragen zu Beginn** — bei Anliegen fragt der Moderator erst nach Zeit, Fähigkeiten, Budget o. Ä.; deine Antworten werden zu Vorgaben (mit deinen Originalworten), die du bestätigen oder korrigieren kannst. Wenn die Runde an deinen Wünschen hängt, fragt der Moderator dich auch zwischendurch
- **Realitätscheck** — vor den Plänen wird jede Option geprüft: Wer zahlt wirklich? Verstößt sie gegen deine Vorgaben? Jeder Plan wird zusätzlich gegengelesen (inkl. Nachrechnen) und bei Problemen überarbeitet, das Fazit wird gegen deine Vorgaben geprüft
- **Konkrete Pläne** — bei Anliegen schreiben die Berater zum Schluss für die 2–3 besten Optionen je einen umsetzbaren Plan: was genau, wo und womit, erste Woche Tag für Tag, wann der erste Euro kommt, Stolpersteine
- **Fazit** — Einigkeit, Streitpunkte und Empfehlung; bei Anliegen eine Checkliste für heute und diese Woche, Alternativen und Verworfenes. Optional zusätzlich Abstimmung bzw. Top-Empfehlung jedes Teilnehmers
- **Live-Chat-UI** — Nachrichten erscheinen in Echtzeit per SSE
- **Fragen einwerfen** — jederzeit eigene Fragen oder Einwände in die Runde werfen
- **Lange Diskussionen** — ältere Beiträge werden laufend zusammengefasst, damit die Agents den Faden nicht verlieren
- **Verlauf & Export** — jede Diskussion wird automatisch unter `data/sessions/` gespeichert, ist auf der Startseite unter „Frühere Diskussionen“ nachlesbar und lässt sich als Markdown oder JSON herunterladen
- **Ausgabesprache** — Deutsch, English, Français, Español

## Voraussetzungen

- [Node.js](https://nodejs.org) (≥ 20)
- [Ollama](https://ollama.com)

## Setup

```bash
# Ollama starten
ollama serve

# Modell laden (einmalig, ~10 GB)
ollama pull gemma4

# Abhängigkeiten installieren
npm install

# App starten
npm run dev
```

Dann im Browser öffnen: [http://localhost:3000](http://localhost:3000)

## Konfiguration

| Umgebungsvariable | Standard | Beschreibung |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama-Server (ein angehängtes `/v1` wird ignoriert) |
| `OLLAMA_NUM_CTX` | `16384` | Kontextfenster pro Aufruf; Ollamas Standard (4096) schneidet lange Prompts ab |
| `OLLAMA_MODEL` | `gemma4` | Zu verwendendes Modell |
| `OLLAMA_REASONING_EFFORT` | `none` | Denkmodus des Modells (`none`, `low`, `medium`, `high`) |
| `OLLAMA_JUDGE_MODEL` | `gpt-oss:20b`, falls installiert, sonst `OLLAMA_MODEL` | Stärkeres Modell für Moderator-Urteile, Realitätscheck, Pläne und Fazit |
| `OLLAMA_JUDGE_REASONING_EFFORT` | `low` | Denkmodus des Urteils-Modells |
| `DEBATE_DEBUG` | – | Wenn gesetzt, loggt der Server die Sprecherwahl des Moderators |
| `PORT` | `3000` | Port des Webservers |
| `DATA_DIR` | `data/sessions` | Speicherort der gespeicherten Diskussionen |

Anderes Modell verwenden:

```bash
OLLAMA_MODEL=gpt-oss:20b OLLAMA_REASONING_EFFORT=low npm run dev
```

## Empfohlene Modelle

| Modell | Größe | Eignung |
|---|---|---|
| `gemma4` | ~10 GB | Standard. Schnell (2–5 s pro Beitrag), gute Sprecherwahl |
| `gpt-oss:20b` | ~14 GB | Sauberere JSON-Antworten, aber langsamer; Denken lässt sich nur auf `low` reduzieren |

Die Gesprächsbeiträge laufen über `OLLAMA_MODEL`, die wenigen Urteils-Aufrufe über `OLLAMA_JUDGE_MODEL`. Ollama wechselt dazwischen automatisch (~10 s pro Wechsel).

Modelle mit Denkmodus verbrauchen sonst ihr Token-Budget fürs Nachdenken, bevor sie antworten — deshalb steht `OLLAMA_REASONING_EFFORT` standardmäßig auf `none`. Bei 24 GB RAM passt nur eines der beiden Modelle gleichzeitig in den Speicher.
