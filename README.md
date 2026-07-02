# Agent Debate

Lass KI-Agents über ein Thema streiten. Du gibst eine These vor — ein Moderator-Agent wählt passende Perspektiven aus, die Agents diskutieren in mehreren Runden, und am Ende wird abgestimmt.

Läuft vollständig lokal mit [Ollama](https://ollama.com). Kein API-Key nötig.

## Features

- **Themenbasierte Personas** — der Moderator wählt automatisch passende Rollen je nach Thema
- **Konfigurierbar** — Teilnehmerzahl (2–7), Diskussionsrunden (1–6), Abstimmungsmodus
- **Live-Chat-UI** — Nachrichten erscheinen in Echtzeit per SSE
- **Fragen einwerfen** — während der Debatte eigene Fragen an die Runde stellen
- **Abstimmungsmodi** — Mehrheit, Einstimmig, oder nur Diskussion ohne Abstimmung
- **Ausgabesprache** — Deutsch, English, Français, Español

## Voraussetzungen

- [Node.js](https://nodejs.org) (≥ 20)
- [Ollama](https://ollama.com)

## Setup

```bash
# Ollama starten
ollama serve

# Modell laden (einmalig, ~2 GB)
ollama pull llama3.2

# Abhängigkeiten installieren
npm install

# App starten
npm run dev
```

Dann im Browser öffnen: [http://localhost:3000](http://localhost:3000)

## Konfiguration

| Umgebungsvariable | Standard | Beschreibung |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434/v1` | Ollama API-Endpunkt |
| `OLLAMA_MODEL` | `llama3.2` | Zu verwendendes Modell |
| `PORT` | `3000` | Port des Webservers |

Anderes Modell verwenden:

```bash
OLLAMA_MODEL=qwen2.5 npm run dev
```

## Empfohlene Modelle

| Modell | Größe | Eignung |
|---|---|---|
| `llama3.2` | ~2 GB | Gut für Deutsch und Englisch |
| `qwen2.5` | ~4 GB | Stark mehrsprachig, folgt Anweisungen besser |
| `mistral` | ~4 GB | Gut für Französisch |
