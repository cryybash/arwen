# Security & privacy

## Reporting a vulnerability

Please **do not open a public issue** for a security problem. Use GitHub's
private vulnerability reporting on this repository (Security → Report a
vulnerability), or contact the maintainers through the repository. Include
what you found, how to reproduce it, and the impact. You will get an
acknowledgement and a fix or mitigation plan as soon as possible.

## What Arwen stores, and where

Everything that stores user content stays on the machine:

| Data | Location | Permissions |
|---|---|---|
| Saved model / 9router / think settings | `~/.config/arwen/config.json` | `0600` |
| User memory | `~/.config/arwen/memory.md` | `0600` |
| Conversations, prompt history, task state, RAG store | `~/.cache/arwen/` | `0700` |
| Project memory | `ARWEN.md` in the project | your project's permissions |

Data is capped and pruned (task state expires, conversation history is
trimmed). Secrets (private keys, tokens, cloud credentials) are redacted
before anything is written.

## Network behaviour

- **No telemetry, analytics, crash reporting or phone-home.** Ever.
- Ollama calls go only to `ARWEN_OLLAMA_URL` (default `localhost:11434`).
- Web search/fetch run only when a tool needs them.
- 9router is opt-in: no key, no calls. When a 9router model is selected,
  turns leave the machine through the configured gateway, and Arwen says so.
- Inside the Void editor, the model stays Arwen's own; Void withholds buffer
  text from a model that is not local, and from a session with no model.

## Permission layer

`arwen.py` / `safety.py` gate destructive commands, sensitive paths
(`.ssh`, `.env`, keys), writes outside the working root, and writes to
Arwen's own source. Plan mode blocks writes outright. The unittest suite
asserts these guardrails; a change that weakens them fails the suite.

## Supported versions

Security fixes land on `main`. Use the latest commit.
