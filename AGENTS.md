# AGENTS.md

Guidance for contributors and coding agents working on `pi-ollama`.

## Project goal

Make Ollama model management in pi zero-maintenance by auto-discovering models and registering provider config dynamically.

This is a personal fork of jamesjfoong/pi-ollama: beyond upstream behavior, it consumes Ollama-standard metadata from `/api/show` and targets any Ollama-compatible server (custom inference proxies), not just Ollama.

## Scope

- Auto-discovery from OpenAI-compatible endpoint (`/v1/models`)
- Fallback discovery from native Ollama endpoint (`/api/tags`)
- Runtime commands (`/ollama-setup`, `/ollama-refresh`, `/ollama-status`)
- Safe config persistence (`~/.pi/agent/pi-ollama.json`)
- Standard-metadata consumption from `/api/show` (thinking levels, `num_predict`, `thinking_control`)

## Coding rules

1. Keep the extension dependency-light (prefer Node built-ins only).
2. Preserve backward compatibility with existing `~/.pi/agent/models.json` fallback.
3. Never hardcode user secrets in code or docs.
4. Keep startup resilient: discovery failures should warn, not crash.
5. Keep diffs small and focused.

## Release policy

- This fork is **not published to npm** (the `@jamesjfoong/pi-ollama` name belongs to upstream); distribute via `pi install git:` only.
- Use git tags only after manual verification in real pi sessions.
- Update `package.json` version and `CHANGELOG.md` before tagging so pi shows fork updates.

## Test checklist (manual)

- Extension loads in pi (`pi -e ...`)
- `/ollama-status` shows discovered models
- `/ollama-refresh` updates model list
- `/ollama-setup` persists config and re-registers provider
- Works with both local and remote Ollama endpoints
