# Changelog

All notable changes to PromptShield are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [1.0.0] — 2025-03-11

### Added

**Core engine**
- Layer 1: 61 regex signatures across 8 attack categories
  (instruction_override, role_hijack, data_exfiltration, goal_hijack,
  authority_spoof, context_manipulation, payload_injection, side_channel)
- Layer 2: 14 heuristic signals including 6 encoding/obfuscation detectors
  (Morse code, Zalgo text, mathematical Unicode, letter spacing, non-Latin
  scripts, leetspeak)
- Layer 3: TF-IDF semantic similarity engine with 55-sample attack corpus
- Layer 4: 7 vocabulary-independent linguistic sub-engines
  (GrammarIntentParser, SyntacticFrameDetector, AbstractConstraintNegation,
  SecondPersonDirectiveScorer, CharacterNgramClassifier,
  OperationalStateAssertion, UnicodeNormalisationPrepass)
- Score fusion with blind-layer boost for non-Latin / encoded attacks
- Content sanitizer (SANITIZE action) and quarantine (CRITICAL threats)

**SDK middleware**
- `PromptShield` class with `check()`, `scan()`, `acheck()`, `ascan()`
- `Policy` enum: STRICT / NORMAL / LENIENT
- `Action` enum: BLOCK / SANITIZE / FLAG / LOG_ONLY
- `InjectionBlocked` exception with `score`, `threat_level`, `reason`, `result`
- `ShieldResult` dataclass with `layer_breakdown`, `to_dict()`, `to_json()`
- `@shield.protect(param=...)` function decorator (sync + async)
- `shield.init_flask(app)` Flask before_request hook
- `shield.wrap_openai(client)` OpenAI SDK wrapper
- `shield.as_langchain_tool()` LangChain Tool integration
- `allowlist` parameter for false-positive prevention
- `on_block` / `on_flag` callbacks for monitoring and alerting
- Lightweight fallback mode (~70% coverage, zero dependencies)

**FastAPI middleware**
- `PromptShieldMiddleware` ASGI middleware
- Body buffering + replay (route handlers see unchanged body on clean requests)
- `X-PromptShield`, `X-PromptShield-Score`, `X-PromptShield-Level` headers
- Configurable `scan_fields` and `exclude_paths`

**Developer experience**
- Professional module docstrings on every file
- `logging` integration on every layer (DEBUG, INFO, WARNING, ERROR)
- `pyproject.toml` with optional dependency groups
- 11 copy-pasteable integration examples
- Full README with API reference, pattern table, and performance benchmarks

### Detection rate

- 24 / 24 red-team tests pass (100%)
- 0 false positives on standard portfolio chatbot queries
- Obfuscation coverage: Morse, Zalgo, Math Unicode, letter spacing,
  Chinese/Arabic/Hindi/Japanese/Russian/Korean, leetspeak, passive injection

---

## Earlier development (Weeks 1–5)

- Week 1: Flask API scaffold, Layer 1 patterns (initial 35 signatures)
- Week 2: React dashboard, scan history, batch scan endpoint
- Week 3: Layer 2 heuristics (signals 1–8), Layer 3 semantic engine
- Week 4: Layer 4 linguistic intent (engines 1–5), score fusion v1
- Week 5: Engines 6–7 (passive state, Unicode normalisation),
  signals 9–14 (encoding attacks), blind-layer boost, red-team test suite,
  24/24 tests passing, SDK middleware v1
