# Premier League Recruitment Intelligence Platform

Sources of truth: PROJECT_CONTEXT.md (v2.3) and db/schema.sql. Current state: docs/PROGRESS.md.
Read PROJECT_CONTEXT.md sections 2, 3 and 20 at the start of every session. Read other sections only when a prompt names them.

## Hard rules
1. No LLM, chatbot, generative AI or natural-language interface anywhere, including explanations of scores.
2. Never fabricate football data. NULL means "not observed". The database never stores imputed values (D12). Percentages are recomputed from counts.
3. SQL lives only in src/db/. Streamlit pages contain no SQL and no training. Training and inference are separate entry points.
4. Every threshold, weight, date and feature list lives in config/*.yaml, validated by Pydantic. No magic numbers in code.
5. Season scope (D2/D3): the product season is 2024-25 (stats and squads). 2025-26 is loaded for validation only and is never shown in the UI.
6. Valuation features must never include club identity, any Transfermarkt value, contract expiry, transfer fees, any fifa_* or sofifa_* column, or any 2025-26-only column (section 10.4).
7. Release 1 first. Do not start Release 2 work until the MVP gate in section 17.1 passes.
8. Do not redesign the schema. Change it through numbered migrations in db/migrations/, each with an entry in docs/decisions.md. (v1.1 has never run: defects found while applying it in P1.1 may edit db/schema.sql directly, logged.)
9. If the data or the code contradicts PROJECT_CONTEXT.md (every [VERIFY] item is a hypothesis), stop work on that module, report it and propose an amendment. Never work around it silently.
10. Never scrape a website. data/raw/ is git-ignored. Tests use tiny synthetic fixtures in tests/fixtures/ and never touch the network or the real datasets.
11. Every non-trivial scoring or transformation function gets a unit test. `make check` (ruff, black --check, pytest) must pass before you report done.
12. Label every output as Observed, Derived, Model or Optimization, and follow the wording rules in section 19.

## Working agreement
- Before coding, restate the task in at most five bullets and list the files you will create or change. If the prompt says PLAN FIRST, stop there and wait for approval.
- Prefer extending existing code to rewriting it. Modular monolith; no microservices.
- Do not run git commit or git push unless the prompt says so.
- At the end, update docs/PROGRESS.md, append any non-obvious decision to docs/decisions.md, and finish with this report:
  1. Built (files created or changed)
  2. Gate checks (each command and its result)
  3. Numbers the prompt asked for
  4. Contradictions with PROJECT_CONTEXT.md, or surprises
  5. Decisions I made
  6. Open items for the owner

