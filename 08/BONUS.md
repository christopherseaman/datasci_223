# Week 08 Bonus: framework and deployment details

## Specialized orchestration

Use specialist agents when the subtasks have different evidence or schemas. Keep the orchestrator responsible for assignment, merge rules, error handling, and human review. A specialist must not gain broader permissions merely because the orchestrator delegated work.

## MCP setup

MCP servers expose tools, resources, and prompt templates through a protocol. A local server can use stdio; a remote server can use HTTP. Treat server configuration as code. Review command paths, credentials, filesystem roots, and read versus write capabilities before connection.

## Framework comparison

The OpenAI Agents SDK provides agents, tools, guardrails, handoffs, tracing, and structured outputs. LangGraph emphasizes explicit state graphs. Other frameworks vary in retry, persistence, and tracing behavior. Compare the same trace contract across frameworks instead of comparing marketing labels.

For an optional provider-backed run, follow the current [Agents SDK running guide](https://openai.github.io/openai-agents-python/running_agents/) and preserve the harness trace. The offline demos remain the assessed path.

## Production checklist

- Keep tool permissions narrower than user permissions.
- Record model inputs, tool arguments, source IDs, and stop reasons.
- Redact secrets and protected data before logging.
- Bound turns, tokens, retries, latency, and spend.
- Add a human route for missing or conflicting evidence.
- Evaluate held-out cases with known source IDs.
