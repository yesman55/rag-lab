# Prompting and safety checks

The system prompt sets the model's role and the rules for using retrieved text. In RAG Lab it asks the model to search before answering, cite passage ids in square brackets, and say plainly when the knowledge base does not contain the answer.

## Citations and grounding

Citations make answers checkable. After generation, RAG Lab extracts every cited id and compares it with the ids that the search tool actually returned. An answer with no citations, or with citations the model never saw, is reported as ungrounded. This does not prove each claim is supported, but it catches the most common failure: an answer that ignores retrieval.

## Refusals

A request can be declined by the model or by a safety classifier. The API reports this with a refusal stop reason, sometimes before any text is produced, so the application must check the stop reason before reading the response content. RAG Lab opts into server-side fallbacks, which re-run a declined request on a fallback model automatically.

## Prompt caching

The tool definitions and system prompt are the same on every request, and within the tool loop each call repeats the whole conversation so far. Prompt caching lets the API reuse that unchanged prefix, which cuts cost and latency. Anything that changes per request, such as a timestamp, should come after the cached part.
