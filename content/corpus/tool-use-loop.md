# The tool-use loop

Tool use lets a model ask the application to run a function. The application describes each tool with a name, a description and a JSON schema for its input. When the model wants a tool, it stops with a tool_use stop reason and includes one or more tool calls in its response.

## Running the loop

The application runs each requested tool, sends the results back in a single user message, and calls the model again. This repeats until the model stops for a reason other than tool use, usually because it has finished its answer. RAG Lab caps the loop at six model calls so a confused model cannot run forever.

When the model asks for several tools at once, all of their results go back together in one message. Splitting them across messages works, but it teaches the model to stop making parallel calls.

## Errors and unknown tools

If a tool fails, the application still returns a tool result, marked as an error, with a short message explaining what went wrong. The model can then retry with a corrected input or explain the problem. Dropping a failed call entirely leaves the model waiting for a result that never arrives.

## Strict schemas

Marking a tool as strict makes the API guarantee that the tool input matches its schema exactly. The application should still check inputs at the boundary, since a tool is where model output turns into real actions.
