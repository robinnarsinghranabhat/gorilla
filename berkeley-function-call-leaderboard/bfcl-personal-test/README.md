# BFCL Personal Debug & Testing Notes

## Summary

Debug instrumentation added to BFCL to investigate **invalid tool call generation** by vLLM-served models (specifically `openai/gpt-oss-20b`). The changes add invalid tool counting, streaming support, and debug identity tracking across both OpenAI API styles.

## Changes Made

### 1. Invalid Tool Call Detection (`openai_response.py`, `openai_completion.py`)

Both `OpenAIResponsesHandler` and `OpenAICompletionsHandler` now detect when the model generates a tool call whose name is **not in the set of tools supplied in the request**.

- Uses a thread-safe `itertools.count(1)` counter (`_invalid_tool_counter`) on each handler instance.
- Prints `[Invalid tool #N] <name>, valid: {<valid_names>}` when a mismatch is found.
- Works in both **streaming** and **non-streaming** modes.

#### Responses API (`openai_response.py`)
- **Non-streaming**: checks `api_response.output` items where `item.type == "function_call"`.
- **Streaming**: checks `ResponseFunctionCallArgumentsDoneEvent` events where `event.name` is invalid.
- Streaming yields `event.response` from the `response.completed` event as the final `Response` object.

#### Chat Completions API (`openai_completion.py`)
- **Non-streaming**: checks `api_response.choices[0].message.tool_calls`.
- **Streaming**: checks `ChoiceDeltaToolCall` chunks where `tc.function.name` is set.
- Streaming requires reassembly — `_assemble_chat_completion(chunks)` reconstructs a full `ChatCompletion` from streamed `ChatCompletionChunk` objects (following vLLM's accumulation pattern from their examples).

### 2. Streaming Support via `ModelConfig` (`model_config.py`)

- Added `stream: bool = False` field to `ModelConfig` dataclass.
- Flows through `build_handler()` -> handler `__init__` -> `self.stream` -> `_query_FC()` adds `kwargs["stream"] = True`.
- Four model configs added for `openai/gpt-oss-20b`:

| Registry Name | Handler | Stream |
|---|---|---|
| `openai-resp-stream/gpt-oss-20b` | OpenAIResponsesHandler | Yes |
| `openai-resp/gpt-oss-20b` | OpenAIResponsesHandler | No |
| `openai-cc-stream/gpt-oss-20b` | OpenAICompletionsHandler | Yes |
| `openai-cc/gpt-oss-20b` | OpenAICompletionsHandler | No |
| `vllm/openai/gpt-oss-20b` | OpenAIResponsesHandler | No (Llama Stack) |

### 3. Debug Identity Tracking (`base_handler.py`)

- `self._debug_id` is set before each `_query_FC()` call with format: `ID: <test_id>, Turn: <N>, Step: <N>`.
- Available in handlers via `getattr(self, '_debug_id', 'unknown')` for request metadata or conditional breakpoints.

### 4. Invalid Tool Count Written to File (`_llm_response_generation.py`)

- After all runs complete, the total invalid tool count is written to `{RESULT_PATH}/{model_name}/invalid_tools.txt`.
- Only writes if `invalid_count > 0`.

### 5. Ready Queue Randomization (commented out) (`_llm_response_generation.py`)

- Code for randomizing thread pool execution order via `random.random()` sort keys is present but **commented out**.
- Original deterministic `sort_key` ordering is active.
- Also includes commented-out code for prioritizing a specific test case (e.g., `multi_turn_base_22`) by assigning priority `-1`.

### 6. Threading Debug Gate (partially wired) (`openai_response.py`)

- `self._debug_gate = threading.Event()` is initialized but usage is commented out.
- Intended to pause all other threads when hitting a breakpoint on invalid tool detection.

## Test Scripts

### `test_stream_assemble.py`
- Loads pickled kwargs (`kwargs_cc.obj`), runs N streaming iterations against vLLM, counts invalid tools, and assembles responses.
- Usage: `python test_stream_assemble.py -n 50`

### `test_assemble_chunks.py`
- Loads pickled streaming chunks (`chunks.obj`) and runs `assemble_chat_completion()` offline.
- For debugging the chunk-to-ChatCompletion assembly without a running server.

## Pickled Object Files (not committed)

| File | Contents | Saved From |
|---|---|---|
| `kwargs.obj` | Responses API request kwargs | `openai_response.py` `generate_with_backoff` |
| `kwargs_cc.obj` | Chat Completions API request kwargs | `openai_completion.py` `generate_with_backoff` |
| `chunks.obj` | List of `ChatCompletionChunk` from streaming | `openai_completion.py` streaming loop |
| `Fruits.obj` | (unknown / unrelated) | - |

## Observations

- Responses API generates **significantly fewer** invalid tool calls than Chat Completions API (both streaming and non-streaming modes).
- This holds across the same model (`openai/gpt-oss-20b`) served by the same vLLM instance.


## In progress
- Replicate issue when, vllm gpt-oss-20b generates output with 

Both content and reasoning None. 
In this case, such an message on multi-turn -> Gives invalid Input 400 Error


- Replicate issue when, vllm gpt-oss-20b generates invalid tool call

`python test_stream_assemble.py -n 100` Should do it ! 