## GPT-OSS-20b

### Vllm
-> max-token-len error | skippable
-> McpTool Response in Multi-Turn Scenario
        ID: base_2, Turn: 2, Step: 4

- BFCL responses inputs has McpCall. Not handled by vllm
-> max model length error : 
Error code: 400 - {'error': {'message': 'The engine prompt length 8221 exceeds the max_model_len 8192. Please reduce prompt.', 'type': 'invalid_request_error', 'param': 'input', 'code': 400}}

Error log on gorilla side
```
❗️❗️ Test case ID: multi_turn_miss_func_18, Error: Error code: 400 - {'error': {'message': 'Unknown input type: mcp_call', 'type': 'BadRequestError', 'param': None, 'code': 400}}
```
### ls-vllm

#### Error Type 1 | List index out of range

bfcl test ids : 
- ID: base_22, Turn: 1, Step: 2
- ID: base_28, Turn: 0, Step: 3

##### llamastack
```
ERROR    2026-03-12 17:59:40,702 llama_stack.providers.inline.agents.meta_reference.responses.streaming:645             
         agents::meta_reference: Unexpected 'APIError' error during response generation                                 
         ╭───────────────────────────────────── Traceback (most recent call last) ─────────────────────────────────────╮
         │ /Users/rranabha/red_hat_repos/llama-stack/src/llama_stack/providers/inline/agents/meta_reference/responses/ │
         │ streaming.py:533 in create_response                                                                         │
         │                                                                                                             │
         │    530 │   │   │   │                                                                                        │
         │    531 │   │   │   │   # Process streaming chunks and build complete response                               │
         │    532 │   │   │   │   completion_result_data = None                                                        │
         │ ❱  533 │   │   │   │   async for stream_event_or_result in                                                  │
         │        self._process_streaming_chunks(completion_result, output_messages):                                  │
         │    534 │   │   │   │   │   all_m.append(stream_event_or_result)                                             │
         │    535 │   │   │   │   │   if isinstance(stream_event_or_result, ChatCompletionResult):                     │
         │    536 │   │   │   │   │   │   completion_result_data = stream_event_or_result                              │
         │                                                                                                             │
         │ /Users/rranabha/red_hat_repos/llama-stack/src/llama_stack/providers/inline/agents/meta_reference/responses/ │
         │ streaming.py:934 in _process_streaming_chunks                                                               │
         │                                                                                                             │
         │    931 │   │   reasoning_text_accumulated = []                                                              │
         │    932 │   │   refusal_text_accumulated = []                                                                │
         │    933 │   │                                                                                                │
         │ ❱  934 │   │   async for chunk in completion_result:                                                        │
         │    935 │   │   │   chat_response_id = chunk.id                                                              │
         │    936 │   │   │   chunk_created = chunk.created                                                            │
         │    937 │   │   │   chunk_model = chunk.model                                                                │
         │                                                                                                             │
         │ /Users/rranabha/red_hat_repos/llama-stack/src/llama_stack/core/routers/inference.py:300 in                  │
         │ stream_tokens_and_compute_metrics_openai_chat                                                               │
         │                                                                                                             │
         │   297 │   │   choices_data: dict[int, dict[str, Any]] = {}                                                  │
         │   298 │   │                                                                                                 │
         │   299 │   │   try:                                                                                          │
         │ ❱ 300 │   │   │   async for chunk in response:                                                              │
         │   301 │   │   │   │   # Skip None chunks                                                                    │
         │   302 │   │   │   │   if chunk is None:                                                                     │
         │   303 │   │   │   │   │   continue                                                                          │
         │                                                                                                             │
         │ /Users/rranabha/red_hat_repos/llama-stack/src/llama_stack/providers/utils/inference/openai_mixin.py:308 in  │
         │ _gen                                                                                                        │
         │                                                                                                             │
         │   305 │   │   │   new_id = f"cltsd-{uuid.uuid4()}" if self.overwrite_completion_id else None                │
         │   306 │   │   │                                                                                             │
         │   307 │   │   │   async def _gen():                                                                         │
         │ ❱ 308 │   │   │   │   async for chunk in resp:                                                              │
         │   309 │   │   │   │   │   if new_id:                                                                        │
         │   310 │   │   │   │   │   │   chunk.id = new_id                                                             │
         │   311 │   │   │   │   │   yield chunk                                                                       │
         │                                                                                                             │
         │ /Users/rranabha/red_hat_repos/llama-stack/.venv/lib/python3.12/site-packages/openai/_streaming.py:147 in    │
         │ __aiter__                                                                                                   │
         │                                                                                                             │
         │   144 │   │   return await self._iterator.__anext__()                                                       │
         │   145 │                                                                                                     │
         │   146 │   async def __aiter__(self) -> AsyncIterator[_T]:                                                   │
         │ ❱ 147 │   │   async for item in self._iterator:                                                             │
         │   148 │   │   │   yield item                                                                                │
         │   149 │                                                                                                     │
         │   150 │   async def _iter_events(self) -> AsyncIterator[ServerSentEvent]:                                   │
         │                                                                                                             │
         │ /Users/rranabha/red_hat_repos/llama-stack/.venv/lib/python3.12/site-packages/openai/_streaming.py:193 in    │
         │ __stream__                                                                                                  │
         │                                                                                                             │
         │   190 │   │   │   │   │   if not message or not isinstance(message, str):                                   │
         │   191 │   │   │   │   │   │   message = "An error occurred during streaming"                                │
         │   192 │   │   │   │   │                                                                                     │
         │ ❱ 193 │   │   │   │   │   raise APIError(                                                                   │
         │   194 │   │   │   │   │   │   message=message,                                                              │
         │   195 │   │   │   │   │   │   request=self.response.request,                                                │
         │   196 │   │   │   │   │   │   body=data["error"],                                                           │
         ╰─────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
         APIError: list index out of range                                                                              
> /Users/rranabha/red_hat_repos/llama-stack/src/llama_stack/providers/inline/agents/meta_reference/responses/openai_responses.py(718)create_openai_response()
```

##### vllm
``` 
(APIServer pid=79884) INFO:     127.0.0.1:37134 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=79884) ERROR 03-12 21:58:01 [serving.py:1333] Error in chat completion stream generator.
(APIServer pid=79884) ERROR 03-12 21:58:01 [serving.py:1333] Traceback (most recent call last):
(APIServer pid=79884) ERROR 03-12 21:58:01 [serving.py:1333]   File "/home/ec2-user/vllm/vllm/entrypoints/openai/chat_completion/serving.py", line 1205, in chat_completion_stream_generator
(APIServer pid=79884) ERROR 03-12 21:58:01 [serving.py:1333]     args = tool_parser.prev_tool_call_arr[index].get(
(APIServer pid=79884) ERROR 03-12 21:58:01 [serving.py:1333]            ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^
(APIServer pid=79884) ERROR 03-12 21:58:01 [serving.py:1333] IndexError: list index out of range
```

#### Error Type 2 


Bfcl test id : 
- ID: long_context_78, Turn: 0, Step: 7
- ID: miss_param_18, Turn: 2, Step: 7
- ID: miss_param_3, Turn: 1, Step: 2
##### Vllm
```
(APIServer pid=79884) INFO:     127.0.0.1:50058 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=79884) ERROR 03-12 22:02:31 [serving.py:1333] Error in chat completion stream generator.
(APIServer pid=79884) ERROR 03-12 22:02:31 [serving.py:1333] Traceback (most recent call last):
(APIServer pid=79884) ERROR 03-12 22:02:31 [serving.py:1333]   File "/home/ec2-user/vllm/vllm/entrypoints/openai/chat_completion/serving.py", line 783, in chat_completion_stream_generator
(APIServer pid=79884) ERROR 03-12 22:02:31 [serving.py:1333]     harmony_parser.process(token_id)
(APIServer pid=79884) ERROR 03-12 22:02:31 [serving.py:1333]   File "/home/ec2-user/vllm/.venv/lib/python3.12/site-packages/openai_harmony/__init__.py", line 637, in process
(APIServer pid=79884) ERROR 03-12 22:02:31 [serving.py:1333]     self._inner.process(token)
(APIServer pid=79884) ERROR 03-12 22:02:31 [serving.py:1333] openai_harmony.HarmonyError: unexpected tokens remaining in message header: Some("to=functions.list_users")
```



## from vllm responses
echo<|channel|>commentry # Extremely Common
echo<|channel|>
du<|channel|>
posting_get_login_status<|channel|>commentry
commentry>?<|channel|>commentry


Total invalid tools count -> 155

## from llamastack (streaming chat-completions)

echo<|channel|>commentry # Common
get_order_history<|channel|>commentary<|channel|>commentary # relatively common
place_order<|channel|>commentary<|channel|>commentary

Total invalid tools count -> around 500; even at just few minutes of run

