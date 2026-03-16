import itertools
import pickle
from openai import OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function
from openai.types import CompletionUsage


def assemble_chat_completion(chunks) -> ChatCompletion:
    """Reconstruct a ChatCompletion from streamed ChatCompletionChunk objects."""
    reasoning = ""
    content = ""
    tool_call_idx = -1
    tool_call_args = []
    tool_call_names = []
    tool_call_ids = []
    finish_reason = None
    last_chunk = chunks[-1]

    for chunk in chunks:
        choice = chunk.choices[0] if chunk.choices else None
        if not choice:
            continue
        if choice.finish_reason:
            finish_reason = choice.finish_reason
        delta = choice.delta
        if delta.content:
            content += delta.content
        if hasattr(delta, "reasoning") and delta.reasoning:
            reasoning += delta.reasoning
        if delta.tool_calls:
            for tc in delta.tool_calls:
                if tc.index != tool_call_idx:
                    tool_call_idx = tc.index
                    tool_call_args.append("")
                    tool_call_names.append("")
                    tool_call_ids.append("")
                if tc.function:
                    if tc.function.name:
                        tool_call_names[tc.index] = tc.function.name
                    if tc.function.arguments:
                        tool_call_args[tc.index] += tc.function.arguments
                if tc.id:
                    tool_call_ids[tc.index] = tc.id

    tool_calls = [
        ChatCompletionMessageToolCall(
            id=tool_call_ids[i],
            function=Function(name=tool_call_names[i], arguments=tool_call_args[i]),
            type="function",
        )
        for i in range(len(tool_call_names))
    ] or None

    message = ChatCompletionMessage(
        role="assistant",
        content=content or None,
        tool_calls=tool_calls,
    )
    if reasoning:
        message.reasoning = reasoning

    usage = last_chunk.usage if last_chunk.usage else CompletionUsage(
        prompt_tokens=0, completion_tokens=0, total_tokens=0
    )

    return ChatCompletion(
        id=last_chunk.id,
        choices=[Choice(finish_reason=finish_reason, index=0, message=message)],
        created=last_chunk.created,
        model=last_chunk.model,
        object="chat.completion",
        usage=usage,
    )


import argparse

parser = argparse.ArgumentParser()
parser.add_argument("-n", type=int, default=10, help="Number of iterations")
args = parser.parse_args()

# Load saved kwargs
with open("/Users/rranabha/red_hat_repos/gorilla/berkeley-function-call-leaderboard/kwargs.obj", "rb") as f:
    kwargs_base = pickle.load(f)

print("kwargs keys:", kwargs_base.keys())
print("model:", kwargs_base["model"])
# import pdb; pdb.set_trace()
# kwargs_base['messages'][-1]

# Setup
client = OpenAI(base_url="http://localhost:8000/v1/", api_key="dummy")
valid_tool_names = {t["function"]["name"] for t in kwargs_base.get("tools", [])} if "tools" in kwargs_base else set()
print("valid tools:", valid_tool_names)
print(f"Running {args.n} iterations...\n")

total_invalid = 0

for i in range(1, args.n + 1):
    kwargs = {**kwargs_base, "stream": True}
    chunks = []
    try:
        stream = client.chat.completions.create(**kwargs)
        for chunk in stream:
            chunks.append(chunk)
            choice = chunk.choices[0] if chunk.choices else None
            if choice and choice.delta and choice.delta.tool_calls:
                for tc in choice.delta.tool_calls:
                    if tc.function and tc.function.name and tc.function.name not in valid_tool_names:
                        total_invalid += 1
                        print(f"[Run {i}] [Invalid tool #{total_invalid}] {tc.function.name}, valid: {valid_tool_names}")

        api_response = assemble_chat_completion(chunks)
        msg = api_response.choices[0].message
        if not msg.content and not msg.tool_calls:
            print(f"WARNING: assembled response has neither content nor tool_calls (id={api_response.id})")
            import pdb; pdb.set_trace()
        tool_names = [tc.function.name for tc in (api_response.choices[0].message.tool_calls or [])]
        print(f"[Run {i}/{args.n}] chunks={len(chunks)}, tools={tool_names}, finish={api_response.choices[0].finish_reason}")
    except Exception as e:
        print(f"[Run {i}/{args.n}] ERROR: {e}")

print(f"\nDone. Total invalid tool calls across {args.n} runs: {total_invalid}")
