import pickle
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


with open("/Users/rranabha/red_hat_repos/gorilla/chunks.obj", "rb") as f:
    chunks = pickle.load(f)

print(f"Total chunks: {len(chunks)}")
print(f"First chunk: {chunks[0]}")
print(f"Last chunk: {chunks[-1]}")
import pdb; pdb.set_trace()
api_response = assemble_chat_completion(chunks)

print(f"\nAssembled ChatCompletion:")
print(f"  id: {api_response.id}")
print(f"  model: {api_response.model}")
print(f"  finish_reason: {api_response.choices[0].finish_reason}")
print(f"  content: {api_response.choices[0].message.content}")
print(f"  tool_calls: {api_response.choices[0].message.tool_calls}")
print(f"  usage: {api_response.usage}")
if hasattr(api_response.choices[0].message, "reasoning"):
    print(f"  reasoning: {api_response.choices[0].message.reasoning[:200]}...")
