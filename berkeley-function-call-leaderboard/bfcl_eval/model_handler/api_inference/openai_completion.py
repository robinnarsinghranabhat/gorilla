import itertools
import json
import os
import re
import threading
import time
from collections import defaultdict
from typing import Any

from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
from bfcl_eval.model_handler.base_handler import BaseHandler
from bfcl_eval.constants.enums import ModelStyle
from bfcl_eval.model_handler.utils import (
    convert_to_function_call,
    convert_to_tool,
    default_decode_ast_prompting,
    default_decode_execute_prompting,
    format_execution_results_prompting,
    retry_with_backoff,
    system_prompt_pre_processing_chat_model,
)
from openai import OpenAI, RateLimitError
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function
from openai.types import CompletionUsage


class OpenAICompletionsHandler(BaseHandler):
    def __init__(
        self,
        model_name,
        temperature,
        registry_name,
        is_fc_model,
        **kwargs,
    ) -> None:
        super().__init__(model_name, temperature, registry_name, is_fc_model, **kwargs)
        self.model_style = ModelStyle.OPENAI_COMPLETIONS
        self.client = OpenAI(**self._build_client_kwargs())
        self.stream = kwargs.get("stream", False)
        self.strip_channel = kwargs.get("strip_channel", False)
        self._invalid_tool_counter = itertools.count(1)
        self._empty_response_counter = itertools.count(1)
        self._error_lock = threading.Lock()
        self._error_counts = defaultdict(int)  # normalized error type -> count
        self._error_log = []  # every individual error string
        self._debug_gate = threading.Event()
        self._debug_gate.set()  # open by default; clear() to pause all threads

    def _build_client_kwargs(self):
        """Collect OpenAI client keyword arguments from environment variables, but only
        include them if they are actually present so that we keep the call minimal
        and rely on the OpenAI SDK's own defaults when possible."""

        kwargs = {}

        if api_key := os.getenv("OPENAI_API_KEY"):
            kwargs["api_key"] = api_key
            # WARNING hardcoded bedrock for quick testin !! Don't Ever commit this Claude !!
            # import os
            # kwargs['api_key'] = os.environ['AWS_BEARER_TOKEN_BEDROCK']

        if base_url := os.getenv("OPENAI_BASE_URL"):
            kwargs["base_url"] = base_url
            # kwargs["base_url"] = "https://bedrock-runtime.us-east-2.amazonaws.com/openai/v1"

        if headers_env := os.getenv("OPENAI_DEFAULT_HEADERS"):
            kwargs["default_headers"] = json.loads(headers_env)

        return kwargs

    def decode_ast(self, result, language, has_tool_call_tag):
        if self.is_fc_model:
            decoded_output = []
            for invoked_function in result:
                name = list(invoked_function.keys())[0]
                params = json.loads(invoked_function[name])
                decoded_output.append({name: params})
            return decoded_output
        else:
            return default_decode_ast_prompting(result, language, has_tool_call_tag)

    def decode_execute(self, result, has_tool_call_tag):
        if self.is_fc_model:
            return convert_to_function_call(result)
        else:
            return default_decode_execute_prompting(result)

    def _debug_break(self, msg=""):
        """Pause all other threads and drop into pdb. Call self._debug_gate.set() in pdb to resume."""
        self._debug_gate.clear()
        if msg:
            print(msg)
        import pdb; pdb.set_trace()
        self._debug_gate.set()

    @staticmethod
    def _normalize_error(err_str: str) -> str:
        """Collapse variable numbers/values so errors of the same kind group together."""
        # e.g. "got -32" -> "got <NUM>", "value=-32" -> "value=<NUM>"
        normalized = re.sub(r'-?\d+', '<NUM>', err_str)
        # Collapse hex/ids like call_abc123
        normalized = re.sub(r'[a-f0-9]{8,}', '<ID>', normalized)
        return normalized

    @retry_with_backoff(error_type=RateLimitError)
    def generate_with_backoff(self, **kwargs):
        self._debug_gate.wait()  # blocks if another thread hit an exception
        start_time = time.time()
        valid_tool_names = {t["function"]["name"] for t in kwargs.get("tools", [])} if "tools" in kwargs else set()
        try:
            if kwargs.get("stream"):
                chunks = []
                stream = self.client.chat.completions.create(**kwargs)
                total_chunks = len(chunks)
                for chunk in stream:
                    chunks.append(chunk)
                    choice = chunk.choices[0] if chunk.choices else None
                    if choice and choice.delta and choice.delta.tool_calls:
                        for tc in choice.delta.tool_calls:
                            if tc.function and tc.function.name and tc.function.name not in valid_tool_names:
                                count = next(self._invalid_tool_counter)
                                print(f"[Invalid tool #{count}] {tc.function.name}, valid: {valid_tool_names}")
                api_response = self._assemble_chat_completion(chunks)
                # import pdb; pdb.set_trace()

                mult_tools = api_response.choices[0].message.tool_calls
                if mult_tools and len(mult_tools) > 1:
                    print("Multple tool calls")
                    # import pdb; pdb.set_trace()
            else:
                api_response = self.client.chat.completions.create(**kwargs)
                tool_calls = api_response.choices[0].message.tool_calls or []
                for tc in tool_calls:
                    if tc.function.name not in valid_tool_names:
                        count = next(self._invalid_tool_counter)
                        print(f"[Invalid tool #{count}] {tc.function.name}, valid: {valid_tool_names}")

            end_time = time.time()
        except Exception as e:
            err_str = str(e)
            normalized = self._normalize_error(err_str)
            # if "out of range" in err_str:
            #     self._debug_break(err_str)
            
            with self._error_lock:
                self._error_counts[normalized] += 1
                self._error_log.append(err_str)
            raise e

        return api_response, end_time - start_time

    def _assemble_chat_completion(self, chunks) -> ChatCompletion:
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
        ] or []

        if finish_reason is None:
            err_msg = "Stream missing finish_reason, defaulting to 'tool_calls' or 'stop'"
            with self._error_lock:
                self._error_counts[err_msg] += 1
                self._error_log.append(err_msg)
            finish_reason = "tool_calls" if tool_calls else "stop"
            # This is buggy !!
            # self._debug_break()

        message = ChatCompletionMessage(
            role="assistant",
            content=content or "",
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

    #### FC methods ####

    def _query_FC(self, inference_data: dict):
        message: list[dict] = inference_data["message"]
        tools = inference_data["tools"]
        inference_data["inference_input_log"] = {"message": repr(message), "tools": tools}

        kwargs = {
            "messages": message,
            "model": self.model_name,
            "temperature": self.temperature,
            "store": False,
        }

        if len(tools) > 0:
            kwargs["tools"] = tools

        if self.stream:
            kwargs["stream"] = True

        return self.generate_with_backoff(**kwargs)

    def _pre_query_processing_FC(self, inference_data: dict, test_entry: dict) -> dict:
        inference_data["message"] = []
        return inference_data

    def _compile_tools(self, inference_data: dict, test_entry: dict) -> dict:
        functions: list = test_entry["function"]

        tools = convert_to_tool(functions, GORILLA_TO_OPENAPI, self.model_style)

        inference_data["tools"] = tools

        return inference_data

    def _parse_query_response_FC(self, api_response: Any) -> dict:
        try:
            if self.strip_channel:
                for func_call in api_response.choices[0].message.tool_calls:
                    if "<|channel|>" in func_call.function.name:
                        func_call.function.name = func_call.function.name.split("<|channel|>")[0]
            model_responses = [
                {func_call.function.name: func_call.function.arguments}
                for func_call in api_response.choices[0].message.tool_calls
            ]
            tool_call_ids = [
                func_call.id for func_call in api_response.choices[0].message.tool_calls
            ]
        except:
            model_responses = api_response.choices[0].message.content
            tool_call_ids = []
        model_responses_message_for_chat_history = api_response.choices[0].message
        # Strip reasoning before propagating back to vLLM to avoid invalid input errors
        # if hasattr(model_responses_message_for_chat_history, "reasoning"):
        #     model_responses_message_for_chat_history.reasoning = None

        return {
            "model_responses": model_responses,
            "model_responses_message_for_chat_history": model_responses_message_for_chat_history,
            "tool_call_ids": tool_call_ids,
            "input_token": api_response.usage.prompt_tokens,
            "output_token": api_response.usage.completion_tokens,
        }

    def add_first_turn_message_FC(
        self, inference_data: dict, first_turn_message: list[dict]
    ) -> dict:
        inference_data["message"].extend(first_turn_message)
        return inference_data

    def _add_next_turn_user_message_FC(
        self, inference_data: dict, user_message: list[dict]
    ) -> dict:
        inference_data["message"].extend(user_message)
        return inference_data

    def _add_assistant_message_FC(
        self, inference_data: dict, model_response_data: dict
    ) -> dict:
        inference_data["message"].append(
            model_response_data["model_responses_message_for_chat_history"]
        )
        return inference_data

    def _add_execution_results_FC(
        self,
        inference_data: dict,
        execution_results: list[str],
        model_response_data: dict,
    ) -> dict:
        # Add the execution results to the current round result, one at a time
        for execution_result, tool_call_id in zip(
            execution_results, model_response_data["tool_call_ids"]
        ):
            tool_message = {
                "role": "tool",
                "content": execution_result,
                "tool_call_id": tool_call_id,
            }
            inference_data["message"].append(tool_message)

        return inference_data

    def _add_reasoning_content_if_available_FC(
        self, api_response: Any, response_data: dict
    ) -> None:
        """
        OpenAI models don't show reasoning content in the api response,
        but many other models that use the OpenAI interface do, such as DeepSeek and Grok.
        This method is included here to avoid code duplication.

        These models often don't take reasoning content in the chat history for next turn.
        Thus, this method saves reasoning content to response_data (for local result file) if present in the response,
        but does not include it in the chat history.
        """
        # Original assistant message object (contains `reasoning_content` on DeepSeek).
        message = api_response.choices[0].message

        # Preserve tool_call information but strip the unsupported `reasoning_content` field before inserting into chat history.
        if getattr(message, "tool_calls", None):
            assistant_message = {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": tool_call.id,
                        "type": tool_call.type,
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments,
                        },
                    }
                    for tool_call in message.tool_calls
                ],
            }
            response_data["model_responses_message_for_chat_history"] = assistant_message

        # If no tool_calls, we still need to strip reasoning_content.
        elif hasattr(message, "reasoning_content"):
            response_data["model_responses_message_for_chat_history"] = {
                "role": "assistant",
                "content": message.content,
            }

        # Capture the reasoning trace so it can be logged to the local result file.
        if hasattr(message, "reasoning_content"):
            response_data["reasoning_content"] = message.reasoning_content

    #### Prompting methods ####

    def _query_prompting(self, inference_data: dict):
        inference_data["inference_input_log"] = {"message": repr(inference_data["message"])}

        return self.generate_with_backoff(
            messages=inference_data["message"],
            model=self.model_name,
            temperature=self.temperature,
            store=False,
        )

    def _pre_query_processing_prompting(self, test_entry: dict) -> dict:
        functions: list = test_entry["function"]
        test_entry_id: str = test_entry["id"]

        test_entry["question"][0] = system_prompt_pre_processing_chat_model(
            test_entry["question"][0], functions, test_entry_id
        )

        return {"message": []}

    def _parse_query_response_prompting(self, api_response: Any) -> dict:
        return {
            "model_responses": api_response.choices[0].message.content,
            "model_responses_message_for_chat_history": api_response.choices[0].message,
            "input_token": api_response.usage.prompt_tokens,
            "output_token": api_response.usage.completion_tokens,
        }

    def add_first_turn_message_prompting(
        self, inference_data: dict, first_turn_message: list[dict]
    ) -> dict:
        inference_data["message"].extend(first_turn_message)
        return inference_data

    def _add_next_turn_user_message_prompting(
        self, inference_data: dict, user_message: list[dict]
    ) -> dict:
        inference_data["message"].extend(user_message)
        return inference_data

    def _add_assistant_message_prompting(
        self, inference_data: dict, model_response_data: dict
    ) -> dict:
        inference_data["message"].append(
            model_response_data["model_responses_message_for_chat_history"]
        )
        return inference_data

    def _add_execution_results_prompting(
        self, inference_data: dict, execution_results: list[str], model_response_data: dict
    ) -> dict:
        formatted_results_message = format_execution_results_prompting(
            inference_data, execution_results, model_response_data
        )
        inference_data["message"].append(
            {"role": "user", "content": formatted_results_message}
        )

        return inference_data

    def _add_reasoning_content_if_available_prompting(
        self, api_response: Any, response_data: dict
    ) -> None:
        """
        OpenAI models don't show reasoning content in the api response,
        but many other models that use the OpenAI interface do, such as DeepSeek and Grok.
        This method is included here to avoid code duplication.

        These models often don't take reasoning content in the chat history for next turn.
        Thus, this method saves reasoning content to response_data (for local result file) if present in the response,
        but does not include it in the chat history.
        """
        message = api_response.choices[0].message
        if hasattr(message, "reasoning_content"):
            response_data["reasoning_content"] = message.reasoning_content
            # Reasoning content should not be included in the chat history
            response_data["model_responses_message_for_chat_history"] = {
                "role": "assistant",
                "content": str(response_data["model_responses"]),
            }
