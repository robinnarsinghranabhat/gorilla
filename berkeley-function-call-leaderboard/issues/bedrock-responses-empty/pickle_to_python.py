"""Convert kwargs.pkl to a Python-source representation (kwargs_source.py)."""
import pickle
import json

with open("kwargs.pkl", "rb") as f:
    kwargs = pickle.load(f)

print("from openai.types.responses.response_reasoning_item import ResponseReasoningItem, Content")
print("from openai.types.responses.response_function_tool_call import ResponseFunctionToolCall")
print()
print()
print("kwargs = {")
for key, value in kwargs.items():
    if key == "input":
        print(f'    "input": [')
        for item in value:
            if isinstance(item, dict):
                print(f"        {json.dumps(item)},")
            else:
                print(f"        {repr(item)},")
        print("    ],")
    elif key == "tools":
        print(f'    "tools": [')
        for tool in value:
            if isinstance(tool, dict):
                print(f"        {json.dumps(tool)},")
            else:
                print(f"        {repr(tool)},")
        print("    ],")
    elif isinstance(value, str):
        print(f'    "{key}": {json.dumps(value)},')
    elif isinstance(value, dict):
        print(f'    "{key}": {json.dumps(value)},')
    else:
        print(f'    "{key}": {repr(value)},')
print("}")
