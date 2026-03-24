"""
Setup:
    - AWS Bedrock serving openai/gpt-oss-120b via OpenAI-compatible endpoint
    - OpenAI Responses API (client.responses.create)

Issue:
    When hitting Bedrock directly with the Responses API, responses come back
    empty or malformed, leading to 0% accuracy in BFCL multi-turn evaluation.
    The same model via LlamaStack -> Bedrock works correctly.

Usage:
    # First generate kwargs_source.py from the pickle:
    #   cd issues/bedrock-responses-empty
    #   python pickle_to_python.py > kwargs_source.py

    # Then set env vars and run:
    export OPENAI_API_KEY="$AWS_BEARER_TOKEN_BEDROCK"
    export OPENAI_BASE_URL="https://bedrock-runtime.us-east-2.amazonaws.com/openai/v1"
    python reproduce.py
"""

import os
from openai import OpenAI
# from kwargs_source import kwargs
import pickle

with open("bedrock-minimal-kwargs.pkl", "rb") as f:
    kwargs = pickle.load(f)

    
client = OpenAI(
    base_url="https://bedrock-mantle.us-east-2.api.aws/v1/",
    api_key=os.getenv("AWS_BEARER_TOKEN_BEDROCK"),
)

print(f"Base URL: {client.base_url}")
print(f"Model: {kwargs['model']}")
print(f"Input length: {len(kwargs.get('input', []))}")
print(f"Tools: {len(kwargs.get('tools', []))}")
print()

try:
    import pdb; pdb.set_trace()
    response = client.responses.create(**kwargs)
    
    print(f"Response ID: {response.id}")
    print(f"Status: {response.status}")
    print(f"Output items: {len(response.output)}")
    print(f"Usage: {response.usage}")
    print()
    for i, item in enumerate(response.output):
        print(f"  [{i}] type={item.type}")
        if item.type == "function_call":
            print(f"       name={item.name}")
            print(f"       arguments={item.arguments[:200]}")
        elif item.type == "message":
            for content in item.content:
                print(f"       content={content.text[:200] if hasattr(content, 'text') else repr(content)}")
except Exception as e:
    print(f"ERROR: {type(e).__name__}: {e}")
