"""think(question, picture, ..., tools=[...]) -> ([(tool name, arguments), ...], usage). The one way to ask the AI.

Standard LLM tool calling (OpenAI-style API). For an agent the only setting is thinking on or off; the model
is the arena's. Whoever runs the arena picks where it comes from, in .env:
  LLM=openrouter   (default) over the internet, needs OPENROUTER_API_KEY=...
  LLM=local        a llama.cpp server on this machine (local_llm.bat), no key; LLM_URL=... if it is elsewhere
"""
import base64
import io
import json
import os
import time
import urllib.request

from PIL import Image

MODEL = "qwen/qwen3.5-9b"
LOCAL_MODEL = "Qwen3.5-4B"      # small enough for a Jetson Orin Nano 8 GB
LOCAL_URL = "http://127.0.0.1:8090/v1"


def is_local() -> bool:
    return os.environ.get("LLM", "").lower() == "local"


def model_name() -> str:
    """For the web page: which model answers, and where. Locally the server says which file (and so which
    quantization, e.g. Q8_0) it has loaded."""
    if not is_local():
        return f"{MODEL}, OpenRouter"
    try:
        url = os.environ.get("LLM_URL", LOCAL_URL).rstrip("/") + "/models"
        loaded = json.load(urllib.request.urlopen(url, timeout=1))["data"][0]["id"]
        return os.path.basename(loaded).removesuffix(".gguf") + ", on this computer"
    except Exception:
        return LOCAL_MODEL + ", on this computer (model server not ready)"


def tool(name: str, description: str, **arguments):
    """A command the AI may call, e.g. tool("turn", "turn left or right", degrees="number")."""
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {key: {"type": kind} for key, kind in arguments.items()},
        "required": list(arguments)}}}


def think(question: str, *pictures, tools: list, thinking: bool = False):
    print("PROMPT " + json.dumps(question), flush=True)     # for the web page: instructions
    content = [{"type": "text", "text": question}]
    for picture in pictures:
        jpg = io.BytesIO()
        Image.fromarray(picture).save(jpg, format="JPEG")
        url = "data:image/jpeg;base64," + base64.b64encode(jpg.getvalue()).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    local = is_local()
    model = LOCAL_MODEL if local else MODEL
    body = {"model": model, "temperature": 0.2, "tools": tools, "tool_choice": "required",
            "max_tokens": 2000 if thinking else 400,        # thoughts use tokens too
            "messages": [{"role": "user", "content": content}]}
    headers = {"Content-Type": "application/json"}
    if local:                                               # llama.cpp spells these two differently
        url = os.environ.get("LLM_URL", LOCAL_URL).rstrip("/") + "/chat/completions"
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
        body["parallel_tool_calls"] = True                  # several commands in one answer
    else:
        url = "https://openrouter.ai/api/v1/chat/completions"
        body["reasoning"] = {"enabled": thinking}
        headers["Authorization"] = "Bearer " + os.environ.get("OPENROUTER_API_KEY", "")
    start = time.time()
    usage = None
    try:
        request = urllib.request.Request(url, json.dumps(body).encode(), headers)
        reply = json.load(urllib.request.urlopen(request, timeout=120 if local else 60 if thinking else 20))
        usage = {"model": model, "latency_s": time.time() - start, **reply.get("usage", {})}
        calls = [call["function"] for call in reply["choices"][0]["message"]["tool_calls"]]
        return [(call["name"], json.loads(call["arguments"] or "{}")) for call in calls], usage
    except Exception as error:          # no key, no internet or no tool call: say why, the robot just waits
        print("AI error:", error, "(is local_llm.bat running?)" if local else "")
        return [], usage
