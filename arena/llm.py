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
    body = {"model": model, "temperature": float(os.environ.get("LLM_TEMPERATURE", 0.2)), "tools": tools, "tool_choice": "required",
            "max_tokens": 2000 if thinking else 800,   # 800 = some 15 commands ("all rooms"); more is the AI looping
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
        calls = []
        for call in (c["function"] for c in reply["choices"][0]["message"]["tool_calls"]):
            try:                        # one broken command (an answer cut off) must not lose the others
                calls.append((call["name"], json.loads(call["arguments"] or "{}")))
            except ValueError:
                print("AI error: the answer was cut off, its last command is skipped")
        return calls, usage
    except Exception as error:          # no key, no internet or no tool call: say why, the robot just waits
        hint = "(is local_llm.bat running?)" if local and isinstance(error, OSError) else ""
        print("AI error:", error, hint)
        return [], usage
