"""think(question, picture, ...) -> (answer, usage). The one way an agent asks the AI.

The only choice is thinking on or off. The model and its settings are the arena's.
The key is read from .env (OPENROUTER_API_KEY=...). The answer is always JSON text.
"""
import base64
import io
import json
import os
import time
import urllib.request

from PIL import Image

MODEL = "mistralai/ministral-3b-2512"


def think(question: str, *pictures, thinking: bool = False):
    content = [{"type": "text", "text": question}]
    for picture in pictures:
        jpg = io.BytesIO()
        Image.fromarray(picture).save(jpg, format="JPEG")
        url = "data:image/jpeg;base64," + base64.b64encode(jpg.getvalue()).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    body = {"model": MODEL, "temperature": 0.2, "response_format": {"type": "json_object"},
            "reasoning": {"enabled": thinking}, "max_tokens": 2000 if thinking else 100,   # thoughts use tokens too
            "messages": [{"role": "user", "content": content}]}
    headers = {"Content-Type": "application/json",
               "Authorization": "Bearer " + os.environ.get("OPENROUTER_API_KEY", "")}
    start = time.time()
    try:
        request = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",
                                         json.dumps(body).encode(), headers)
        reply = json.load(urllib.request.urlopen(request, timeout=60 if thinking else 15))
        answer = reply["choices"][0]["message"]["content"] or ""
    except Exception as error:          # no key or no internet: say why, the robot just waits
        print("AI error:", error)
        return "", None
    return answer, {"model": MODEL, "latency_s": time.time() - start, **reply.get("usage", {})}
