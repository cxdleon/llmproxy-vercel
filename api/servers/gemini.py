#!/usr/bin/env python
'''
Convert Gemini API to OpenAI API format
Gemini API docs:
- https://ai.google.dev/gemini-api/docs/text-generation?lang=rest
'''

from pydantic import BaseModel
from fastapi import APIRouter, HTTPException, Header
from fastapi.responses import JSONResponse, StreamingResponse
import httpx
from typing import List, Dict, Optional, Tuple
import time
import json

router = APIRouter()

GEMINI_MODELS_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
GEMINI_STREAM_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{}:streamGenerateContent"


def _extract_api_key(authorization: str) -> str:
    parts = authorization.strip().split(" ", 1)
    return parts[1].strip() if len(parts) == 2 else parts[0].strip()


class OpenAIProxyArgs(BaseModel):
    model: str
    messages: List[Dict[str, str]]
    stream: bool = False
    temperature: float = 0.7
    top_p: float = 1
    n: int = 1
    max_tokens: Optional[int] = None
    presence_penalty: float = 0
    frequency_penalty: float = 0


class MessageConverter:
    def __init__(self, messages: List[Dict[str, str]]):
        self.messages = messages

    def convert(self) -> Tuple[List[Dict], Optional[Dict]]:
        converted_messages = []
        system_texts = []
        for message in self.messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            if role == "system":
                system_texts.append(content)
            else:
                gemini_role = "user" if role == "user" else "model"
                converted_messages.append({
                    "role": gemini_role,
                    "parts": [{"text": content}]
                })
        system_instruction = (
            {"parts": [{"text": "\n\n".join(system_texts)}]}
            if system_texts else None
        )
        return converted_messages, system_instruction


def convert_gemini_to_openai_response(gemini_response: dict, model: str) -> dict:
    """Convert Gemini API response to OpenAI-compatible format."""
    usage_meta = gemini_response.get("usageMetadata", {})
    return {
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "usage": {
            "prompt_tokens": usage_meta.get("promptTokenCount", 0),
            "completion_tokens": usage_meta.get("candidatesTokenCount", 0),
            "total_tokens": usage_meta.get("totalTokenCount", 0)
        },
        "choices": [{
            "message": {
                "role": "assistant",
                "content": gemini_response.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
            },
            "finish_reason": "stop",
            "index": 0
        }]
    }


async def stream_gemini_response(model: str, payload: dict, api_key: str):
    stream_url = f"{GEMINI_STREAM_ENDPOINT.format(model)}?alt=sse"

    async with httpx.AsyncClient(timeout=60.0) as client:
        async with client.stream(
            "POST",
            stream_url,
            json=payload,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key
            }
        ) as response:
            if response.status_code != 200:
                error_body = await response.aread()
                error_text = error_body.decode("utf-8", errors="ignore")
                error_chunk = {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "content": f"[Gemini API Error {response.status_code}]: {error_text}"
                        },
                        "finish_reason": "stop"
                    }]
                }
                yield f"data: {json.dumps(error_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
                return

            async for line in response.aiter_lines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                try:
                    data = json.loads(data_str)
                    candidates = data.get("candidates", [])
                    if not candidates:
                        continue
                    parts = candidates[0].get("content", {}).get("parts", [])
                    for part in parts:
                        text_content = part.get("text")
                        if text_content:
                            openai_format = {
                                "id": f"chatcmpl-{int(time.time())}",
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": text_content},
                                    "finish_reason": None
                                }]
                            }
                            yield f"data: {json.dumps(openai_format, ensure_ascii=False)}\n\n"
                except Exception:
                    continue

            final_chunk = {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }]
            }
            yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"


@router.get("/models")
async def proxy_models(authorization: str = Header(...)):
    api_key = _extract_api_key(authorization)
    if not api_key:
        raise HTTPException(status_code=400, detail="API key not provided")

    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(
                GEMINI_MODELS_ENDPOINT,
                headers={"x-goog-api-key": api_key}
            )
            if response.status_code != 200:
                return JSONResponse(content=response.json(), status_code=response.status_code)

            gemini_models = response.json().get("models", [])
            openai_models = []
            for m in gemini_models:
                if "generateContent" not in m.get("supportedGenerationMethods", []):
                    continue
                model_id = m.get("name", "").replace("models/", "")
                openai_models.append({
                    "id": model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "google"
                })
            return JSONResponse({"object": "list", "data": openai_models})
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/completions")
async def proxy_chat_completions(
    args: OpenAIProxyArgs,
    authorization: str = Header(...),
):
    api_key = _extract_api_key(authorization)
    model = args.model
    if not api_key:
        raise HTTPException(status_code=400, detail="API key not provided")

    contents, system_instruction = MessageConverter(args.messages).convert()

    # Transform args into Gemini API format
    gemini_payload = {
        "contents": contents,
        "safetySettings": [
            {
                "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                "threshold": "BLOCK_ONLY_HIGH"
            }
        ],
        "generationConfig": {
            "temperature": args.temperature,
            "maxOutputTokens": args.max_tokens,
            "topP": args.top_p,
            "topK": 10
        }
    }
    if system_instruction:
        gemini_payload["systemInstruction"] = system_instruction

    if args.stream:
        return StreamingResponse(
            stream_gemini_response(model, gemini_payload, api_key),
            media_type="text/event-stream"
        )
    else:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                GEMINI_ENDPOINT.format(model),
                json=gemini_payload,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key
                }
            )
            if response.status_code != 200:
                return JSONResponse(content=response.json(), status_code=response.status_code)

            response_json = response.json()
            openai_compatible_response = convert_gemini_to_openai_response(response_json, args.model)
            return JSONResponse(openai_compatible_response)
