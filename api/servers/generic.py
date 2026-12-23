from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
import httpx
from typing import Dict
from .base import stream_openai_response

router = APIRouter()

PLATFORM_API_URLS: Dict[str, str] = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "mistral": "https://api.mistral.ai/v1/chat/completions",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "cerebras": "https://api.cerebras.ai/v1/chat/completions",
    "nvidia": "https://integrate.api.nvidia.com/v1/chat/completions",
    "sambanova": "https://api.sambanova.ai/v1/chat/completions",
    "agnes": "https://apihub.agnes-ai.com/v1/chat/completions",
}


def _extract_api_key(authorization: str) -> str:
    parts = authorization.strip().split(" ", 1)
    return parts[1].strip() if len(parts) == 2 else parts[0].strip()


@router.get("/{platform}/models")
async def proxy_models(platform: str, authorization: str = Header(...)):
    if platform not in PLATFORM_API_URLS:
        raise HTTPException(
            status_code=404, detail=f"Platform '{platform}' not supported")

    models_url = PLATFORM_API_URLS[platform].replace("/chat/completions", "/models")
    api_key = _extract_api_key(authorization)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(models_url, headers=headers)
            response.raise_for_status()
            return JSONResponse(response.json())
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=e.response.status_code, detail=str(e.response.text))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


@router.post("/{platform}/chat/completions")
async def proxy_chat_completions(
    platform: str,
    request: Request,
    authorization: str = Header(...)
):
    if platform not in PLATFORM_API_URLS:
        raise HTTPException(
            status_code=404, detail=f"Platform '{platform}' not supported")

    api_url = PLATFORM_API_URLS[platform]
    api_key = _extract_api_key(authorization)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    # 直接透传原始 JSON，保留 tools、tool_choice、tool_calls 等所有字段
    payload = await request.json()

    if payload.get("stream"):
        return StreamingResponse(
            stream_openai_response(api_url, payload, headers),
            media_type="text/event-stream",
            headers={"X-Content-Type-Options": "nosniff",
                     "X-Experimental-Stream-Data": "true"}
        )
    else:
        async with httpx.AsyncClient(timeout=60.0) as client:
            try:
                response = await client.post(api_url, json=payload, headers=headers)
                response.raise_for_status()
                return JSONResponse(response.json())
            except httpx.HTTPStatusError as e:
                raise HTTPException(
                    status_code=e.response.status_code, detail=str(e.response.text))
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
