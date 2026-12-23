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


def _get_base_url(platform: str) -> str:
    if platform not in PLATFORM_API_URLS:
        raise HTTPException(
            status_code=404, detail=f"Platform '{platform}' not supported")
    return PLATFORM_API_URLS[platform].replace("/chat/completions", "")


def _build_headers(authorization: str) -> Dict[str, str]:
    api_key = _extract_api_key(authorization)
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }


async def _proxy_post_json(url: str, payload: dict, headers: dict, timeout: float = 120.0):
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            return JSONResponse(response.json())
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=e.response.status_code, detail=str(e.response.text))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


async def _proxy_get_json(url: str, headers: dict, timeout: float = 60.0):
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            response = await client.get(url, headers=headers)
            response.raise_for_status()
            return JSONResponse(response.json())
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=e.response.status_code, detail=str(e.response.text))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


@router.get("/{platform}/models")
async def proxy_models(platform: str, authorization: str = Header(...)):
    models_url = f"{_get_base_url(platform)}/models"
    return await _proxy_get_json(models_url, _build_headers(authorization))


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
    headers = _build_headers(authorization)
    payload = await request.json()

    if payload.get("stream"):
        return StreamingResponse(
            stream_openai_response(api_url, payload, headers),
            media_type="text/event-stream",
            headers={"X-Content-Type-Options": "nosniff",
                     "X-Experimental-Stream-Data": "true"}
        )
    else:
        return await _proxy_post_json(api_url, payload, headers, timeout=60.0)


@router.post("/{platform}/images/generations")
async def proxy_images_generations(
    platform: str,
    request: Request,
    authorization: str = Header(...)
):
    images_url = f"{_get_base_url(platform)}/images/generations"
    payload = await request.json()
    return await _proxy_post_json(images_url, payload, _build_headers(authorization), timeout=120.0)


@router.post("/{platform}/videos/generations")
async def proxy_videos_generations(
    platform: str,
    request: Request,
    authorization: str = Header(...)
):
    videos_url = f"{_get_base_url(platform)}/videos/generations"
    payload = await request.json()
    return await _proxy_post_json(videos_url, payload, _build_headers(authorization), timeout=120.0)


@router.post("/{platform}/videos")
async def proxy_videos_create(
    platform: str,
    request: Request,
    authorization: str = Header(...)
):
    videos_url = f"{_get_base_url(platform)}/videos"
    payload = await request.json()
    return await _proxy_post_json(videos_url, payload, _build_headers(authorization), timeout=120.0)


@router.get("/{platform}/videos/{task_id}")
async def proxy_videos_status(
    platform: str,
    task_id: str,
    authorization: str = Header(...)
):
    status_url = f"{_get_base_url(platform)}/videos/{task_id}"
    return await _proxy_get_json(status_url, _build_headers(authorization), timeout=60.0)
