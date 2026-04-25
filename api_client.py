import base64
import json
import logging
from io import BytesIO

import aiohttp
import numpy as np
import torch
from PIL import Image


def build_auth_headers(api_key: str = "", auth_token: str = "") -> dict[str, str]:
    """Build Authorization header. api_key takes precedence over auth_token."""
    token = api_key.strip() if api_key else auth_token.strip()
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def build_url(api_endpoint: str, path: str) -> str:
    """Join endpoint base URL with API path."""
    base = api_endpoint.rstrip("/")
    path = path.lstrip("/")
    return f"{base}/{path}"


async def call_openai_images(
    api_endpoint: str,
    api_key: str,
    auth_token: str,
    path: str,
    payload: dict | None = None,
    files: dict | None = None,
    timeout: float = 300.0,
) -> dict:
    """Make a POST request to the OpenAI images API.

    Args:
        api_endpoint: Base URL such as https://api.openai.com/v1
        api_key: OpenAI API key (Bearer token).
        auth_token: Fallback bearer token.
        path: API sub-path like /images/generations
        payload: JSON body for normal requests.
        files: Dict of field_name -> BytesIO for multipart upload.
        timeout: Request timeout in seconds.

    Returns:
        Parsed JSON response as dict.
    """
    url = build_url(api_endpoint, path)
    headers = build_auth_headers(api_key, auth_token)

    client_timeout = aiohttp.ClientTimeout(total=timeout)

    async with aiohttp.ClientSession(timeout=client_timeout) as session:
        if files:
            form = aiohttp.FormData()
            if payload:
                for k, v in payload.items():
                    if v is not None:
                        form.add_field(k, str(v))
            for field_name, file_obj in files.items():
                form.add_field(field_name, file_obj, filename=field_name, content_type="image/png")
            async with session.post(url, data=form, headers=headers) as resp:
                return await _handle_response(resp)
        else:
            headers["Content-Type"] = "application/json"
            async with session.post(url, json=payload, headers=headers) as resp:
                return await _handle_response(resp)


async def _handle_response(resp: aiohttp.ClientResponse) -> dict:
    if resp.status >= 400:
        try:
            body = await resp.json()
        except Exception:
            body = await resp.text()
        msg = _friendly_error(resp.status, body)
        logging.error("OpenAI API error: %s", msg)
        raise RuntimeError(msg)
    return await resp.json()


def _friendly_error(status: int, body: str | dict) -> str:
    if status == 401:
        return "Unauthorized (401): Invalid API key or missing authentication."
    if status == 403:
        return "Forbidden (403): Your API key does not have permission for this model."
    if status == 429:
        return "Rate limited (429): Too many requests. Please wait and retry."
    if status >= 500:
        return f"Server error ({status}): OpenAI is experiencing issues. Please try again later."

    if isinstance(body, dict):
        err = body.get("error", {})
        if isinstance(err, dict):
            message = err.get("message", str(body))
            code = err.get("code", "")
            return f"API Error ({status}): {message} (code: {code})"
    return f"HTTP {status}: {body}"


async def response_to_tensors(response_json: dict) -> list[torch.Tensor]:
    """Convert OpenAI image generation response JSON to list of image tensors.

    The response contains either:
    - data[i].url: URL to download image from
    - data[i].b64_json: base64-encoded image data

    Returns:
        List of tensors, each shaped (H, W, C) in float32 [0..1] RGBA.
        The caller is responsible for stacking into a batch tensor.
    """
    data = response_json.get("data")
    if not data:
        raise ValueError("No images returned from API")

    tensors = []
    async with aiohttp.ClientSession() as session:
        for item in data:
            if item.get("b64_json"):
                img_bytes = base64.b64decode(item["b64_json"])
                img_io = BytesIO(img_bytes)
            elif item.get("url"):
                async with session.get(item["url"]) as resp:
                    if resp.status >= 400:
                        raise RuntimeError(f"Failed to download image from {item['url']}: HTTP {resp.status}")
                    img_io = BytesIO(await resp.read())
            else:
                raise ValueError("Invalid image payload: neither b64_json nor url present")

            pil_img = Image.open(img_io).convert("RGBA")
            arr = np.asarray(pil_img).astype(np.float32) / 255.0
            tensors.append(torch.from_numpy(arr))

    return tensors


def build_generation_payload(
    model: str,
    prompt: str,
    size: str,
    quality: str,
    n: int,
    seed: int | None,
    style: str | None = None,
    background: str | None = None,
    moderation: str | None = None,
) -> dict:
    """Build JSON payload for /images/generations endpoint."""
    payload: dict = {
        "model": model,
        "prompt": prompt,
        "n": n,
    }

    if model == "dall-e-2":
        payload["size"] = size
        if seed is not None:
            payload["seed"] = seed

    elif model == "dall-e-3":
        payload["size"] = size
        payload["quality"] = quality
        if style:
            payload["style"] = style

    elif model in ("gpt-image-1", "gpt-image-1.5", "gpt-image-2"):
        if size and size != "auto":
            payload["size"] = size
        payload["quality"] = quality
        if background and model != "gpt-image-2":
            payload["background"] = background
        if moderation:
            payload["moderation"] = moderation

    return payload


def build_edit_payload(
    model: str,
    prompt: str,
    size: str,
    quality: str,
    n: int,
    seed: int | None,
    background: str | None = None,
    moderation: str | None = None,
) -> dict:
    """Build JSON payload fields for /images/edits (actual files go in multipart form)."""
    payload: dict = {
        "model": model,
        "prompt": prompt,
        "n": n,
    }

    if model in ("gpt-image-1", "gpt-image-1.5", "gpt-image-2"):
        if size and size != "auto":
            payload["size"] = size
        payload["quality"] = quality
        if background and model != "gpt-image-2":
            payload["background"] = background
        if moderation:
            payload["moderation"] = moderation

    return payload
