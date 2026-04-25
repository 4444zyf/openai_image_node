import torch
import numpy as np
from PIL import Image
from io import BytesIO
import os
import json
from comfy.comfy_types import IO, ComfyNodeABC, InputTypeDict
import folder_paths
from .api_client import (
    call_openai_images,
    response_to_tensors,
    build_generation_payload,
    build_edit_payload,
)

SUPPORTED_MODELS = [
    "dall-e-2",
    "dall-e-3",
    "gpt-image-1",
    "gpt-image-1.5",
    "gpt-image-2",
]

ALL_SIZES = [
    "auto", "1024x1024", "1024x1536", "1536x1024",
    "256x256", "512x512", "1024x1792", "1792x1024",
    "2048x2048", "2048x1152", "1152x2048", "3840x2160", "2160x3840",
]

SETTINGS_FILE = "comfy.settings.json"
KEY_SETTING_NAME = "openai_image_node.api_keys"
TOKEN_SETTING_NAME = "openai_image_node.auth_tokens"


def _get_user_settings_path() -> str | None:
    """Get the path to comfy.settings.json in the user directory."""
    user_dir = folder_paths.get_user_directory()
    if not user_dir:
        return None
    return os.path.join(user_dir, SETTINGS_FILE)


def _load_settings() -> dict:
    """Load ComfyUI user settings."""
    settings_path = _get_user_settings_path()
    if not settings_path or not os.path.isfile(settings_path):
        return {}
    try:
        with open(settings_path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_settings(settings: dict) -> None:
    """Save ComfyUI user settings."""
    settings_path = _get_user_settings_path()
    if not settings_path:
        raise RuntimeError("User directory not configured")
    os.makedirs(os.path.dirname(settings_path), exist_ok=True)
    with open(settings_path, "w") as f:
        json.dump(settings, f, indent=4)
    try:
        os.chmod(settings_path, 0o600)
    except OSError:
        pass


def _get_stored(setting_name: str) -> dict[str, str]:
    """Get stored credentials from user settings."""
    settings = _load_settings()
    creds = settings.get(setting_name, {})
    if not isinstance(creds, dict):
        return {}
    return creds


def _store_credential(setting_name: str, name: str, value: str) -> None:
    """Store a credential in user settings."""
    settings = _load_settings()
    creds = settings.get(setting_name, {})
    if not isinstance(creds, dict):
        creds = {}
    creds[name] = value
    settings[setting_name] = creds
    _save_settings(settings)


def _delete_credential(setting_name: str, name: str) -> None:
    """Remove a stored credential by name."""
    settings = _load_settings()
    creds = settings.get(setting_name, {})
    if isinstance(creds, dict) and name in creds:
        del creds[name]
        settings[setting_name] = creds
        _save_settings(settings)


# --- API Key helpers ---

def get_stored_keys() -> dict[str, str]:
    """Get stored API keys from user settings."""
    return _get_stored(KEY_SETTING_NAME)


def add_stored_key(name: str, value: str) -> None:
    """Store an API key. Use this to add a key without exposing it in workflow JSON."""
    _store_credential(KEY_SETTING_NAME, name, value)


def delete_stored_key(name: str) -> None:
    """Remove a stored API key by name."""
    _delete_credential(KEY_SETTING_NAME, name)


# --- Auth Token helpers ---

def get_stored_tokens() -> dict[str, str]:
    """Get stored auth tokens from user settings."""
    return _get_stored(TOKEN_SETTING_NAME)


def add_stored_token(name: str, value: str) -> None:
    """Store an auth token. Use this to add a token without exposing it in workflow JSON."""
    _store_credential(TOKEN_SETTING_NAME, name, value)


def delete_stored_token(name: str) -> None:
    """Remove a stored auth token by name."""
    _delete_credential(TOKEN_SETTING_NAME, name)


def get_available_key_names() -> list[str]:
    """Get list of stored API key display names."""
    return list(get_stored_keys().keys())


def get_available_token_names() -> list[str]:
    """Get list of stored auth token display names."""
    return list(get_stored_tokens().keys())


class OpenAIImageNode(ComfyNodeABC):
    """Generates or edits images via the OpenAI Images API with configurable endpoint and auth."""

    @classmethod
    def INPUT_TYPES(cls) -> InputTypeDict:
        return {
            "required": {
                "api_endpoint": ("STRING", {
                    "default": "https://api.openai.com/v1",
                    "placeholder": "https://api.openai.com/v1",
                    "tooltip": "OpenAI API base URL. Change this for proxy/compatible services.",
                }),
                "credential_name": ("STRING", {
                    "default": "",
                    "placeholder": "my_api_key",
                    "tooltip": "Name of the stored API key or auth token. Use add_stored_key() or add_stored_token() to store credentials server-side.",
                }),
                "credential_type": (["api_key", "auth_token"], {
                    "default": "api_key",
                    "tooltip": "Type of stored credential: api_key or auth_token.",
                }),
                "model": (SUPPORTED_MODELS, {
                    "default": "gpt-image-2",
                    "tooltip": "Preset model name. Use custom_model below if you need a different name.",
                }),
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "dynamicPrompts": True,
                    "tooltip": "Text prompt describing the image to generate.",
                }),
            },
            "optional": {
                "custom_model": ("STRING", {
                    "default": "",
                    "placeholder": "e.g. gpt-image-2.1 or dall-e-3-turbo",
                    "tooltip": "Override the model name. Use this for third-party endpoints with custom model versions. If empty, uses the 'model' dropdown value.",
                }),
                "size": (ALL_SIZES, {
                    "default": "auto",
                    "tooltip": "Image size. Available sizes depend on model.",
                }),
                "quality": (["auto", "low", "medium", "high", "standard", "hd"], {
                    "default": "auto",
                    "tooltip": "Image quality. Options vary by model.",
                }),
                "n": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 10,
                    "step": 1,
                    "tooltip": "Number of images to generate.",
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0xFFFFFFFFFFFFFFFF,
                    "tooltip": "Random seed for reproducibility.",
                }),
                "style": (["natural", "vivid"], {
                    "default": "natural",
                    "tooltip": "Style for DALL-E 3 only.",
                }),
                "image": ("IMAGE", {
                    "tooltip": "Optional reference image for editing/inpainting.",
                }),
                "mask": ("MASK", {
                    "tooltip": "Optional mask for inpainting. White areas will be replaced.",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "generate"
    CATEGORY = "OpenAI"
    DESCRIPTION = "Generate or edit images using OpenAI's image models. API keys and auth tokens are stored server-side, never in workflow JSON."

    async def generate(
        self,
        api_endpoint: str,
        credential_name: str,
        credential_type: str,
        model: str,
        prompt: str,
        custom_model: str = "",
        size: str = "auto",
        quality: str = "auto",
        n: int = 1,
        seed: int = 0,
        style: str = "natural",
        image: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor]:
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if not credential_name.strip():
            raise ValueError(
                "credential_name is required. Store a key or token first:\n"
                "  from custom_nodes.openai_image_node import add_stored_key, add_stored_token\n"
                "  add_stored_key('my_key', 'sk-...')    # for API keys\n"
                "  add_stored_token('my_token', '...')   # for auth tokens"
            )

        # Resolve actual model name: custom_model overrides preset
        actual_model = custom_model.strip() if custom_model.strip() else model

        # Resolve credential
        if credential_type == "api_key":
            api_key = get_stored_keys().get(credential_name)
            auth_token = ""
        else:
            api_key = ""
            auth_token = get_stored_tokens().get(credential_name)

        if not api_key and not auth_token:
            raise ValueError(f"Stored {credential_type} '{credential_name}' not found in user settings")

        if size == "auto":
            if actual_model == "dall-e-2":
                size = "1024x1024"
            elif actual_model == "dall-e-3":
                size = "1024x1024"

        if quality == "auto":
            if actual_model == "dall-e-2":
                quality = "standard"
            elif actual_model == "dall-e-3":
                quality = "standard"
            else:
                quality = "low"

        if image is not None and mask is not None:
            return await self._edit(
                api_endpoint, api_key, auth_token, actual_model, prompt, size, quality, n, seed, image, mask
            )
        elif image is not None or mask is not None:
            raise ValueError("Mask requires an input image. Provide both image and mask, or neither.")
        else:
            return await self._generate(
                api_endpoint, api_key, auth_token, actual_model, prompt, size, quality, n, seed, style
            )

    async def _generate(
        self,
        api_endpoint: str,
        api_key: str,
        auth_token: str,
        model: str,
        prompt: str,
        size: str,
        quality: str,
        n: int,
        seed: int,
        style: str,
    ) -> tuple[torch.Tensor]:
        style_param = style if model == "dall-e-3" else None

        payload = build_generation_payload(
            model=model,
            prompt=prompt,
            size=size,
            quality=quality,
            n=n,
            seed=seed,
            style=style_param,
        )

        response = await call_openai_images(
            api_endpoint=api_endpoint,
            api_key=api_key,
            auth_token=auth_token,
            path="/images/generations",
            payload=payload,
        )

        tensors = response_to_tensors(response)
        return (torch.stack(tensors, dim=0),)

    async def _edit(
        self,
        api_endpoint: str,
        api_key: str,
        auth_token: str,
        model: str,
        prompt: str,
        size: str,
        quality: str,
        n: int,
        seed: int,
        image: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor]:
        if image.shape[0] > 1:
            raise ValueError("Editing supports only one image at a time")
        # ComfyUI image tensor: (B, H, W, C), mask: (B, H, W)
        # Compare spatial dims: mask.shape[1:] == (H, W), image.shape[1:-1] == (H, W)
        if mask.shape[1:] != image.shape[1:-1]:
            raise ValueError("Mask and image must have the same dimensions")

        input_tensor = image[0].cpu()
        height, width, channels = input_tensor.shape
        rgba_tensor = torch.ones(height, width, 4, device="cpu")
        rgba_tensor[:, :, :channels] = input_tensor
        rgba_tensor[:, :, 3] = 1.0 - mask.squeeze().cpu()

        image_np = (rgba_tensor.numpy() * 255).astype(np.uint8)
        img = Image.fromarray(image_np)
        img_byte_arr = BytesIO()
        img.save(img_byte_arr, format="PNG")
        img_byte_arr.seek(0)

        payload = build_edit_payload(
            model=model,
            prompt=prompt,
            size=size,
            quality=quality,
            n=n,
            seed=seed,
            moderation="low",
        )

        response = await call_openai_images(
            api_endpoint=api_endpoint,
            api_key=api_key,
            auth_token=auth_token,
            path="/images/edits",
            payload=payload,
            files={"image": img_byte_arr},
        )

        tensors = response_to_tensors(response)
        return (torch.stack(tensors, dim=0),)


NODE_CLASS_MAPPINGS = {
    "OpenAIImageNode": OpenAIImageNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OpenAIImageNode": "OpenAI Image (Configurable)",
}
