import torch
import numpy as np
import os
from PIL import Image
from io import BytesIO
from comfy.comfy_types import IO, ComfyNodeABC, InputTypeDict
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


def _load_dotenv():
    """Load .env file from the node's directory into os.environ."""
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def _load_dotenv_once():
    """Ensure .env is loaded only once per process."""
    if not hasattr(_load_dotenv_once, "_loaded"):
        _load_dotenv()
        _load_dotenv_once._loaded = True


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
                "api_credential_env": ("STRING", {
                    "default": "",
                    "placeholder": "OPENAI_API_KEY",
                    "tooltip": "Name of the environment variable containing your API key or auth token. Set it before starting ComfyUI (e.g. export OPENAI_API_KEY='sk-...').",
                }),
                "credential_type": (["api_key", "auth_token"], {
                    "default": "api_key",
                    "tooltip": "Type of the credential stored in the environment variable.",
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
    DESCRIPTION = "Generate or edit images using OpenAI's image models. Credentials are read from environment variables, never stored in workflow JSON."

    async def generate(
        self,
        api_endpoint: str,
        api_credential_env: str,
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
        _load_dotenv_once()
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if not api_credential_env.strip():
            raise ValueError(
                "api_credential_env is required. Set an environment variable before starting ComfyUI:\n"
                "  export OPENAI_API_KEY='sk-...'\n"
                "Then enter 'OPENAI_API_KEY' in this field."
            )

        # Resolve credential from environment variable
        credential_value = os.environ.get(api_credential_env, "").strip()
        if not credential_value:
            raise ValueError(
                f"Environment variable '{api_credential_env}' is not set or is empty. "
                f"Set it before starting ComfyUI."
            )

        # Resolve actual model name: custom_model overrides preset
        actual_model = custom_model.strip() if custom_model.strip() else model

        # Assign based on credential type
        if credential_type == "api_key":
            api_key = credential_value
            auth_token = ""
        else:
            api_key = ""
            auth_token = credential_value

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
