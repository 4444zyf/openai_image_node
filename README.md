# OpenAI Image Node for ComfyUI

A standalone ComfyUI custom node that generates and edits images using OpenAI's image models. API keys and auth tokens are stored server-side — never embedded in workflow JSON files.

## Features

- Supports 5 OpenAI image models: DALL·E 2/3, GPT Image 1/1.5/2
- Server-side credential storage (API keys & auth tokens) — safe to share workflows
- Custom model names for third-party compatible endpoints
- Image editing and inpainting via image + mask inputs
- No extra dependencies beyond ComfyUI's built-in packages

## Supported Models

| Preset Model | Size Options | Quality Options | Notes |
|-------------|-------------|-----------------|-------|
| dall-e-2 | 256x256, 512x512, 1024x1024 | standard | Supports inpainting |
| dall-e-3 | 1024x1024, 1024x1792, 1792x1024 | standard, hd | Supports style (natural/vivid) |
| gpt-image-1 | auto, 1024x1024, 1024x1536, 1536x1024 | low, medium, high | |
| gpt-image-1.5 | auto, 1024x1024, 1024x1536, 1536x1024 | low, medium, high | |
| gpt-image-2 | auto + larger sizes up to 3840x2160 | low, medium, high | No transparent background |

Use the `custom_model` input to override the preset name for third-party endpoints (e.g. `gpt-image-2.1`).

## Installation

### Method 1: Git Clone

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/4444zyf/openai_image_node.git
```

### Method 2: ComfyUI Manager

Search for "openai_image_node" in the ComfyUI Manager and install.

### Method 3: Manual Download

Download or copy the `openai_image_node` folder into your `ComfyUI/custom_nodes/` directory.

Restart ComfyUI after installation.

## Credential Management

Credentials are stored in ComfyUI's `user/comfy.settings.json` — a server-side file that is **never** included when you share or export workflow JSON files.

### Storing an API Key

```python
from custom_nodes.openai_image_node import add_stored_key

add_stored_key("personal", "sk-...")
```

### Storing an Auth Token

```python
from custom_nodes.openai_image_node import add_stored_token

add_stored_token("my_proxy", "your-auth-token-here")
```

### Listing Stored Credentials

```python
from custom_nodes.openai_image_node import get_available_key_names, get_available_token_names

print("Keys:", get_available_key_names())
print("Tokens:", get_available_token_names())
```

### Deleting a Credential

```python
from custom_nodes.openai_image_node import delete_stored_key, delete_stored_token

delete_stored_key("personal")
delete_stored_token("my_proxy")
```

## Usage

1. Store your API key or auth token using one of the methods above.
2. Add the **OpenAI Image (Configurable)** node to your workflow.
3. Set your **API endpoint** (default: `https://api.openai.com/v1`).
4. Enter the credential name and select the type (`api_key` or `auth_token`).
5. Choose a model, or use `custom_model` for third-party endpoints.
6. Write your prompt and queue.

### Image Editing / Inpainting

- Connect an **IMAGE** tensor to the `image` input.
- Connect a **MASK** tensor to the `mask` input.
- The mask's white (value=1) areas will be replaced.

### Using with Proxy Services

Change `api_endpoint` to point to any OpenAI-compatible API proxy. Use `custom_model` to specify the model name used by that proxy.

## Project Structure

```
openai_image_node/
├── __init__.py      # Entry point: exports NODE_CLASS_MAPPINGS and credential helpers
├── nodes.py         # Node definition: OpenAIImageNode
├── api_client.py    # HTTP client: API calls, response parsing, payload building
├── requirements.txt # Dependency declaration (none extra)
├── README.md        # This file
└── CLAUDE.md        # Developer instructions
```

## License

GPL-3.0
