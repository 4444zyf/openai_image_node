# OpenAI Image Node for ComfyUI

A standalone ComfyUI custom node that generates and edits images using OpenAI's image models. Credentials are read from environment variables — never stored in workflow JSON files.

## Features

- Supports 5 OpenAI image models: DALL·E 2/3, GPT Image 1/1.5/2
- Environment variable credential storage — safe to share workflows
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

### Method 2: Manual Download

Download or copy the `openai_image_node` folder into your `ComfyUI/custom_nodes/` directory.

Restart ComfyUI after installation.

## Setting Up Credentials

Set your API key or auth token as an environment variable **before** starting ComfyUI:

```bash
# For OpenAI API key
export OPENAI_API_KEY="sk-..."

# Or for a third-party proxy auth token
export MY_PROXY_TOKEN="your-token-here"

python main.py
```

In the node, enter the environment variable name (e.g. `OPENAI_API_KEY`) in the `api_credential_env` field and select the `credential_type`.

### Windows (PowerShell)

```powershell
$env:OPENAI_API_KEY = "sk-..."
python main.py
```

### Permanent Setup

Add the export line to your shell profile (`~/.bashrc`, `~/.zshrc`, etc.) or use a `.env` file loaded by your startup script.

## Usage

1. Set your environment variable and start ComfyUI.
2. Add the **OpenAI Image (Configurable)** node to your workflow.
3. Set your **API endpoint** (default: `https://api.openai.com/v1`).
4. Enter the environment variable name in `api_credential_env` (e.g. `OPENAI_API_KEY`).
5. Select the `credential_type` (`api_key` or `auth_token`).
6. Choose a model, or use `custom_model` for third-party endpoints.
7. Write your prompt and queue.

### Image Editing / Inpainting

- Connect an **IMAGE** tensor to the `image` input.
- Connect a **MASK** tensor to the `mask` input.
- The mask's white (value=1) areas will be replaced.

### Using with Proxy Services

Change `api_endpoint` to point to any OpenAI-compatible API proxy. Use `custom_model` to specify the model name used by that proxy.

## Project Structure

```
openai_image_node/
├── __init__.py      # Entry point: exports NODE_CLASS_MAPPINGS
├── nodes.py         # Node definition: OpenAIImageNode
├── api_client.py    # HTTP client: API calls, response parsing, payload building
├── requirements.txt # Dependency declaration (none extra)
├── README.md        # This file
└── CLAUDE.md        # Developer instructions
```

## License

GPL-3.0
