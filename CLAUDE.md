# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A ComfyUI custom node that calls OpenAI's image generation/editing APIs with configurable endpoint and environment variable credential storage. No extra dependencies beyond ComfyUI's built-in packages (aiohttp, torch, numpy, Pillow).

## Development Commands

### Linting
```bash
ruff check .
```

### Testing
```bash
# Run unit tests
pytest tests/

# Test syntax import
python3 -c "from openai_image_node import *"
```

## Architecture

### Entry Point: `__init__.py`
Exports `NODE_CLASS_MAPPINGS` and `NODE_DISPLAY_NAME_MAPPINGS` for ComfyUI auto-discovery.

### Core Files

| File | Purpose |
|------|---------|
| `nodes.py` | `OpenAIImageNode` class definition with `INPUT_TYPES()` schema and `async generate()` method |
| `api_client.py` | HTTP client using aiohttp: request building, multipart upload, response parsing to torch tensors |

### Key Design Decisions

- **Async execution**: The `generate` method is `async def` to work with ComfyUI's async event loop
- **Environment variable credentials**: Credentials are read from `os.environ` at runtime, never stored in files or workflow JSON
- **No extra dependencies**: Uses only ComfyUI's built-in aiohttp, torch, numpy, Pillow
- **Custom model names**: `custom_model` input overrides the preset `model` dropdown for third-party endpoints

### Credential Resolution

The node loads credentials from a `.env` file in its own directory on first use. `_load_dotenv_once()` parses key=value pairs (skipping comments and blank lines) and populates `os.environ`. The node then reads the credential from `os.environ[api_credential_env]`. The `credential_type` dropdown determines whether it's used as `api_key` (Bearer token) or `auth_token`.

### API Client

- `call_openai_images()` — async POST to OpenAI-compatible `/images/generations` or `/images/edits`
- `response_to_tensors()` — parses b64_json or downloads from URL, returns list of `(H, W, C)` float32 RGBA tensors
- `build_generation_payload()` / `build_edit_payload()` — model-specific JSON payload builders
