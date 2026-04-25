# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A ComfyUI custom node that calls OpenAI's image generation/editing APIs with configurable endpoint and server-side credential storage. No extra dependencies beyond ComfyUI's built-in packages (aiohttp, torch, numpy, Pillow).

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
Exports `NODE_CLASS_MAPPINGS` and `NODE_DISPLAY_NAME_MAPPINGS` for ComfyUI auto-discovery, plus credential helper functions.

### Core Files

| File | Purpose |
|------|---------|
| `nodes.py` | `OpenAIImageNode` class definition with `INPUT_TYPES()` schema and `async generate()` method |
| `api_client.py` | HTTP client using aiohttp: request building, multipart upload, response parsing to torch tensors |

### Key Design Decisions

- **Async execution**: The `generate` method is `async def` to work with ComfyUI's async event loop
- **Server-side credentials**: Stored in ComfyUI's `user/comfy.settings.json` via `folder_paths.get_user_directory()`, never in workflow JSON
- **No extra dependencies**: Uses only ComfyUI's built-in aiohttp, torch, numpy, Pillow
- **Custom model names**: `custom_model` input overrides the preset `model` dropdown for third-party endpoints

### Credential Storage

Two separate settings keys in `comfy.settings.json`:
- `openai_image_node.api_keys` — OpenAI API keys (sk-...)
- `openai_image_node.auth_tokens` — Bearer auth tokens

Written with `os.chmod(0o600)` for file-level security.

### API Client

- `call_openai_images()` — async POST to OpenAI-compatible `/images/generations` or `/images/edits`
- `response_to_tensors()` — parses b64_json or downloads from URL, returns list of `(H, W, C)` float32 RGBA tensors
- `build_generation_payload()` / `build_edit_payload()` — model-specific JSON payload builders
