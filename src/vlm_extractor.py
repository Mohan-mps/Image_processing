"""OpenAI-compatible chat API client for Qwen vision-based chart tick extraction."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any

import requests

from .prompt_manager import PromptRequest, image_to_base64
from .validator import validate_vlm_result

LOGGER = logging.getLogger(__name__)
_MIN_RETRY_TOKEN_INCREASE = 512
_MAX_RETRY_NUM_PREDICT = 4096


class VLMExtractor:
    """OpenAI-compatible chat API client for Qwen vision-based extraction.
    
    Thread-Safety Notes:
    - The underlying requests.Session is thread-safe for making concurrent requests
    - Connection pooling allows efficient parallel HTTP requests across threads
    - Multiple VLMExtractor instances can be used concurrently
    - Use context manager (with statement) or call close() to cleanup resources
    """
    
    def __init__(
        self,
        model: str = "qwen3.5-9b-q6",
        base_url: str = "http://192.168.60.69:8080/v1/chat/completions",
        temperature: float = 0.0,
        num_predict: int = 512,
        timeout: float = 180.0,
        retries: int = 4,
        request_session: requests.Session | None = None,
        retry_backoff: float = 2.0,
    ) -> None:
        if not model.strip():
            raise ValueError("Ollama model name cannot be empty")
        if temperature < 0 or num_predict < 1 or timeout <= 0 or retries < 0:
            raise ValueError("Invalid Ollama generation or retry settings")
        if retry_backoff < 0:
            raise ValueError("Retry backoff must be non-negative")
        self.model = model
        self.chat_completions_url = base_url.rstrip("/")
        self.temperature = temperature
        self.num_predict = num_predict
        self.timeout = timeout
        self.retries = retries
        self.retry_backoff = retry_backoff
        
        # Use provided session or create one with optimized connection pooling
        if request_session is not None:
            self._session = request_session
        else:
            self._session = requests.Session()
            # Configure adapter for connection pooling and retries
            from requests.adapters import HTTPAdapter
            from urllib3.util.retry import Retry
            
            # Optimize connection pool size for parallel requests
            adapter = HTTPAdapter(
                pool_connections=10,  # Number of connection pools
                pool_maxsize=20,      # Max connections per pool
                max_retries=Retry(
                    total=0,  # We handle retries ourselves
                    connect=0,
                    read=0,
                    redirect=3,
                    status_forcelist=None,
                )
            )
            self._session.mount('http://', adapter)
            self._session.mount('https://', adapter)
            
            # Set default headers for keep-alive
            self._session.headers.update({
                'Connection': 'keep-alive',
                'Keep-Alive': '300',
            })
    
    def close(self) -> None:
        """Close the HTTP session and cleanup resources."""
        if hasattr(self, '_session'):
            self._session.close()
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - cleanup session."""
        self.close()
        return False

    def extract(self, request: PromptRequest) -> dict[str, Any]:
        return self._extract_validated(
            request,
            validate_vlm_result,
            "axis-tick",
        )

    def extract_json(
        self,
        request: PromptRequest,
        validator: Callable[[Any], dict[str, Any]],
        result_description: str = "structured",
    ) -> dict[str, Any]:
        """Return validated JSON for another task using the same Ollama client."""
        return self._extract_validated(request, validator, result_description)

    def _extract_validated(
        self,
        request: PromptRequest,
        validator: Callable[[Any], dict[str, Any]],
        result_description: str,
    ) -> dict[str, Any]:
        if not request.images:
            raise ValueError("At least one image is required")
        encoded_images = [image_to_base64(image) for image in request.images]
        prompt = request.prompt
        output_token_limit = self.num_predict
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                response = self._session.post(
                    self.chat_completions_url,
                    json={
                        "model": self.model,
                        "stream": False,
                        "temperature": self.temperature,
                        "max_tokens": output_token_limit,
                        "response_format": {"type": "json_object"},
                        "chat_template_kwargs": {"enable_thinking": False},
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": prompt},
                                    *[
                                        {
                                            "type": "image_url",
                                            "image_url": {
                                                "url": f"data:image/png;base64,{image}"
                                            },
                                        }
                                        for image in encoded_images
                                    ],
                                ],
                            }
                        ],
                    },
                    timeout=self.timeout,
                )
                response.raise_for_status()
                body = response.json()
                try:
                    if not isinstance(body, dict):
                        raise ValueError("Chat completion response must be a JSON object")
                    choices = body.get("choices")
                    if not isinstance(choices, list) or not choices:
                        raise ValueError("Chat completion response has no choices")
                    choice = choices[0]
                    if not isinstance(choice, dict):
                        raise ValueError("Chat completion choice must be a JSON object")
                    message = choice.get("message")
                    if not isinstance(message, dict):
                        raise ValueError("Chat completion response has no message object")
                    content = message.get("content")
                    if not isinstance(content, str):
                        raise ValueError(
                            "Chat completion response has no message.content string"
                        )
                    parsed = json.loads(
                        self._strip_code_fence(content),
                        parse_int=str,
                        parse_float=str,
                    )
                    usage = body.get("usage") or {}
                    prompt_tokens = usage.get("prompt_tokens", "?")
                    completion_tokens = usage.get("completion_tokens", "?")
                    total_tokens = usage.get("total_tokens", "?")
                    LOGGER.info(
                        "VLM tokens — prompt: %s  completion: %s  total: %s  "
                        "[task: %s, model: %s]",
                        prompt_tokens,
                        completion_tokens,
                        total_tokens,
                        result_description,
                        self.model,
                    )
                    return validator(parsed)
                except (json.JSONDecodeError, ValueError, TypeError) as exc:
                    last_error = exc
                    if attempt >= self.retries:
                        break
                    if isinstance(exc, json.JSONDecodeError):
                        previous_limit = output_token_limit
                        output_token_limit = min(
                            max(
                                output_token_limit * 2,
                                output_token_limit + _MIN_RETRY_TOKEN_INCREASE,
                            ),
                            max(self.num_predict, _MAX_RETRY_NUM_PREDICT),
                        )
                        prompt = (
                            request.prompt
                            + "\nYour previous response was incomplete or invalid JSON. "
                            f"Return one complete, valid JSON object for the "
                            f"{result_description} task, following the requested schema "
                            "exactly. Do not stop before closing all strings, arrays, "
                            "and objects."
                        )
                        if output_token_limit > previous_limit:
                            LOGGER.warning(
                                "Retrying incomplete Qwen JSON response (%d/%d) "
                                "with num_predict=%d",
                                attempt + 1,
                                self.retries,
                                output_token_limit,
                            )
                        # No sleep needed - retry immediately with more tokens
                    else:
                        prompt = (
                            request.prompt
                            + "\nYour previous response was invalid: "
                            + str(exc)
                            + f". Return one valid JSON object for the {result_description} "
                            "task, following the requested schema exactly."
                        )
                        LOGGER.warning(
                            "Retrying invalid Qwen JSON response (%d/%d): %s",
                            attempt + 1,
                            self.retries,
                            exc,
                        )
                        # No sleep needed for validation errors
            except requests.RequestException as exc:
                last_error = exc
                if attempt >= self.retries:
                    break
                # Calculate exponential backoff sleep time
                sleep_time = self.retry_backoff * (2 ** attempt)
                LOGGER.warning(
                    "Chat API request failed (%d/%d): %s. Retrying in %.1f seconds...",
                    attempt + 1,
                    self.retries,
                    exc,
                    sleep_time,
                )
                time.sleep(sleep_time)
        raise RuntimeError(
            f"Model {self.model!r} did not return a valid "
            f"{result_description} JSON response "
            f"after {self.retries + 1} attempt(s): {last_error}"
        ) from last_error

    @staticmethod
    def _strip_code_fence(content: str) -> str:
        value = content.strip()
        if value.startswith("```"):
            lines = value.splitlines()
            if len(lines) >= 3 and lines[-1].strip().startswith("```"):
                return "\n".join(lines[1:-1]).strip()
        return value
