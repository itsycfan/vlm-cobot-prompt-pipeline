"""LLM/VLM API client wrapper for GPT-4o and Claude API calls."""

import json
import base64
import sys
import os
import importlib
from pathlib import Path
from typing import Dict, Any, Optional, Union, Tuple
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    get_config = importlib.import_module('infra_config').get_config
except ImportError:
    get_config = None


def _encode_image(image_path: Union[str, Path]) -> Tuple[str, str]:
    """Encode image to base64 and detect media type."""
    image_path = Path(image_path)
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode('utf-8')
    ext_to_mime = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.gif': 'image/gif', '.webp': 'image/webp'}
    return image_data, ext_to_mime.get(image_path.suffix.lower(), 'image/jpeg')


def _clean_json_response(response: str) -> str:
    """Clean JSON response by removing markdown code blocks."""
    response = response.strip()
    if response.startswith("```json"):
        response = response[7:]
    elif response.startswith("```"):
        response = response[3:]
    if response.endswith("```"):
        response = response[:-3]
    return response.strip()


def _get_config_value(config: Optional[Any], key: str, default: Any) -> Any:
    """Safely get config value with fallback."""
    if config:
        try:
            return config.get(key, default)
        except Exception:
            return default
    return default


class LLMClient:
    """LLM client for GPT-4o text prompts."""
    
    def __init__(self):
        config = None
        if get_config:
            try:
                config = get_config()
            except Exception:
                pass
        self.model = _get_config_value(config, "llm.model", "gpt-4o")
        self.api_key = _get_config_value(config, "llm.api_key", "")
        self.base_url = _get_config_value(config, "llm.base_url", "https://api.openai.com/v1")
        self.temperature = _get_config_value(config, "llm.temperature", 0.7)
        self.max_tokens = _get_config_value(config, "llm.max_tokens", 2000)
        self.timeout = _get_config_value(config, "llm.timeout", 30)
    
    def call(self, prompt: str, system_prompt: Optional[str] = None, json_mode: bool = False) -> str:
        """Call LLM with text prompt."""
        if not self.api_key:
            raise ValueError("API key not configured")
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature, "max_tokens": self.max_tokens}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        response = requests.post(f"{self.base_url}/chat/completions", headers={"Authorization": f"Bearer {self.api_key}"}, json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    
    def call_json(self, prompt: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """Call LLM and return parsed JSON."""
        response = self.call(prompt, system_prompt, json_mode=True)
        return json.loads(response)
    
    def call_vision(self, prompt: str, image_path: Union[str, Path], system_prompt: Optional[str] = None, json_mode: bool = False) -> str:
        """Call GPT-4o vision API with image and text prompt."""
        if not self.api_key:
            raise ValueError("API key not configured")
        image_data, media_type = _encode_image(image_path)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{image_data}"}}, {"type": "text", "text": prompt}]})
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature, "max_tokens": self.max_tokens}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        response = requests.post(f"{self.base_url}/chat/completions", headers={"Authorization": f"Bearer {self.api_key}"}, json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    
    def call_vision_json(self, prompt: str, image_path: Union[str, Path], system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """Call GPT-4o vision API and return parsed JSON."""
        response = self.call_vision(prompt, image_path, system_prompt, json_mode=True)
        cleaned = _clean_json_response(response)
        if not cleaned:
            raise ValueError("Empty response from GPT-4o vision")
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse JSON response. Content: {cleaned[:200]}... Error: {e}")


class VLMClient:
    """VLM client for Claude image + text prompts."""
    
    def __init__(self):
        config = None
        if get_config:
            try:
                config = get_config()
            except Exception:
                pass
        self.model = _get_config_value(config, "vlm.model", "claude-sonnet-4-5-20250929")
        self.api_key = _get_config_value(config, "vlm.api_key", "")
        self.base_url = _get_config_value(config, "vlm.base_url", "https://api.anthropic.com/v1")
        self.temperature = _get_config_value(config, "vlm.temperature", 0.7)
        self.max_tokens = _get_config_value(config, "vlm.max_tokens", 1000)
        self.timeout = _get_config_value(config, "vlm.timeout", 30)
    
    def call(self, prompt: str, image_path: Union[str, Path], json_mode: bool = False) -> str:
        """Call Claude VLM with image and text prompt."""
        if not self.api_key:
            raise ValueError("API key not configured")
        image_data, media_type = _encode_image(image_path)
        messages = [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_data}}, {"type": "text", "text": prompt}]}]
        payload = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if json_mode:
            payload["system"] = "You must respond with valid JSON only. Do not include any markdown formatting, code blocks, or additional text. Return only the raw JSON object."
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
        response = requests.post(f"{self.base_url}/messages", headers=headers, json=payload, timeout=self.timeout)
        response.raise_for_status()
        result = response.json()
        if "content" in result and len(result["content"]) > 0:
            return result["content"][0]["text"]
        raise ValueError("No content in Claude response")
    
    def call_json(self, prompt: str, image_path: Union[str, Path]) -> Dict[str, Any]:
        """Call VLM and return parsed JSON."""
        response = self.call(prompt, image_path, json_mode=True)
        cleaned = _clean_json_response(response)
        
        if not cleaned:
            raise ValueError("Empty response from VLM")
        
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse JSON response. Content: {cleaned[:200]}... Error: {e}")
    
    def call_multiple(self, prompt: str, image_path: Union[str, Path], num_runs: int = 3) -> list:
        """Call VLM multiple times for robustness."""
        responses = []
        for _ in range(num_runs):
            try:
                responses.append(self.call(prompt, image_path))
            except Exception as e:
                print(f"VLM call failed: {e}")
        return responses


_llm_client = None
_vlm_client = None


def get_llm_client() -> LLMClient:
    """Get global LLM client instance."""
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client


def get_vlm_client() -> VLMClient:
    """Get global VLM client instance."""
    global _vlm_client
    if _vlm_client is None:
        _vlm_client = VLMClient()
    return _vlm_client


if __name__ == "__main__":
    print("=" * 60)
    print("LLM/VLM Client Test")
    print("=" * 60)
    print("\n[Test 1] LLM Client Initialization...")
    try:
        llm = get_llm_client()
        print(f"  ✓ Model: {llm.model}")
        print(f"  ✓ API Key: {'Configured' if llm.api_key else 'Not configured'}")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
    print("\n[Test 2] VLM Client Initialization...")
    try:
        vlm = get_vlm_client()
        print(f"  ✓ Model: {vlm.model}")
        print(f"  ✓ API Key: {'Configured' if vlm.api_key else 'Not configured'}")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
    print("\n[Note] To test actual API calls, ensure API keys are configured in infra_config.")
    print("=" * 60)
