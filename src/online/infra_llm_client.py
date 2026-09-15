"""
LLM/VLM API client - Simple wrapper for GPT-4o and Claude API calls.
"""

import json
import base64
from pathlib import Path
from typing import Dict, Any, Optional, Union
import requests

try:
    import importlib
    _config_module = importlib.import_module('infra_config')
    get_config = _config_module.get_config
except ImportError:
    get_config = None

try:
    import importlib
    _log_module = importlib.import_module('infra_log')
    Logger = _log_module.Logger
except ImportError:
    Logger = None


class LLMClient:
    """Simple LLM client for GPT-4o text prompts."""
    
    def __init__(self):
        """Initialize with config from system.json"""
        config = None
        if get_config:
            try:
                config = get_config()
            except Exception:
                config = None
        
        if config:
            self.model = config.get("llm.model", "gpt-4o")
            self.api_key = config.get("llm.api_key", "")
            self.base_url = config.get("llm.base_url", "https://api.openai.com/v1")
            self.temperature = config.get("llm.temperature", 0.7)
            self.max_tokens = config.get("llm.max_tokens", 2000)
            self.timeout = config.get("llm.timeout", 30)
        else:
            self.model = "gpt-4o"
            self.api_key = ""
            self.base_url = "https://api.openai.com/v1"
            self.temperature = 0.7
            self.max_tokens = 2000
            self.timeout = 30
    
    def call(self, prompt: str, system_prompt: Optional[str] = None, json_mode: bool = False) -> str:
        """
        Call LLM with text prompt.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            json_mode: If True, return JSON format
            
        Returns:
            Response text
        """
        if not self.api_key:
            raise ValueError("API key not configured")
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }
        
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=self.timeout
        )
        
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"]
    
    def call_json(self, prompt: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """Call LLM and return parsed JSON."""
        response = self.call(prompt, system_prompt, json_mode=True)
        return json.loads(response)
    
    def _encode_image(self, image_path: Union[str, Path]) -> tuple:
        """Encode image to base64 and detect media type."""
        image_path = Path(image_path)
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode('utf-8')
        
        # Detect media type from file extension
        ext = image_path.suffix.lower()
        if ext in ['.jpg', '.jpeg']:
            media_type = 'image/jpeg'
        elif ext == '.png':
            media_type = 'image/png'
        elif ext == '.gif':
            media_type = 'image/gif'
        elif ext == '.webp':
            media_type = 'image/webp'
        else:
            media_type = 'image/jpeg'  # default
        
        return image_data, media_type
    
    def call_vision(self, prompt: str, image_path: Union[str, Path], system_prompt: Optional[str] = None, json_mode: bool = False) -> str:
        """
        Call GPT-4o vision API with image and text prompt.
        
        Args:
            prompt: Text prompt
            image_path: Path to image file
            system_prompt: Optional system prompt
            json_mode: If True, return JSON format
            
        Returns:
            Response text
        """
        if not self.api_key:
            raise ValueError("API key not configured")
        
        image_data, media_type = self._encode_image(image_path)
        
        # Build messages for GPT-4o vision API
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{media_type};base64,{image_data}"
                    }
                },
                {
                    "type": "text",
                    "text": prompt
                }
            ]
        })
        
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }
        
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=self.timeout
        )
        
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"]
    
    def call_vision_json(self, prompt: str, image_path: Union[str, Path], system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """Call GPT-4o vision API and return parsed JSON."""
        response = self.call_vision(prompt, image_path, system_prompt, json_mode=True)
        
        # Clean response: remove markdown code blocks if present
        response = response.strip()
        
        # Remove markdown code block markers if present
        if response.startswith("```json"):
            response = response[7:]  # Remove ```json
        elif response.startswith("```"):
            response = response[3:]  # Remove ```
        
        if response.endswith("```"):
            response = response[:-3]  # Remove closing ```
        
        response = response.strip()
        
        # Check if response is empty
        if not response:
            raise ValueError("Empty response from GPT-4o vision")
        
        try:
            return json.loads(response)
        except json.JSONDecodeError as e:
            # Provide more helpful error message
            raise ValueError(f"Failed to parse JSON response. Response content: {response[:200]}... Error: {e}")


class VLMClient:
    """Simple VLM client for Claude image + text prompts."""
    
    def __init__(self):
        """Initialize with config from system.json"""
        config = None
        if get_config:
            try:
                config = get_config()
            except Exception:
                config = None
        
        if config:
            self.model = config.get("vlm.model", "claude-sonnet-4-5-20250929")
            self.api_key = config.get("vlm.api_key", "")
            self.base_url = config.get("vlm.base_url", "https://api.anthropic.com/v1")
            self.temperature = config.get("vlm.temperature", 0.7)
            self.max_tokens = config.get("vlm.max_tokens", 1000)
            self.timeout = config.get("vlm.timeout", 30)
        else:
            self.model = "claude-sonnet-4-5-20250929"
            self.api_key = ""
            self.base_url = "https://api.anthropic.com/v1"
            self.temperature = 0.7
            self.max_tokens = 1000
            self.timeout = 30
    
    def _encode_image(self, image_path: Union[str, Path]) -> tuple:
        """Encode image to base64 and detect media type."""
        image_path = Path(image_path)
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode('utf-8')
        
        # Detect media type from file extension
        ext = image_path.suffix.lower()
        if ext in ['.jpg', '.jpeg']:
            media_type = 'image/jpeg'
        elif ext == '.png':
            media_type = 'image/png'
        elif ext == '.gif':
            media_type = 'image/gif'
        elif ext == '.webp':
            media_type = 'image/webp'
        else:
            media_type = 'image/jpeg'  # default
        
        return image_data, media_type
    
    def call(self, prompt: str, image_path: Union[str, Path], json_mode: bool = False) -> str:
        """
        Call Claude VLM with image and text prompt.
        
        Args:
            prompt: Text prompt
            image_path: Path to image file
            json_mode: If True, request JSON format (Claude supports this via system prompt)
            
        Returns:
            Response text
        """
        if not self.api_key:
            raise ValueError("API key not configured")
        
        image_data, media_type = self._encode_image(image_path)
        
        # Build messages for Claude API
        messages = [{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": image_data
                    }
                },
                {
                    "type": "text",
                    "text": prompt
                }
            ]
        }]
        
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens
        }
        
        # Claude uses temperature in payload
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        
        # For JSON mode, add system prompt
        system_prompt = None
        if json_mode:
            system_prompt = "You must respond with valid JSON only. Do not include any markdown formatting, code blocks, or additional text. Return only the raw JSON object."
        
        if system_prompt:
            payload["system"] = system_prompt
        
        # Claude API headers
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json"
        }
        
        response = requests.post(
            f"{self.base_url}/messages",
            headers=headers,
            json=payload,
            timeout=self.timeout
        )
        
        response.raise_for_status()
        result = response.json()
        
        # Claude response format
        if "content" in result and len(result["content"]) > 0:
            return result["content"][0]["text"]
        else:
            raise ValueError("No content in Claude response")
    
    def call_json(self, prompt: str, image_path: Union[str, Path]) -> Dict[str, Any]:
        """Call VLM and return parsed JSON."""
        response = self.call(prompt, image_path, json_mode=True)
        
        # Clean response: remove markdown code blocks if present
        response = response.strip()
        
        # Remove markdown code block markers if present
        if response.startswith("```json"):
            response = response[7:]  # Remove ```json
        elif response.startswith("```"):
            response = response[3:]  # Remove ```
        
        if response.endswith("```"):
            response = response[:-3]  # Remove closing ```
        
        response = response.strip()
        
        # Check if response is empty
        if not response:
            raise ValueError("Empty response from VLM")
        
        try:
            return json.loads(response)
        except json.JSONDecodeError as e:
            # Provide more helpful error message
            raise ValueError(f"Failed to parse JSON response. Response content: {response[:200]}... Error: {e}")
    
    def call_multiple(self, prompt: str, image_path: Union[str, Path], num_runs: int = 3) -> list:
        """
        Call VLM multiple times (for robustness).
        
        Args:
            prompt: Text prompt
            image_path: Path to image file
            num_runs: Number of times to call
            
        Returns:
            List of response strings
        """
        responses = []
        for _ in range(num_runs):
            try:
                response = self.call(prompt, image_path)
                responses.append(response)
            except Exception as e:
                print(f"VLM call failed: {e}")
                continue
        return responses


# Global instances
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
    """
    Test function for LLM/VLM clients.
    Tests both GPT-4o and Claude APIs and logs results.
    """
    import time
    import os
    
    # Initialize logger
    logger = None
    if Logger:
        try:
            logger = Logger(__name__)
        except Exception as e:
            print(f"Warning: Failed to initialize logger: {e}")
    
    print("=" * 60)
    print("LLM/VLM Client Test")
    print("=" * 60)
    
    # Test results
    test_results = {
        "llm_basic": False,
        "llm_json": False,
        "vlm_basic": False,
        "vlm_json": False,
        "vlm_multiple": False
    }
    
    # Initialize clients
    llm = None
    vlm = None
    test_image = None
    
    # Test 1: LLM Basic Call
    print("\n[Test 1] Testing LLM (GPT-4o) basic call...")
    try:
        llm = get_llm_client()
        print(f"  Model: {llm.model}")
        print(f"  API Key configured: {'Yes' if llm.api_key else 'No'}")
        
        if not llm.api_key:
            print("  ✗ Skipped: API key not configured")
            if logger:
                logger.warning("LLM test skipped: API key not configured")
        else:
            test_prompt = "Say 'Hello' in one sentence."
            start_time = time.time()
            response = llm.call(test_prompt)
            duration = (time.time() - start_time) * 1000
            
            print(f"  ✓ Success!")
            print(f"  Response: {response[:100]}...")
            print(f"  Duration: {duration:.2f}ms")
            
            test_results["llm_basic"] = True
            if logger:
                logger.log_operation(
                    operation="llm_basic_test",
                    status="success",
                    input_data={"prompt": test_prompt},
                    output_data={"response": response[:200]},
                    duration_ms=duration
                )
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        test_results["llm_basic"] = False
        if logger:
            logger.error(f"LLM basic test failed: {e}", {"error": str(e)})
    
    # Test 2: LLM JSON Call
    print("\n[Test 2] Testing LLM (GPT-4o) JSON mode...")
    try:
        if not llm or not llm.api_key:
            print("  ✗ Skipped: API key not configured")
        else:
            json_prompt = "Return a JSON object with one field 'status' set to 'ok'."
            start_time = time.time()
            json_response = llm.call_json(json_prompt)
            duration = (time.time() - start_time) * 1000
            
            print(f"  ✓ Success!")
            print(f"  JSON Response: {json.dumps(json_response, indent=2)}")
            print(f"  Duration: {duration:.2f}ms")
            
            test_results["llm_json"] = True
            if logger:
                logger.log_operation(
                    operation="llm_json_test",
                    status="success",
                    input_data={"prompt": json_prompt},
                    output_data={"json_response": json_response},
                    duration_ms=duration
                )
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        test_results["llm_json"] = False
        if logger:
            logger.error(f"LLM JSON test failed: {e}", {"error": str(e)})
    
    # Test 3: VLM Basic Call
    print("\n[Test 3] Testing VLM (Claude) basic call...")
    try:
        vlm = get_vlm_client()
        print(f"  Model: {vlm.model}")
        print(f"  API Key configured: {'Yes' if vlm.api_key else 'No'}")
        
        if not vlm.api_key:
            print("  ✗ Skipped: API key not configured")
            if logger:
                logger.warning("VLM test skipped: API key not configured")
        else:
            # Try to find a test image from config
            config = None
            if get_config:
                try:
                    config = get_config()
                except Exception:
                    config = None
            
            test_image_paths = []
            
            if config:
                try:
                    # Get test images path from config
                    test_images_path = config.get_path("paths.test.images")
                    test_image_paths.append(test_images_path)
                except Exception:
                    pass
            
            # Fallback paths if config not available
            if not test_image_paths:
                test_image_paths = [
                    "code/data/00_test/images",
                    "data/00_test/images"
                ]
            
            for base_path in test_image_paths:
                if os.path.exists(base_path):
                    for ext in ['.jpg', '.jpeg', '.png']:
                        for file in os.listdir(base_path):
                            if file.lower().endswith(ext):
                                test_image = os.path.join(base_path, file)
                                break
                        if test_image:
                            break
                if test_image:
                    break
            
            if not test_image:
                print("  ⚠ Skipped: No test image found")
                if config:
                    try:
                        test_images_path = config.get_path("paths.test.images")
                        print(f"  Hint: Place a test image (jpg/png) in {test_images_path}/")
                    except Exception:
                        print("  Hint: Place a test image (jpg/png) in code/data/00_test/images/")
                else:
                    print("  Hint: Place a test image (jpg/png) in code/data/00_test/images/")
                if logger:
                    logger.warning("VLM test skipped: No test image found")
            else:
                print(f"  Using test image: {test_image}")
                vlm_prompt = "Describe this image briefly in one sentence."
                start_time = time.time()
                vlm_response = vlm.call(vlm_prompt, test_image)
                duration = (time.time() - start_time) * 1000
                
                print(f"  ✓ Success!")
                print(f"  Response: {vlm_response[:200]}...")
                print(f"  Duration: {duration:.2f}ms")
                
                test_results["vlm_basic"] = True
                if logger:
                    logger.log_operation(
                        operation="vlm_basic_test",
                        status="success",
                        input_data={"prompt": vlm_prompt, "image_path": test_image},
                        output_data={"response": vlm_response[:200]},
                        duration_ms=duration
                    )
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        test_results["vlm_basic"] = False
        if logger:
            logger.error(f"VLM basic test failed: {e}", {"error": str(e)})
    
    # Test 4: VLM JSON Call
    print("\n[Test 4] Testing VLM (Claude) JSON mode...")
    try:
        if not vlm.api_key:
            print("  ✗ Skipped: API key not configured")
        elif not test_image:
            print("  ⚠ Skipped: No test image available")
        else:
            json_vlm_prompt = "Return a JSON object with one field 'description' describing this image."
            start_time = time.time()
            json_vlm_response = vlm.call_json(json_vlm_prompt, test_image)
            duration = (time.time() - start_time) * 1000
            
            print(f"  ✓ Success!")
            print(f"  JSON Response: {json.dumps(json_vlm_response, indent=2)}")
            print(f"  Duration: {duration:.2f}ms")
            
            test_results["vlm_json"] = True
            if logger:
                logger.log_operation(
                    operation="vlm_json_test",
                    status="success",
                    input_data={"prompt": json_vlm_prompt, "image_path": test_image},
                    output_data={"json_response": json_vlm_response},
                    duration_ms=duration
                )
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        # Try to get the raw response for debugging
        try:
            if test_image:
                raw_response = vlm.call(json_vlm_prompt, test_image, json_mode=True)
                print(f"  Debug - Raw response: {raw_response[:300]}...")
        except:
            pass
        test_results["vlm_json"] = False
        if logger:
            logger.error(f"VLM JSON test failed: {e}", {"error": str(e)})
    
    # Test 5: VLM Multiple Calls
    print("\n[Test 5] Testing VLM (Claude) multiple calls...")
    try:
        if not vlm.api_key:
            print("  ✗ Skipped: API key not configured")
        elif not test_image:
            print("  ⚠ Skipped: No test image available")
        else:
            multiple_prompt = "Describe this image in one word."
            print(f"  Running 2 calls for testing...")
            start_time = time.time()
            multiple_responses = vlm.call_multiple(multiple_prompt, test_image, num_runs=2)
            duration = (time.time() - start_time) * 1000
            
            print(f"  ✓ Success!")
            print(f"  Number of successful calls: {len(multiple_responses)}/2")
            for i, resp in enumerate(multiple_responses, 1):
                print(f"  Response {i}: {resp[:50]}...")
            print(f"  Total Duration: {duration:.2f}ms")
            
            test_results["vlm_multiple"] = len(multiple_responses) > 0
            if logger:
                logger.log_operation(
                    operation="vlm_multiple_test",
                    status="success" if len(multiple_responses) > 0 else "partial",
                    input_data={"prompt": multiple_prompt, "image_path": test_image, "num_runs": 2},
                    output_data={"successful_calls": len(multiple_responses), "responses": [r[:100] for r in multiple_responses]},
                    duration_ms=duration
                )
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        test_results["vlm_multiple"] = False
        if logger:
            logger.error(f"VLM multiple test failed: {e}", {"error": str(e)})
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    total_tests = len(test_results)
    passed_tests = sum(1 for v in test_results.values() if v)
    
    print(f"Total Tests: {total_tests}")
    print(f"Passed: {passed_tests}")
    print(f"Failed/Skipped: {total_tests - passed_tests}")
    print("\nDetailed Results:")
    for test_name, result in test_results.items():
        status = "✓ PASS" if result else "✗ FAIL/SKIP"
        print(f"  {test_name}: {status}")
    
    if logger:
        logger.info("LLM/VLM client test completed", {
            "total_tests": total_tests,
            "passed_tests": passed_tests,
            "test_results": test_results
        })
    
    print("\n" + "=" * 60)
    if passed_tests == total_tests:
        print("All tests passed! ✓")
    else:
        print("Some tests failed or were skipped. Check logs for details.")
    print("=" * 60)
