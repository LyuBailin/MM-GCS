"""
Module: llm_integration.py
Description: Unified interface for LLM providers (OpenAI, Anthropic, Ollama).
"""

import json
import logging
import os
import time

from anthropic import Anthropic
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

logger = logging.getLogger(__name__)


class LLMProvider:
    """LLM提供商统一接口"""

    def __init__(self, provider="openai", model_id=None):
        self.provider = provider
        # Timeout + retry config (尤其针对 Ollama /v1 偶发空 content)
        self.request_timeout_s = float(os.getenv("LLM_REQUEST_TIMEOUT_S", "120"))
        self.empty_response_retries = int(os.getenv("LLM_EMPTY_RESPONSE_RETRIES", "2"))
        self.retry_backoff_s = float(os.getenv("LLM_RETRY_BACKOFF_S", "1.0"))
        self.retry_backoff_multiplier = float(os.getenv("LLM_RETRY_BACKOFF_MULTIPLIER", "2.0"))
        self.retry_on_exception = os.getenv("LLM_RETRY_ON_EXCEPTION", "true").lower() in ("1", "true", "yes", "y")

        if provider == "openai":
            self.client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_API_BASE_URL", "https://api.openai-proxy.org/v1")
            )
            # self.model = "gpt-5-mini"
            self.model = "gemini-3.1-flash-lite"
        elif provider == "anthropic":
            self.client = Anthropic(
                api_key=os.getenv("ANTHROPIC_API_KEY")
            )
            self.model = "claude-3-opus-20240229"
        else:
            self.client = OpenAI(
                api_key=os.getenv("LLM_API_KEY", "ollama"),
                base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
            )
            self.model = model_id or os.getenv("LLM_MODEL_ID", "gemma3:12b")

    def invoke(self, prompt: str, max_tokens=1024) -> str:
        """调用LLM

        Args:
            prompt: 输入提示
            max_tokens: 最大输出token数。对于推理模型(deepseek-r1等)，
                        <think>块也计入token，因此需要较大的限制。

        Returns:
            LLM响应文本

        Raises:
            RuntimeError: LLM调用失败或返回空响应
        """
        attempts = max(1, 1 + self.empty_response_retries)
        backoff_s = max(0.0, self.retry_backoff_s)

        for attempt in range(1, attempts + 1):
            try:
                if self.provider == "openai":
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=max_tokens * 2,
                        temperature=0.5,
                        timeout=self.request_timeout_s,
                    )
                    content = response.choices[0].message.content
                elif self.provider == "anthropic":
                    response = self.client.messages.create(
                        model=self.model,
                        max_tokens=max_tokens,
                        messages=[{"role": "user", "content": prompt}],
                        timeout=self.request_timeout_s,
                    )
                    content = response.content[0].text
                else:
                    # 本地/自建 OpenAI 兼容接口（如 Ollama /v1）
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=max_tokens,
                        temperature=0.5,
                        timeout=self.request_timeout_s,
                    )
                    content = response.choices[0].message.content

                if content is None or not str(content).strip():
                    logger.warning(
                        "LLM returned empty content (attempt=%s/%s, provider=%s, model=%s, timeout_s=%s)",
                        attempt,
                        attempts,
                        self.provider,
                        self.model,
                        self.request_timeout_s,
                    )
                    if attempt < attempts:
                        time.sleep(backoff_s)
                        backoff_s *= max(1.0, self.retry_backoff_multiplier)
                        continue
                    raise RuntimeError("LLM返回空响应")

                return content

            except RuntimeError:
                raise
            except Exception as e:
                logger.warning(
                    "LLM invoke exception (attempt=%s/%s, provider=%s, model=%s, timeout_s=%s): %s",
                    attempt,
                    attempts,
                    self.provider,
                    self.model,
                    self.request_timeout_s,
                    e,
                )
                if attempt < attempts and self.retry_on_exception:
                    time.sleep(backoff_s)
                    backoff_s *= max(1.0, self.retry_backoff_multiplier)
                    continue
                logger.error(f"LLM调用异常 (model={self.model}): {e}")
                raise RuntimeError(f"LLM调用失败: {e}") from e
