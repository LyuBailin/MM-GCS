from openai import OpenAI
from anthropic import Anthropic
from dotenv import load_dotenv
import os
import logging

load_dotenv()

logger = logging.getLogger(__name__)


class LLMProvider:
    """LLM提供商统一接口"""

    def __init__(self, provider="openai"):
        self.provider = provider

        if provider == "openai":
            self.client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_API_BASE_URL", "https://api.openai-proxy.org/v1")
            )
            self.model = "gpt-4-turbo"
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
            self.model = os.getenv("LLM_MODEL_ID", "gemma3:12b")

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
        try:
            if self.provider == "openai":
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens*2,
                    temperature=0.5
                )
                content = response.choices[0].message.content
            elif self.provider == "anthropic":
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    messages=[{"role": "user", "content": prompt}]
                )
                content = response.content[0].text
            else:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=0.5
                )
                content = response.choices[0].message.content

            # 验证响应非空
            if content is None or not content.strip():
                logger.warning(f"LLM返回空响应 (model={self.model})")
                raise RuntimeError("LLM返回空响应")

            return content

        except RuntimeError:
            raise
        except Exception as e:
            logger.error(f"LLM调用异常 (model={self.model}): {e}")
            raise RuntimeError(f"LLM调用失败: {e}") from e
