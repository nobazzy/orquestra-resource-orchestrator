"""
brain/llm_client.py
───────────────────
Interface agnóstica para chamadas ao LLM.
Suporta: OpenAI, Claude (Anthropic), Groq.
Troca de provider = mudar config.yaml apenas.
"""

import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


# ── Resposta padronizada ─────────────────────────────────────

@dataclass
class LLMResponse:
    raw_text: str               # texto bruto retornado pelo LLM
    provider: str               # openai | claude | groq
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float           # tempo de resposta em ms


# ── Base ─────────────────────────────────────────────────────

class BaseLLMClient(ABC):
    def __init__(self, model: str, max_tokens: int, temperature: float):
        self.model       = model
        self.max_tokens  = max_tokens
        self.temperature = temperature

    @abstractmethod
    def call(self, system_prompt: str, user_message: str) -> LLMResponse:
        ...


# ── OpenAI ───────────────────────────────────────────────────

class OpenAIClient(BaseLLMClient):
    def __init__(self, model: str, max_tokens: int, temperature: float, api_key: Optional[str] = None):
        super().__init__(model, max_tokens, temperature)
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
            logger.info(f"OpenAI client inicializado: {model}")
        except ImportError:
            raise RuntimeError("openai não instalado. Execute: pip install openai")

    def call(self, system_prompt: str, user_message: str) -> LLMResponse:
        t0 = time.time()
        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[
                {"role": "system",  "content": system_prompt},
                {"role": "user",    "content": user_message},
            ],
        )
        latency = (time.time() - t0) * 1000
        choice = response.choices[0]
        return LLMResponse(
            raw_text=choice.message.content,
            provider="openai",
            model=self.model,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            latency_ms=round(latency, 1),
        )


# ── Claude (Anthropic) ───────────────────────────────────────

class ClaudeClient(BaseLLMClient):
    def __init__(self, model: str, max_tokens: int, temperature: float, api_key: Optional[str] = None):
        super().__init__(model, max_tokens, temperature)
        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
            logger.info(f"Claude client inicializado: {model}")
        except ImportError:
            raise RuntimeError("anthropic não instalado. Execute: pip install anthropic")

    def call(self, system_prompt: str, user_message: str) -> LLMResponse:
        t0 = time.time()
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        latency = (time.time() - t0) * 1000
        return LLMResponse(
            raw_text=response.content[0].text,
            provider="claude",
            model=self.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_ms=round(latency, 1),
        )


# ── Groq ─────────────────────────────────────────────────────

class GroqClient(BaseLLMClient):
    def __init__(self, model: str, max_tokens: int, temperature: float, api_key: Optional[str] = None):
        super().__init__(model, max_tokens, temperature)
        try:
            from groq import Groq
            self._client = Groq(api_key=api_key or os.environ.get("GROQ_API_KEY"))
            logger.info(f"Groq client inicializado: {model}")
        except ImportError:
            raise RuntimeError("groq não instalado. Execute: pip install groq")

    def call(self, system_prompt: str, user_message: str) -> LLMResponse:
        t0 = time.time()
        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
        )
        latency = (time.time() - t0) * 1000
        choice = response.choices[0]
        return LLMResponse(
            raw_text=choice.message.content,
            provider="groq",
            model=self.model,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            latency_ms=round(latency, 1),
        )


# ── Factory ───────────────────────────────────────────────────

PROVIDER_MAP = {
    "openai": OpenAIClient,
    "claude": ClaudeClient,
    "groq":   GroqClient,
}

def build_llm_client(config_path: str = "config.yaml") -> BaseLLMClient:
    """
    Instancia o client correto baseado em config.yaml.
    Para trocar de provider: altere llm_provider e model no config.
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    provider    = cfg["orchestrator"]["llm_provider"]
    model       = cfg["llm"]["model"]
    max_tokens  = cfg["llm"].get("max_tokens", 1000)
    temperature = cfg["llm"].get("temperature", 0.1)

    cls = PROVIDER_MAP.get(provider)
    if cls is None:
        raise ValueError(
            f"Provider '{provider}' não suportado. "
            f"Opções: {list(PROVIDER_MAP.keys())}"
        )

    logger.info(f"LLM client: provider={provider}  model={model}")
    return cls(model=model, max_tokens=max_tokens, temperature=temperature)


# ── Execução direta (teste de conectividade) ─────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    client = build_llm_client("config.yaml")
    resp = client.call(
        system_prompt="Responda apenas: OK",
        user_message="ping",
    )
    print(f"Provider:  {resp.provider}")
    print(f"Model:     {resp.model}")
    print(f"Resposta:  {resp.raw_text}")
    print(f"Tokens:    in={resp.input_tokens}  out={resp.output_tokens}")
    print(f"Latência:  {resp.latency_ms} ms")
