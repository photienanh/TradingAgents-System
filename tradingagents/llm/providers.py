"""
Cấu hình LLM tập trung: mỗi provider dùng đúng một model.

Provider chính lấy từ tham số truyền vào, nếu không có thì từ LLM_PROVIDER
trong .env, mặc định là openai. Các provider còn lại có API key là fallback.
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

DEFAULT_PROVIDER = "openai"


@dataclass(frozen=True)
class LLMProvider:
    id: str
    label: str
    model: str
    base_url: str
    api_key_env: str
    supports_temperature: bool = True
    # Reasoning được tắt ở mọi provider: DeepSeek bắt buộc gửi lại
    # reasoning_content trong vòng lặp tool, mà ChatOpenAI không giữ trường này.
    chat_kwargs: Dict[str, Any] = field(default_factory=dict)

    @property
    def api_key(self) -> str:
        return (os.getenv(self.api_key_env) or "").strip()


# Thứ tự khai báo cũng là thứ tự fallback.
PROVIDERS: Dict[str, LLMProvider] = {
    p.id: p
    for p in (
        LLMProvider(
            id="openai",
            label="OpenAI",
            model="gpt-6-luna",
            base_url="https://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
            supports_temperature=False,
            chat_kwargs={"use_responses_api": True, "reasoning": {"effort": "none"}},
        ),
        LLMProvider(
            id="openrouter",
            label="OpenRouter",
            model="deepseek/deepseek-v4.1-flash-1214",
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
            chat_kwargs={
                "use_responses_api": False,
                "extra_body": {"reasoning": {"enabled": False}},
            },
        ),
        LLMProvider(
            id="deepseek",
            label="DeepSeek",
            # Tên API của DeepSeek-V4.1-Flash-1214.
            model="deepseek-flash",
            base_url="https://api.deepseek.com",
            api_key_env="DEEPSEEK_API_KEY",
            chat_kwargs={
                "use_responses_api": False,
                "extra_body": {"thinking": {"type": "disabled"}},
            },
        ),
    )
}


def resolve_provider(provider: Optional[str] = None) -> str:
    """Trả về id provider chính, báo lỗi nếu tên không hợp lệ."""
    name = (provider or os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    name = name or DEFAULT_PROVIDER
    if name not in PROVIDERS:
        raise ValueError(f"LLM provider '{name}' không hợp lệ. Chọn một trong: {', '.join(PROVIDERS)}.")
    return name


def get_provider_chain(provider: Optional[str] = None) -> List[LLMProvider]:
    """Provider chính đứng đầu, theo sau là các fallback; bỏ qua provider thiếu API key."""
    primary = resolve_provider(provider)
    ordered = [PROVIDERS[primary]] + [p for p in PROVIDERS.values() if p.id != primary]
    chain = [p for p in ordered if p.api_key]
    if not chain:
        raise RuntimeError(
            "Chưa có API key cho LLM. Thiết lập ít nhất một biến: "
            + ", ".join(p.api_key_env for p in PROVIDERS.values())
        )
    if chain[0].id != primary:
        logger.warning(
            "[LLM] Thiếu %s, dùng %s thay cho %s",
            PROVIDERS[primary].api_key_env, chain[0].id, primary,
        )
    return chain


class FallbackChatModel(Runnable):
    """Gọi lần lượt từng provider cho đến khi có provider thành công.

    Không định nghĩa ainvoke: bản mặc định chạy invoke trong thread, tránh lỗi
    "Event loop is closed" do ChatOpenAI dùng chung async client giữa các event loop.
    """

    def __init__(self, models: List[Tuple[str, Runnable]]):
        self._models = models

    def bind_tools(self, tools, **kwargs) -> "FallbackChatModel":
        return FallbackChatModel(
            [(name, model.bind_tools(tools, **kwargs)) for name, model in self._models]
        )

    def invoke(self, input, config=None, **kwargs):
        for i, (name, model) in enumerate(self._models):
            try:
                return _with_text_content(model.invoke(input, config=config, **kwargs))
            except Exception as exc:
                self._handle_failure(i, name, exc)

    def _handle_failure(self, index: int, name: str, exc: Exception) -> None:
        """Ghi log rồi để vòng lặp thử provider kế tiếp; hết provider thì ném lại lỗi."""
        if index + 1 >= len(self._models):
            logger.error("[LLM] %s thất bại, không còn provider fallback: %s", name, exc)
            raise exc
        logger.warning("[LLM] %s thất bại, chuyển sang %s: %s", name, self._models[index + 1][0], exc)


def _with_text_content(message: AIMessage) -> AIMessage:
    """Responses API trả content dạng list block; các agent cần chuỗi."""
    if isinstance(message.content, str):
        return message
    return message.model_copy(update={"content": str(message.text)})


def build_llm(provider: Optional[str] = None, temperature: Optional[float] = None) -> FallbackChatModel:
    """Tạo LLM cho provider được chọn, kèm các provider fallback."""
    models: List[Tuple[str, Runnable]] = []
    for p in get_provider_chain(provider):
        kwargs = dict(p.chat_kwargs)
        if temperature is not None and p.supports_temperature:
            kwargs["temperature"] = temperature
        models.append((
            p.id,
            ChatOpenAI(model=p.model, base_url=p.base_url, api_key=p.api_key, timeout=120, **kwargs),
        ))
    return FallbackChatModel(models)
