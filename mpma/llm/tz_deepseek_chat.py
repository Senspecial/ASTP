import asyncio
import atexit
from dataclasses import asdict
from typing import List, Union, Optional, Dict, Any

import async_timeout
from openai import OpenAI, AsyncOpenAI
from tenacity import retry, wait_random_exponential, stop_after_attempt

from mpma.llm.format import LLM_Message
from mpma.llm.price import cost_count
from mpma.llm.llm import LLM
from mpma.llm.llm_registry import LLMRegistry


# ---- Hard-coded config for self-hosted DeepSeek-V4-Flash service ----
TZ_BASE_URL: str = "http://29.160.160.13:8000/openapi"
TZ_API_KEY: str = "empty"
TZ_MODEL: str = "tz-ds-v4"
TZ_EXTRA_BODY: Dict[str, Any] = {"top_k": 50, "repetition_penalty": 1.05}
TZ_EXTRA_HEADERS: Dict[str, str] = {"header_key_1": "header_value_1"}


# --- Persistent client pool (avoids per-call TLS handshake + GC-time
# ``Event loop is closed`` warnings from short-lived httpx clients). ---
_TZ_ACLIENT: Optional[AsyncOpenAI] = None
_TZ_SCLIENT: Optional[OpenAI] = None


def _get_tz_aclient() -> AsyncOpenAI:
    global _TZ_ACLIENT
    if _TZ_ACLIENT is None:
        _TZ_ACLIENT = AsyncOpenAI(api_key=TZ_API_KEY, base_url=TZ_BASE_URL)
    return _TZ_ACLIENT


def _get_tz_sclient() -> OpenAI:
    global _TZ_SCLIENT
    if _TZ_SCLIENT is None:
        _TZ_SCLIENT = OpenAI(api_key=TZ_API_KEY, base_url=TZ_BASE_URL)
    return _TZ_SCLIENT


def _close_tz_clients() -> None:
    global _TZ_ACLIENT, _TZ_SCLIENT
    if _TZ_SCLIENT is not None:
        try:
            _TZ_SCLIENT.close()
        except Exception:
            pass
        _TZ_SCLIENT = None
    if _TZ_ACLIENT is not None:
        try:
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(_TZ_ACLIENT.close())
            finally:
                loop.close()
        except Exception:
            pass
        _TZ_ACLIENT = None


atexit.register(_close_tz_clients)


def tz_ds_chat(
    model: str,
    messages: List[LLM_Message],
    max_tokens: int = 8192,
    temperature: float = 0.0,
    num_comps: int = 1,
    return_cost: bool = False,
) -> Union[List[str], str]:
    if messages[0].content == '$skip$':
        return ''

    client = _get_tz_sclient()

    formated_messages = [asdict(message) for message in messages]
    response = client.chat.completions.create(
        model=TZ_MODEL,
        messages=formated_messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=1,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        n=num_comps,
        extra_body=TZ_EXTRA_BODY,
        extra_headers=TZ_EXTRA_HEADERS,
    )

    if num_comps == 1:
        cost_count(response, model)
        return response.choices[0].message.content

    cost_count(response, model)
    return [choice.message.content for choice in response.choices]


@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(10))
async def tz_ds_achat(
    model: str,
    messages: List[LLM_Message],
    max_tokens: int = 8192,
    temperature: float = 0.0,
    num_comps: int = 1,
    return_cost: bool = False,
) -> Union[List[str], str]:
    if messages[0].content == '$skip$':
        return ''

    aclient = _get_tz_aclient()

    formated_messages = [asdict(message) for message in messages]
    try:
        async with async_timeout.timeout(1000):
            response = await aclient.chat.completions.create(
                model=TZ_MODEL,
                messages=formated_messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=1,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                n=num_comps,
                extra_body=TZ_EXTRA_BODY,
                extra_headers=TZ_EXTRA_HEADERS,
            )
    except asyncio.TimeoutError:
        print('Timeout')
        raise TimeoutError("TZ DeepSeek Timeout")

    if num_comps == 1:
        cost_count(response, model)
        return response.choices[0].message.content

    cost_count(response, model)
    return [choice.message.content for choice in response.choices]


@LLMRegistry.register('TZDeepSeekChat')
class TZDeepSeekChat(LLM):

    def __init__(self, model_name: str):
        self.model_name = model_name

    async def agen(
        self,
        messages: List[LLM_Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:

        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS

        if isinstance(messages, str):
            messages = [LLM_Message(role="user", content=messages)]

        return await tz_ds_achat(
            self.model_name,
            messages,
            max_tokens,
            temperature,
            num_comps,
        )

    def gen(
        self,
        messages: List[LLM_Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:

        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS

        if isinstance(messages, str):
            messages = [LLM_Message(role="user", content=messages)]

        return tz_ds_chat(
            self.model_name,
            messages,
            max_tokens,
            temperature,
            num_comps,
        )
