import asyncio
import atexit
import os
from dataclasses import asdict
from typing import List, Union, Optional
from dotenv import load_dotenv
import random
import async_timeout
from openai import OpenAI, AsyncOpenAI
from tenacity import retry, wait_random_exponential, stop_after_attempt
import time
from typing import Dict, Any

from mpma.llm.format import LLM_Message
from mpma.llm.price import cost_count
from mpma.llm.llm import LLM
from mpma.llm.llm_registry import LLMRegistry


LM_STUDIO_URL = "http://localhost:1234/v1"


load_dotenv()
OPENAI_API_KEYS=[os.getenv(f"OPENAI_API_KEY")]
for i in range(10):
    if os.getenv(f"OPENAI_API_KEY{i}"):
        OPENAI_API_KEYS.append(os.getenv(f"OPENAI_API_KEY{i}"))


# --- Persistent async client pool ----------------------------------------
# Creating a fresh ``AsyncOpenAI`` for every LLM call wastes ~50-200ms on
# TLS handshake / connection-pool setup and produces a flood of
# ``Event loop is closed`` warnings at shutdown (httpx's GC-time aclose
# touches the loop after asyncio.run() has already closed it). We cache one
# AsyncOpenAI per (api_key, base_url) so the underlying httpx connection
# pool stays warm and shutdown is clean.
_aclient_cache: Dict[str, AsyncOpenAI] = {}
_sclient_cache: Dict[str, OpenAI] = {}


def _get_aclient(api_key: Optional[str] = None, base_url: Optional[str] = None) -> AsyncOpenAI:
    key = f"{api_key or 'default'}|{base_url or 'default'}"
    if key not in _aclient_cache:
        kwargs: Dict[str, Any] = {}
        if api_key is not None:
            kwargs['api_key'] = api_key
        if base_url is not None:
            kwargs['base_url'] = base_url
        _aclient_cache[key] = AsyncOpenAI(**kwargs)
    return _aclient_cache[key]


def _get_sclient(api_key: Optional[str] = None, base_url: Optional[str] = None) -> OpenAI:
    key = f"{api_key or 'default'}|{base_url or 'default'}"
    if key not in _sclient_cache:
        kwargs: Dict[str, Any] = {}
        if api_key is not None:
            kwargs['api_key'] = api_key
        if base_url is not None:
            kwargs['base_url'] = base_url
        _sclient_cache[key] = OpenAI(**kwargs)
    return _sclient_cache[key]


def _close_clients() -> None:
    """Best-effort sync close of cached httpx clients at interpreter exit."""
    for client in list(_sclient_cache.values()):
        try:
            client.close()
        except Exception:
            pass
    _sclient_cache.clear()
    # AsyncOpenAI.close() is a coroutine. Try to flush via a fresh loop
    # only if the running loop is already shut down (typical at exit).
    if not _aclient_cache:
        return
    try:
        loop = asyncio.new_event_loop()
        try:
            for client in list(_aclient_cache.values()):
                try:
                    loop.run_until_complete(client.close())
                except Exception:
                    pass
        finally:
            loop.close()
    except Exception:
        pass
    _aclient_cache.clear()


atexit.register(_close_clients)


def gpt_chat(
    model: str,
    messages: List[LLM_Message],
    max_tokens: int = 8192,
    temperature: float = 0.0,
    num_comps=1,
    return_cost=False,
) -> Union[List[str], str]:
    if messages[0].content == '$skip$':
        return ''

    if model == "lmstudio":
        client = _get_sclient(base_url=LM_STUDIO_URL)
    else:
        api_key = random.sample(OPENAI_API_KEYS, 1)[0]
        client = _get_sclient(api_key=api_key)

    formated_messages = [asdict(message) for message in messages]
    response = client.chat.completions.create(model=model,
    messages=formated_messages,
    max_tokens=max_tokens,
    temperature=temperature,
    top_p=1,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    n=num_comps)
    
    if num_comps == 1:
        cost_count(response, model)
        return response.choices[0].message.content

    cost_count(response, model)

    return [choice.message.content for choice in response.choices]


@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(10))
async def gpt_achat(
    model: str,
    messages: List[LLM_Message],
    max_tokens: int = 8192,
    temperature: float = 0.0,
    num_comps=1,
    return_cost=False,
) -> Union[List[str], str]:
    if messages[0].content == '$skip$':
        return '' 

    if model == "lmstudio":
        aclient = _get_aclient(base_url=LM_STUDIO_URL)
    else:
        api_key = random.sample(OPENAI_API_KEYS, 1)[0]
        aclient = _get_aclient(api_key=api_key)

    formated_messages = [asdict(message) for message in messages]
    try:
        async with async_timeout.timeout(1000):
            response = await aclient.chat.completions.create(model=model,
            messages=formated_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=1,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            n=num_comps)
    except asyncio.TimeoutError:
        print('Timeout')
        raise TimeoutError("GPT Timeout")
    if num_comps == 1:
        cost_count(response, model)
        return response.choices[0].message.content
    
    cost_count(response, model)

    return [choice.message.content for choice in response.choices]


@LLMRegistry.register('GPTChat')
class GPTChat(LLM):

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

        return await gpt_achat(self.model_name,
                               messages,
                               max_tokens,
                               temperature,
                               num_comps)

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

        return gpt_chat(self.model_name,
                        messages, 
                        max_tokens,
                        temperature,
                        num_comps)
