import asyncio
import base64
import httpx
import inspect
import io
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from openai import AsyncOpenAI, BadRequestError, RateLimitError
from telethon import TelegramClient, events


MAX_OUTPUT_LENGTH: Final[int] = 4096
MAX_SEARCH_REPLY_LENGTH: Final[int] = 900
SEARCH_OUTPUT_TOKENS: Final[int] = 420
SEARCH_RETRY_OUTPUT_TOKENS: Final[int] = 700
PROCESSING_ICONS: Final[tuple[str, ...]] = (
    "...",
    ":::",
)
PROCESSING_TEXT: Final[str] = "processing..."

MAX_PROCESSING_DOTS: Final[int] = 10
TEXT_COMMAND_PREFIX: Final[str] = "!"
CONTEXT_TEXT_COMMAND_PREFIX: Final[str] = "!!"
ANALYSIS_COMMAND_PREFIX: Final[str] = "()"
IMAGE_COMMAND_PREFIX: Final[str] = "$"
SEARCH_COMMAND_PREFIX: Final[str] = "?"
TEXT_PROCESSING_TEXT: Final[str] = "редачу твой текст"
CONTEXT_TEXT_PROCESSING_TEXT: Final[str] = "смотрю контекст последних сообщений"
ANALYSIS_PROCESSING_TEXT: Final[str] = "изучаю наши последние диалоги, чтобы понять о чем была речь"
IMAGE_PROCESSING_TEXT: Final[str] = "подготавливаю картинку"
SEARCH_PROCESSING_TEXT: Final[str] = "ищу ответ"
DEFAULT_COMMON_PROMPT_FILE: Final[str] = "default.txt"
DEFAULT_CONTEXTUAL_TEXT_PROMPT_FILE: Final[str] = "context_reply.txt"
DEFAULT_DIALOG_ANALYSIS_PROMPT_FILE: Final[str] = "dialog_analysis.txt"
DEFAULT_IMAGE_PROMPT_FILE: Final[str] = "image_default.txt"
DEFAULT_TEXT_INPUT_TEMPLATE_FILE: Final[str] = "text_input_template.txt"
DEFAULT_IMAGE_SAFETY_PROMPT_FILE: Final[str] = "image_safety_rewrite.txt"
DEFAULT_SEARCH_PROMPT_FILE: Final[str] = "search_default.txt"
DEFAULT_SEARCH_INPUT_TEMPLATE_FILE: Final[str] = "search_input_template.txt"
PROMPTS_ROOT: Final[Path] = Path("prompts")
COMMON_PROMPTS_DIR: Final[Path] = PROMPTS_ROOT / "common"
CHAT_PROMPTS_DIR: Final[Path] = PROMPTS_ROOT / "chats"
LOGS_DIR: Final[Path] = Path("logs")


@dataclass(frozen=True)
class AppConfig:
    log_level: str
    session_name: str
    openai_timeout: float | None
    openai_model: str
    openai_image_model: str
    openai_search_model: str
    max_concurrent_openai_requests: int
    log_file_path: Path
    private_only: bool
    skip_commands: bool
    min_text_length: int
    context_limit: int
    animation_interval: float
    common_prompt: str
    contextual_text_prompt: str
    dialog_analysis_prompt: str
    image_prompt_template: str
    text_input_template: str
    image_safety_prompt: str
    search_prompt: str
    search_input_template: str
    chat_prompt_ids: set[int]
    chat_prompts: dict[int, str]


def load_dotenv_file(path: str = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        os.environ.setdefault(key, value)


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Environment variable {name} is required")
    return value


def parse_optional_timeout() -> float | None:
    raw_value = os.getenv("OPENAI_TIMEOUT_SECONDS", "").strip()
    if not raw_value or raw_value == "0":
        return None
    return float(raw_value)


def parse_int_env(name: str, default: int, minimum: int | None = None) -> int:
    raw_value = os.getenv(name, str(default)).strip()
    try:
        value = int(raw_value)
    except ValueError:
        logging.warning("Invalid integer for %s=%r, using default %s", name, raw_value, default)
        value = default

    if minimum is not None:
        value = max(minimum, value)
    return value


def parse_float_env(name: str, default: float, minimum: float | None = None) -> float:
    raw_value = os.getenv(name, str(default)).strip()
    try:
        value = float(raw_value)
    except ValueError:
        logging.warning("Invalid float for %s=%r, using default %s", name, raw_value, default)
        value = default

    if minimum is not None:
        value = max(minimum, value)
    return value


def parse_chat_prompt_ids(raw_value: str) -> set[int]:
    chat_ids: set[int] = set()
    if not raw_value.strip():
        return chat_ids

    for entry in raw_value.split(","):
        chat_id_raw = entry.strip()
        if not chat_id_raw:
            continue

        try:
            chat_id = int(chat_id_raw)
        except ValueError:
            logging.warning("Skipping invalid chat id in TG_ASSIST_CHAT_PROMPT_IDS: %r", chat_id_raw)
            continue

        chat_ids.add(chat_id)

    return chat_ids


def ensure_prompt_directories() -> None:
    COMMON_PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    CHAT_PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def read_prompt_file(path: Path, fallback: str | None = None) -> str:
    if path.exists():
        prompt_text = path.read_text(encoding="utf-8").strip()
        if prompt_text:
            return prompt_text
        if fallback is None:
            raise RuntimeError(f"Prompt file is empty: {path}")
        logging.warning("Prompt file %s is empty", path)
    elif fallback is None:
        raise RuntimeError(f"Prompt file does not exist: {path}")

    if fallback is not None:
        return fallback

    raise RuntimeError(f"Unable to load prompt file: {path}")


def load_common_prompt() -> str:
    prompt_file = os.getenv("TG_ASSIST_COMMON_PROMPT_FILE", DEFAULT_COMMON_PROMPT_FILE).strip()
    prompt_path = COMMON_PROMPTS_DIR / prompt_file
    return read_prompt_file(prompt_path)


def load_contextual_text_prompt(common_prompt: str) -> str:
    prompt_file = os.getenv(
        "TG_ASSIST_CONTEXTUAL_TEXT_PROMPT_FILE",
        DEFAULT_CONTEXTUAL_TEXT_PROMPT_FILE,
    ).strip()
    prompt_path = COMMON_PROMPTS_DIR / prompt_file
    return read_prompt_file(prompt_path, fallback=common_prompt)


def load_dialog_analysis_prompt() -> str:
    prompt_file = os.getenv(
        "TG_ASSIST_DIALOG_ANALYSIS_PROMPT_FILE",
        DEFAULT_DIALOG_ANALYSIS_PROMPT_FILE,
    ).strip()
    prompt_path = COMMON_PROMPTS_DIR / prompt_file
    return read_prompt_file(prompt_path)


def load_image_prompt_template() -> str:
    prompt_file = os.getenv("TG_ASSIST_IMAGE_PROMPT_FILE", DEFAULT_IMAGE_PROMPT_FILE).strip()
    prompt_path = COMMON_PROMPTS_DIR / prompt_file
    return read_prompt_file(prompt_path)


def load_text_input_template() -> str:
    prompt_file = os.getenv(
        "TG_ASSIST_TEXT_INPUT_TEMPLATE_FILE",
        DEFAULT_TEXT_INPUT_TEMPLATE_FILE,
    ).strip()
    prompt_path = COMMON_PROMPTS_DIR / prompt_file
    return read_prompt_file(prompt_path)


def load_image_safety_prompt() -> str:
    prompt_file = os.getenv(
        "TG_ASSIST_IMAGE_SAFETY_PROMPT_FILE",
        DEFAULT_IMAGE_SAFETY_PROMPT_FILE,
    ).strip()
    prompt_path = COMMON_PROMPTS_DIR / prompt_file
    return read_prompt_file(prompt_path)


def load_search_prompt() -> str:
    prompt_file = os.getenv(
        "TG_ASSIST_SEARCH_PROMPT_FILE",
        DEFAULT_SEARCH_PROMPT_FILE,
    ).strip()
    prompt_path = COMMON_PROMPTS_DIR / prompt_file
    return read_prompt_file(prompt_path)


def load_search_input_template() -> str:
    prompt_file = os.getenv(
        "TG_ASSIST_SEARCH_INPUT_TEMPLATE_FILE",
        DEFAULT_SEARCH_INPUT_TEMPLATE_FILE,
    ).strip()
    prompt_path = COMMON_PROMPTS_DIR / prompt_file
    return read_prompt_file(prompt_path)


def load_chat_prompt(chat_id: int, chat_prompt_ids: set[int], common_prompt: str) -> str:
    if chat_id not in chat_prompt_ids:
        return common_prompt

    prompt_path = CHAT_PROMPTS_DIR / f"{chat_id}.txt"
    return read_prompt_file(prompt_path, fallback=common_prompt)


def load_chat_prompts(chat_prompt_ids: set[int], common_prompt: str) -> dict[int, str]:
    return {
        chat_id: load_chat_prompt(chat_id, chat_prompt_ids, common_prompt)
        for chat_id in chat_prompt_ids
    }


def build_app_config() -> AppConfig:
    common_prompt = load_common_prompt()
    chat_prompt_ids = parse_chat_prompt_ids(os.getenv("TG_ASSIST_CHAT_PROMPT_IDS", ""))
    log_file_name = os.getenv("TG_ASSIST_LOG_FILE", "app.log").strip() or "app.log"
    return AppConfig(
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        session_name=os.getenv("TG_SESSION_NAME", "my_tg_assistant"),
        openai_timeout=parse_optional_timeout(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-5"),
        openai_image_model=os.getenv("OPENAI_IMAGE_MODEL", "dall-e-3"),
        openai_search_model=os.getenv("OPENAI_SEARCH_MODEL", "gpt-5-search-api"),
        max_concurrent_openai_requests=parse_int_env(
            "TG_ASSIST_MAX_CONCURRENT_OPENAI_REQUESTS",
            2,
            minimum=1,
        ),
        log_file_path=LOGS_DIR / log_file_name,
        private_only=os.getenv("TG_ASSIST_PRIVATE_ONLY", "0") == "1",
        skip_commands=os.getenv("TG_ASSIST_SKIP_COMMANDS", "1") == "1",
        min_text_length=parse_int_env("TG_ASSIST_MIN_TEXT_LENGTH", 3, minimum=0),
        context_limit=parse_int_env("TG_ASSIST_CONTEXT_LIMIT", 3, minimum=0),
        animation_interval=parse_float_env("TG_ASSIST_ANIMATION_INTERVAL", 1.0, minimum=0.2),
        common_prompt=common_prompt,
        contextual_text_prompt=load_contextual_text_prompt(common_prompt),
        dialog_analysis_prompt=load_dialog_analysis_prompt(),
        image_prompt_template=load_image_prompt_template(),
        text_input_template=load_text_input_template(),
        image_safety_prompt=load_image_safety_prompt(),
        search_prompt=load_search_prompt(),
        search_input_template=load_search_input_template(),
        chat_prompt_ids=chat_prompt_ids,
        chat_prompts=load_chat_prompts(chat_prompt_ids, common_prompt),
    )


def setup_logging(config: AppConfig) -> None:
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(getattr(logging, config.log_level, logging.INFO))

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(config.log_file_path, encoding="utf-8")
    file_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)


def should_process(event: events.NewMessage.Event, config: AppConfig) -> bool:

    if not event.out:
        return False

    if config.private_only and not event.is_private and event.chat_id not in config.chat_prompt_ids:
        return False

    text = (event.raw_text or "").strip()
    if is_analysis_command(text):
        return True

    if is_context_text_command(text):
        return bool(extract_context_text_prompt(text))

    if is_text_command(text):
        return bool(extract_text_prompt(text))

    if is_image_command(text):
        return bool(extract_image_prompt(text))

    if is_search_command(text):
        return bool(extract_search_query(text))

    return False


async def collect_peer_context(
    tg_client: TelegramClient,
    event: events.NewMessage.Event,
    limit: int,
) -> list[str]:
    peer_messages: list[str] = []
    chat_id = event.chat_id
    if chat_id is None:
        return peer_messages

    history_scan_limit = max(limit * 3, 10)

    async for message in tg_client.iter_messages(chat_id, limit=history_scan_limit):
        if message.id == event.id:
            continue

        if not message.message or not message.message.strip():
            continue

        if message.out:
            continue

        peer_messages.append(message.message.strip())
        if len(peer_messages) >= limit:
            break

    peer_messages.reverse()
    return peer_messages


async def collect_dialog_context(
    tg_client: TelegramClient,
    event: events.NewMessage.Event,
    limit: int,
) -> list[str]:
    dialog_messages: list[str] = []
    chat_id = event.chat_id
    if chat_id is None:
        return dialog_messages

    history_scan_limit = max(limit * 3, 15)

    async for message in tg_client.iter_messages(chat_id, limit=history_scan_limit):
        if message.id == event.id:
            continue

        text = (message.message or "").strip()
        if not text:
            continue

        author = "Me" if message.out else "Other person"
        dialog_messages.append(f"{author}: {text}")
        if len(dialog_messages) >= limit:
            break

    dialog_messages.reverse()
    return dialog_messages


def build_model_input(input_template: str, peer_messages: list[str], draft_reply: str) -> str:
    if peer_messages:
        context_block = "\n".join(
            f"{index}. {message}" for index, message in enumerate(peer_messages, start=1)
        )
    else:
        context_block = "No recent messages from the other person were found."

    return input_template.format(
        peer_messages=context_block,
        draft_reply=draft_reply,
    )


def build_analysis_input(dialog_messages: list[str]) -> str:
    if dialog_messages:
        context_block = "\n".join(
            f"{index}. {message}" for index, message in enumerate(dialog_messages, start=1)
        )
    else:
        context_block = "No recent chat messages were found."

    return f"Last 10 chat messages:\n{context_block}"


def is_image_command(text: str) -> bool:
    return text.startswith(IMAGE_COMMAND_PREFIX)


def extract_image_prompt(text: str) -> str:
    return text[len(IMAGE_COMMAND_PREFIX) :].strip()


def is_text_command(text: str) -> bool:
    return text.startswith(TEXT_COMMAND_PREFIX) and not text.startswith(CONTEXT_TEXT_COMMAND_PREFIX)


def extract_text_prompt(text: str) -> str:
    return text[len(TEXT_COMMAND_PREFIX) :].strip()


def is_context_text_command(text: str) -> bool:
    return text.startswith(CONTEXT_TEXT_COMMAND_PREFIX)


def extract_context_text_prompt(text: str) -> str:
    return text[len(CONTEXT_TEXT_COMMAND_PREFIX) :].strip()


def is_analysis_command(text: str) -> bool:
    return text == ANALYSIS_COMMAND_PREFIX


def is_search_command(text: str) -> bool:
    return text.startswith(SEARCH_COMMAND_PREFIX)


def extract_search_query(text: str) -> str:
    return text[len(SEARCH_COMMAND_PREFIX) :].strip()


def build_image_prompt(prompt_template: str, user_prompt: str) -> str:
    return prompt_template.replace("{user_prompt}", user_prompt)


def build_search_input(input_template: str, query: str) -> str:
    return input_template.replace("{query}", query)


async def download_image_bytes(image_url: str, timeout: float | None) -> bytes:
    logging.info("Starting image download from OpenAI URL")
    started_at = time.perf_counter()
    async with httpx.AsyncClient(timeout=timeout) as http_client:
        response = await http_client.get(image_url)
        response.raise_for_status()
        image_bytes = response.content
    elapsed_seconds = time.perf_counter() - started_at
    logging.info("Image downloaded from URL in %.2f sec, size=%s bytes", elapsed_seconds, len(image_bytes))
    return image_bytes


def extract_openai_error_details(exc: BadRequestError) -> tuple[str | None, str | None, str]:
    error_code = getattr(exc, "code", None)
    error_type = None
    error_message = str(exc)

    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error_info = body.get("error", {})
        if isinstance(error_info, dict):
            error_code = error_info.get("code", error_code)
            error_type = error_info.get("type")
            error_message = error_info.get("message") or error_message

    response = getattr(exc, "response", None)
    if response is not None:
        try:
            response_json = response.json()
        except Exception:
            response_json = None
        if isinstance(response_json, dict):
            error_info = response_json.get("error", {})
            if isinstance(error_info, dict):
                error_code = error_info.get("code", error_code)
                error_type = error_info.get("type", error_type)
                error_message = error_info.get("message") or error_message

    return error_code, error_type, error_message


def extract_response_text(response: object) -> str:
    output_text = (getattr(response, "output_text", None) or "").strip()
    if output_text:
        return output_text

    chunks: list[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text_value = getattr(content, "text", None)
            if text_value:
                chunks.append(text_value)

    return "\n".join(part.strip() for part in chunks if part and part.strip()).strip()


def summarize_response_output(response: object) -> str:
    parts: list[str] = []
    for item in getattr(response, "output", []) or []:
        item_type = getattr(item, "type", "unknown")
        content = getattr(item, "content", None)
        content_types: list[str] = []
        if content:
            for content_item in content:
                content_types.append(getattr(content_item, "type", "unknown"))
        parts.append(f"type={item_type}, content={content_types}")
    return "; ".join(parts) if parts else "no output items"


def normalize_search_response(text: str, max_length: int = MAX_SEARCH_REPLY_LENGTH) -> str:
    cleaned = re.sub(r"https?://\S+|www\.\S+", "", text).strip()
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    if len(cleaned) <= max_length:
        return cleaned

    truncated = cleaned[: max_length - 1].rstrip()
    sentence_end = max(truncated.rfind("."), truncated.rfind("!"), truncated.rfind("?"))
    if sentence_end >= max_length // 2:
        truncated = truncated[: sentence_end + 1].rstrip()
    else:
        word_end = truncated.rfind(" ")
        if word_end >= max_length // 2:
            truncated = truncated[:word_end].rstrip()

    return f"{truncated}..."


def extract_retry_after_seconds(error_message: str, default_seconds: float = 3.0) -> float:
    match = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)s", error_message, re.IGNORECASE)
    if not match:
        return default_seconds
    return max(0.5, min(float(match.group(1)), 10.0))


async def rewrite_image_prompt_for_safety(
    client: AsyncOpenAI,
    config: AppConfig,
    original_prompt: str,
    policy_message: str,
) -> str:
    logging.info("Trying to rewrite image prompt safely after policy block")
    response = await client.responses.create(
        model=config.openai_model,
        reasoning={"effort": "low"},
        instructions=config.image_safety_prompt,
        input=(
            f"Original user image request:\n{original_prompt}\n\n"
            f"OpenAI policy message:\n{policy_message}"
        ),
        timeout=config.openai_timeout,
    )
    rewritten_prompt = extract_response_text(response)
    logging.info("Safe image prompt prepared, length=%s", len(rewritten_prompt))
    logging.info("Safe image prompt: %s", rewritten_prompt)
    return rewritten_prompt


async def improve_text(
    client: AsyncOpenAI,
    config: AppConfig,
    prompt_text: str,
    peer_messages: list[str],
    text: str,
) -> str:
    response = await client.responses.create(
        model=config.openai_model,
        reasoning={"effort": "low"},
        instructions=prompt_text,
        input=build_model_input(config.text_input_template, peer_messages, text),
        timeout=config.openai_timeout,
    )
    return extract_response_text(response)


async def analyze_dialog(
    client: AsyncOpenAI,
    config: AppConfig,
    dialog_messages: list[str],
) -> str:
    response = await client.responses.create(
        model=config.openai_model,
        reasoning={"effort": "low"},
        instructions=config.dialog_analysis_prompt,
        input=build_analysis_input(dialog_messages),
        timeout=config.openai_timeout,
    )
    return extract_response_text(response)


async def request_search_response(
    client: AsyncOpenAI,
    config: AppConfig,
    query: str,
    max_output_tokens: int,
) -> object:
    return await client.responses.create(
        model=config.openai_search_model,
        instructions=config.search_prompt,
        input=build_search_input(config.search_input_template, query),
        reasoning={"effort": "low"},
        tools=[{"type": "web_search"}],
        include=["web_search_call.action.sources"],
        max_output_tokens=max_output_tokens,
        timeout=config.openai_timeout,
    )


def extract_chat_completion_text(response: object) -> str:
    choices = cast(list[Any] | None, getattr(response, "choices", None))
    if not choices:
        return ""

    message = getattr(choices[0], "message", None)
    if message is None:
        return ""

    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text_value = item.get("text")
                if text_value:
                    parts.append(str(text_value).strip())
            else:
                text_value = getattr(item, "text", None)
                if text_value:
                    parts.append(str(text_value).strip())
        return "\n".join(part for part in parts if part).strip()

    return ""


async def search_with_web(client: AsyncOpenAI, config: AppConfig, query: str) -> str:
    logging.info(
        "Requesting web-search answer via OpenAI: model=%s, query_length=%s",
        config.openai_search_model,
        len(query),
    )
    started_at = time.perf_counter()
    response = await request_search_response(
        client,
        config,
        query,
        SEARCH_OUTPUT_TOKENS,
    )
    elapsed_seconds = time.perf_counter() - started_at
    logging.info("OpenAI returned a web-search answer in %.2f sec", elapsed_seconds)
    final_text = normalize_search_response(extract_response_text(response))
    logging.info("Final web-search answer length: %s", len(final_text))
    if not final_text:
        logging.warning("Empty web-search response structure: %s", summarize_response_output(response))
    return final_text


async def search_with_web_resilient(client: AsyncOpenAI, config: AppConfig, query: str) -> str:
    logging.info(
        "Requesting resilient web-search answer via OpenAI: model=%s, query_length=%s",
        config.openai_search_model,
        len(query),
    )
    started_at = time.perf_counter()
    response = await request_search_response(client, config, query, SEARCH_OUTPUT_TOKENS)
    elapsed_seconds = time.perf_counter() - started_at
    logging.info("OpenAI returned a web-search answer in %.2f sec", elapsed_seconds)

    final_text = normalize_search_response(extract_response_text(response))
    if not final_text:
        logging.warning("Empty web-search response structure: %s", summarize_response_output(response))
        logging.info("Retrying web-search with a higher output token limit")
        retry_started_at = time.perf_counter()
        response = await request_search_response(client, config, query, SEARCH_RETRY_OUTPUT_TOKENS)
        retry_elapsed_seconds = time.perf_counter() - retry_started_at
        logging.info("Retry web-search answer returned in %.2f sec", retry_elapsed_seconds)
        final_text = normalize_search_response(extract_response_text(response))
        if not final_text:
            logging.warning("Retry web-search response is still empty: %s", summarize_response_output(response))

    logging.info("Final web-search answer length: %s", len(final_text))
    return final_text


async def search_with_search_model(client: AsyncOpenAI, config: AppConfig, query: str) -> str:
    logging.info(
        "Requesting short web-search answer via chat.completions: model=%s, query_length=%s",
        config.openai_search_model,
        len(query),
    )
    request_kwargs = {
        "model": config.openai_search_model,
        "messages": [
            {"role": "system", "content": config.search_prompt},
            {"role": "user", "content": build_search_input(config.search_input_template, query)},
        ],
        "web_search_options": {},
        "max_completion_tokens": 100,
        "timeout": config.openai_timeout,
    }

    try:
        started_at = time.perf_counter()
        response = await client.chat.completions.create(**request_kwargs)
        elapsed_seconds = time.perf_counter() - started_at
        logging.info("Chat completion with web search finished in %.2f sec.", elapsed_seconds)
    except RateLimitError as exc:
        retry_after_seconds = extract_retry_after_seconds(str(exc))
        logging.warning(
            "Search model rate limited, waiting %.2f sec before one retry",
            retry_after_seconds,
        )
        await asyncio.sleep(retry_after_seconds)
        try:
            started_at = time.perf_counter()
            response = await client.chat.completions.create(**request_kwargs)
            elapsed_seconds = time.perf_counter() - started_at
            logging.info("Retry after rate limit finished in %.2f sec.", elapsed_seconds)
        except RateLimitError:
            logging.warning("Search model is still rate limited after retry")
            return "Search is overloaded right now. Try again in a few seconds."

    final_text = normalize_search_response(extract_chat_completion_text(response))
    logging.info("Final web-search answer length: %s", len(final_text))
    if not final_text:
        logging.warning("Search chat completion returned empty text")
        return "Could not assemble a short answer from search. Try rephrasing the query."
    return final_text


async def generate_image(client: AsyncOpenAI, config: AppConfig, prompt: str) -> bytes:
    logging.info(
        "Requesting image generation via OpenAI: model=%s, prompt_length=%s",
        config.openai_image_model,
        len(prompt),
    )
    started_at = time.perf_counter()
    full_prompt = build_image_prompt(config.image_prompt_template, prompt)

    try:
        response = await client.images.generate(
            model=config.openai_image_model,
            prompt=full_prompt,
            n=1,
            style="natural",
            size="1024x1024",
            quality="standard",
            response_format="url",
            timeout=config.openai_timeout,
        )
    except BadRequestError as exc:
        error_code, error_type, error_message = extract_openai_error_details(exc)
        logging.warning("Parsed OpenAI error: type=%s, code=%s, message=%s", error_type, error_code, error_message)

        if error_code == "content_policy_violation":
            logging.warning(
                "OpenAI blocked image generation by policy: type=%s, code=%s, message=%s",
                error_type,
                error_code,
                error_message,
            )
            safer_prompt = await rewrite_image_prompt_for_safety(
                client,
                config,
                prompt,
                error_message,
            )
            if not safer_prompt:
                raise RuntimeError("Image generation request was blocked by OpenAI policy") from exc

            logging.info("Retrying image generation with a safely rewritten prompt")
            return await generate_image_with_resolved_prompt(client, config, safer_prompt)

        raise
    return await parse_generated_image_response(response, started_at, config.openai_timeout)


async def parse_generated_image_response(
    response: object,
    started_at: float,
    timeout: float | None,
) -> bytes:
    logging.info("OpenAI returned an image-generation response, parsing it now")

    response_data = cast(list[Any] | None, getattr(response, "data", None))
    has_data = bool(response_data)
    logging.info("OpenAI response check: data_present=%s", has_data)

    if not response_data:
        raise RuntimeError("OpenAI did not return image data")
    elapsed_seconds = time.perf_counter() - started_at
    logging.info("OpenAI returned image data in %.2f sec", elapsed_seconds)
    image_data = response_data[0]
    image_base64 = getattr(image_data, "b64_json", None)
    image_url = getattr(image_data, "url", None)
    revised_prompt = getattr(image_data, "revised_prompt", None)

    if revised_prompt:
        logging.info("OpenAI revised prompt: %s", revised_prompt)

    if image_base64:
        logging.info("OpenAI response contains b64_json, base64 length=%s", len(image_base64))
        logging.info("Starting base64 decode for image")
        image_bytes = base64.b64decode(image_base64)
        logging.info("Base64 decode completed, image size=%s bytes", len(image_bytes))
        return image_bytes

    if image_url:
        logging.info("OpenAI response contains an image URL")
        return await download_image_bytes(image_url, timeout)

    raise RuntimeError("OpenAI did not return b64_json or url for image data")


async def generate_image_with_resolved_prompt(
    client: AsyncOpenAI,
    config: AppConfig,
    resolved_prompt: str,
) -> bytes:
    started_at = time.perf_counter()
    full_prompt = build_image_prompt(config.image_prompt_template, resolved_prompt)
    try:
        response = await client.images.generate(
            model=config.openai_image_model,
            prompt=full_prompt,
            n=1,
            style="natural",
            size="1024x1024",
            quality="standard",
            response_format="url",
            timeout=config.openai_timeout,
        )
    except BadRequestError as exc:
        error_code, error_type, error_message = extract_openai_error_details(exc)
        logging.warning("Retry image generation was also rejected: type=%s, code=%s, message=%s", error_type, error_code, error_message)
        if error_code == "content_policy_violation":
            raise RuntimeError("Even the safely rewritten image request was blocked by OpenAI policy") from exc
        raise
    return await parse_generated_image_response(response, started_at, config.openai_timeout)


def get_chat_prompt(chat_id: int, config: AppConfig) -> str:
    return config.chat_prompts.get(chat_id, config.common_prompt)


async def stop_animation(
    stop_event: asyncio.Event,
    animation_task: asyncio.Task | None,
) -> None:
    stop_event.set()
    if animation_task:
        await asyncio.gather(animation_task, return_exceptions=True)


async def restore_original_text(
    event: events.NewMessage.Event,
    original_text: str,
    log_message: str,
) -> None:
    try:
        await event.edit(original_text)
    except Exception as restore_exc:
        logging.warning(log_message, event.id, restore_exc)


async def send_generated_image(
    tg_client: TelegramClient,
    event: events.NewMessage.Event,
    image_bytes: bytes,
) -> None:
    logging.info("Preparing image for Telegram upload")
    image_file = io.BytesIO(image_bytes)
    image_file.name = "generated.png"
    logging.info(
        "Sending image to Telegram: chat_id=%s, reply_to=%s, bytes=%s",
        event.chat_id,
        event.reply_to_msg_id,
        len(image_bytes),
    )
    started_at = time.perf_counter()
    logging.info("Calling tg_client.send_file")
    await tg_client.send_file(event.chat_id, image_file, reply_to=event.reply_to_msg_id)
    elapsed_seconds = time.perf_counter() - started_at
    logging.info(
        "Telegram confirmed image upload to chat_id=%s in %.2f sec",
        event.chat_id,
        elapsed_seconds,
    )


def build_processing_text(
    status_text: str = PROCESSING_TEXT,
    dot_count: int = 0,
    icon_index: int = 0,
) -> str:
    dots = "." * max(0, min(dot_count, MAX_PROCESSING_DOTS))
    icon = PROCESSING_ICONS[icon_index % len(PROCESSING_ICONS)]
    return f"{icon} {status_text}{dots}"


async def animate_processing_status(
    event: events.NewMessage.Event,
    stop_event: asyncio.Event,
    interval_seconds: float,
    status_text: str,
) -> None:
    index = 0

    while not stop_event.is_set():
        await asyncio.sleep(interval_seconds)
        if stop_event.is_set():
            break

        try:
            dot_count = (index % MAX_PROCESSING_DOTS) + 1
            await event.edit(
                build_processing_text(
                    status_text=status_text,
                    dot_count=dot_count,
                    icon_index=index,
                )
            )
            index += 1
        except Exception:
            break


async def main() -> None:
    load_dotenv_file()
    ensure_prompt_directories()
    config = build_app_config()
    setup_logging(config)

    api_id = int(require_env("TG_API_ID"))
    api_hash = require_env("TG_API_HASH")
    require_env("OPENAI_API_KEY")

    openai_client = AsyncOpenAI(timeout=config.openai_timeout)
    openai_semaphore = asyncio.Semaphore(config.max_concurrent_openai_requests)
    tg_client = TelegramClient(config.session_name, api_id, api_hash)

    @tg_client.on(events.NewMessage(outgoing=True))
    async def outgoing_handler(event: events.NewMessage.Event) -> None:
        if not should_process(event, config):
            return

        original_text = event.raw_text.strip()
        is_analysis_request = is_analysis_command(original_text)
        is_context_text_request = is_context_text_command(original_text)
        is_text_request = is_text_command(original_text)
        is_image_request = is_image_command(original_text)
        is_search_request = is_search_command(original_text)
        context_text_prompt = extract_context_text_prompt(original_text) if is_context_text_request else ""
        text_prompt = extract_text_prompt(original_text) if is_text_request else ""
        image_prompt = extract_image_prompt(original_text) if is_image_request else ""
        search_query = extract_search_query(original_text) if is_search_request else ""
        status_text = (
            ANALYSIS_PROCESSING_TEXT
            if is_analysis_request
            else CONTEXT_TEXT_PROCESSING_TEXT
            if is_context_text_request
            else TEXT_PROCESSING_TEXT
            if is_text_request
            else IMAGE_PROCESSING_TEXT
            if is_image_request
            else SEARCH_PROCESSING_TEXT
            if is_search_request
            else PROCESSING_TEXT
        )
        if is_context_text_request and not context_text_prompt:
            logging.info("Context text command in message %s ignored because prompt is empty", event.id)
            return
        if is_text_request and not text_prompt:
            logging.info("Text command in message %s ignored because prompt is empty", event.id)
            return
        if is_image_request and not image_prompt:
            logging.info("Image command in message %s ignored because prompt is empty", event.id)
            return
        if is_search_request and not search_query:
            logging.info("Search command in message %s ignored because query is empty", event.id)
            return

        processing_text = build_processing_text(status_text=status_text)
        animation_stop = asyncio.Event()
        animation_task: asyncio.Task | None = None

        try:
            if processing_text != original_text and len(processing_text) <= MAX_OUTPUT_LENGTH:
                await event.edit(processing_text)
                logging.info("Message %s switched to processing placeholder", event.id)
                animation_task = asyncio.create_task(
                    animate_processing_status(
                        event,
                        animation_stop,
                        config.animation_interval,
                        status_text,
                    )
                )
        except Exception as exc:
            logging.warning("Failed to set processing placeholder for message %s: %s", event.id, exc)

        try:
            async with openai_semaphore:
                if is_image_request:
                    logging.info(
                        "Starting image generation for message %s in chat %s",
                        event.id,
                        event.chat_id,
                    )
                    image_bytes = await generate_image(openai_client, config, image_prompt)
                elif is_search_request:
                    logging.info(
                        "Starting web search for message %s in chat %s",
                        event.id,
                        event.chat_id,
                    )
                    improved_text = await search_with_search_model(openai_client, config, search_query)
                elif is_analysis_request:
                    dialog_messages = await collect_dialog_context(tg_client, event, 10)
                    logging.info(
                        "Processing dialog analysis for outgoing message %s in chat %s with %s dialog messages",
                        event.id,
                        event.chat_id,
                        len(dialog_messages),
                    )
                    improved_text = await analyze_dialog(
                        openai_client,
                        config,
                        dialog_messages,
                    )
                elif is_context_text_request:
                    peer_messages = await collect_peer_context(tg_client, event, 3)
                    logging.info(
                        "Processing contextual outgoing message %s in chat %s with %s peer context messages",
                        event.id,
                        event.chat_id,
                        len(peer_messages),
                    )
                    improved_text = await improve_text(
                        openai_client,
                        config,
                        config.contextual_text_prompt,
                        peer_messages,
                        context_text_prompt,
                    )
                elif is_text_request:
                    logging.info(
                        "Processing plain outgoing message %s in chat %s without peer context",
                        event.id,
                        event.chat_id,
                    )
                    improved_text = await improve_text(
                        openai_client,
                        config,
                        get_chat_prompt(event.chat_id, config),
                        [],
                        text_prompt,
                    )
        except Exception as exc:
            logging.exception("OpenAI processing error for message %s: %s", event.id, exc)
            await stop_animation(animation_stop, animation_task)
            await restore_original_text(
                event,
                original_text,
                "Failed to restore original text for message %s after OpenAI error: %s",
            )
            return

        await stop_animation(animation_stop, animation_task)

        if is_image_request:
            try:
                await send_generated_image(tg_client, event, image_bytes)
                await event.delete()
                logging.info("Image sent successfully for message %s", event.id)
            except Exception as exc:
                logging.warning("Failed to send image for message %s: %s", event.id, exc)
                await restore_original_text(
                    event,
                    original_text,
                    "Failed to restore original image command for message %s: %s",
                )
            return

        if not improved_text or improved_text == original_text:
            logging.info("Message %s left unchanged by model", event.id)
            await restore_original_text(
                event,
                original_text,
                "Failed to restore original text for unchanged message %s: %s",
            )
            return

        if len(improved_text) > MAX_OUTPUT_LENGTH:
            logging.warning(
                "Improved text is too long for Telegram edit (%s chars), leaving original",
                len(improved_text),
            )
            await restore_original_text(
                event,
                original_text,
                "Failed to restore original text for oversized message %s: %s",
            )
            return

        try:
            await event.edit(improved_text)
            logging.info("Message %s updated after OpenAI processing", event.id)
        except Exception as exc:
            logging.warning("Failed to edit message %s: %s", event.id, exc)
            await restore_original_text(
                event,
                original_text,
                "Failed to restore original text after edit error for message %s: %s",
            )

    start_result = tg_client.start()
    if inspect.isawaitable(start_result):
        await cast(Any, start_result)
    logging.info("Telegram assistant is running as a user session")
    await tg_client.run_until_disconnected()


if __name__ == "__main__":
    if "--window" in sys.argv:
        os.chdir(Path(__file__).resolve().parent)
        load_dotenv_file()
        LOGS_DIR.mkdir(exist_ok=True)
        logging.basicConfig(filename=LOGS_DIR / "window.log", level=logging.WARNING,
                            encoding="utf-8", format="%(asctime)s | %(levelname)s | %(message)s")
        try:
            from tg_window import run_window

            sys.exit(run_window(
                os.getenv("TG_SESSION_NAME", "my_tg_assistant"),
                int(require_env("TG_API_ID")), require_env("TG_API_HASH"),
            ))
        except Exception:
            logging.exception("Ошибка запуска окна")
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                None, f"Не удалось открыть окно. Подробности в {LOGS_DIR.resolve() / 'window.log'}",
                "Telegram Ассистент", 16,
            )
            sys.exit(1)

    while True:
        try:
            asyncio.run(main())
            break
        except KeyboardInterrupt:
            break
        except Exception:
            logging.exception("Fatal error in main loop, restarting in 5 seconds")
            time.sleep(5)
