"""Translation through machine-translation services and hosted LLMs."""

from __future__ import annotations

import base64
import html
import io
import json
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import httpx
from PIL import Image

logger = logging.getLogger(__name__)

MAX_IMAGE_DIMENSION = 2048
JPEG_QUALITY = 88
MAX_DEEPLX_REQUEST_UNITS = 1500

OPENROUTER_API_KEY = "OPENROUTER_API_KEY"
OPENAI_COMPATIBLE_API_KEY = "OPENAI_COMPATIBLE_API_KEY"
DEEPL_API_KEY = "DEEPL_API_KEY"
GOOGLE_CLOUD_API_KEY = "GOOGLE_CLOUD_TRANSLATION_API_KEY"
AZURE_API_KEY = "AZURE_TRANSLATOR_KEY"

GOOGLE_WEB_URL = "https://translate-pa.googleapis.com/v1/translateHtml"
GOOGLE_WEB_KEY = "AIzaSyATBXajvzQLTDHEQbcpq0Ihe0vWDHmO520"
GOOGLE_CLOUD_URL = "https://translation.googleapis.com/language/translate/v2"
MICROSOFT_EDGE_URL = "https://edge.microsoft.com/translate/translatetext"
AZURE_URL = "https://api.cognitive.microsofttranslator.com/translate"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


@dataclass(frozen=True, slots=True)
class LanguageInfo:
    tag: str
    name: str
    aliases: tuple[str, ...] = ()

    @property
    def primary(self) -> str:
        return self.tag.split("-", 1)[0]


LANGUAGES: tuple[LanguageInfo, ...] = (
    LanguageInfo("zh-CN", "Simplified Chinese", ("zh", "zh-Hans")),
    LanguageInfo("en-US", "English", ("en",)),
    LanguageInfo("fr-FR", "French", ("fr",)),
    LanguageInfo("pt-PT", "Portuguese", ("pt",)),
    LanguageInfo("pt-BR", "Brazilian Portuguese"),
    LanguageInfo("es-ES", "Spanish", ("es",)),
    LanguageInfo("ja-JP", "Japanese", ("ja",)),
    LanguageInfo("tr-TR", "Turkish", ("tr",)),
    LanguageInfo("ru-RU", "Russian", ("ru",)),
    LanguageInfo("ar-SA", "Arabic", ("ar",)),
    LanguageInfo("ko-KR", "Korean", ("ko",)),
    LanguageInfo("th-TH", "Thai", ("th",)),
    LanguageInfo("it-IT", "Italian", ("it",)),
    LanguageInfo("de-DE", "German", ("de",)),
    LanguageInfo("vi-VN", "Vietnamese", ("vi",)),
    LanguageInfo("ms-MY", "Malay", ("ms",)),
    LanguageInfo("id-ID", "Indonesian", ("id",)),
    LanguageInfo("fil-PH", "Filipino", ("fil", "tl")),
    LanguageInfo("hi-IN", "Hindi", ("hi",)),
    LanguageInfo("zh-TW", "Traditional Chinese", ("zh-Hant",)),
    LanguageInfo("pl-PL", "Polish", ("pl",)),
    LanguageInfo("cs-CZ", "Czech", ("cs",)),
    LanguageInfo("nl-NL", "Dutch", ("nl",)),
    LanguageInfo("km-KH", "Khmer", ("km",)),
    LanguageInfo("my-MM", "Burmese", ("my",)),
    LanguageInfo("fa-IR", "Persian", ("fa",)),
    LanguageInfo("gu-IN", "Gujarati", ("gu",)),
    LanguageInfo("ur-PK", "Urdu", ("ur",)),
    LanguageInfo("te-IN", "Telugu", ("te",)),
    LanguageInfo("mr-IN", "Marathi", ("mr",)),
    LanguageInfo("he-IL", "Hebrew", ("he",)),
    LanguageInfo("bn-BD", "Bengali", ("bn",)),
    LanguageInfo("bg-BG", "Bulgarian", ("bg",)),
    LanguageInfo("ta-IN", "Tamil", ("ta",)),
    LanguageInfo("uk-UA", "Ukrainian", ("uk",)),
    LanguageInfo("bo-CN", "Tibetan", ("bo",)),
    LanguageInfo("kk-KZ", "Kazakh", ("kk",)),
    LanguageInfo("mn-MN", "Mongolian", ("mn",)),
    LanguageInfo("ug-CN", "Uyghur", ("ug",)),
    LanguageInfo("yue-HK", "Cantonese", ("yue",)),
    LanguageInfo("be-BY", "Belarusian", ("be",)),
    LanguageInfo("hu-HU", "Hungarian", ("hu",)),
)

_LANG_LOOKUP: dict[str, LanguageInfo] = {
    key.lower(): lang for lang in LANGUAGES for key in (lang.tag, lang.name, *lang.aliases)
}
ENGLISH = _LANG_LOOKUP["en-us"]


def parse_language(value: str) -> LanguageInfo:
    found = _LANG_LOOKUP.get(value.strip().lower())
    if found is None:
        raise ValueError(f"Unknown language '{value}'")
    return found


class Provider(StrEnum):
    GOOGLE_WEB = "google-web"
    MICROSOFT_EDGE = "microsoft-edge"
    DEEPLX = "deeplx"
    DEEPL = "deepl"
    GOOGLE_CLOUD = "google-cloud"
    AZURE = "azure"
    OPENROUTER = "openrouter"
    OPENAI_COMPATIBLE = "openai-compatible"

    @property
    def display_name(self) -> str:
        return _PROVIDER_NAMES[self]

    @property
    def is_llm(self) -> bool:
        return self in (Provider.OPENROUTER, Provider.OPENAI_COMPATIBLE)


_PROVIDER_NAMES: dict[Provider, str] = {
    Provider.GOOGLE_WEB: "Google Translate (web)",
    Provider.MICROSOFT_EDGE: "Microsoft Translator (Edge)",
    Provider.DEEPLX: "DeepL (DeepLX)",
    Provider.DEEPL: "DeepL API",
    Provider.GOOGLE_CLOUD: "Google Cloud Translation",
    Provider.AZURE: "Azure AI Translator",
    Provider.OPENROUTER: "OpenRouter",
    Provider.OPENAI_COMPATIBLE: "OpenAI-compatible",
}


def parse_provider(value: str) -> Provider:
    try:
        return Provider(value.strip())
    except ValueError as exc:
        raise ValueError(f"Unknown translator '{value}'") from exc


def credential(name: str) -> str | None:
    return os.environ.get(name) or None


@dataclass(slots=True)
class ProvidersConfig:
    deeplx_base_url: str | None = None
    openai_compatible_base_url: str | None = None
    openai_compatible_model: str | None = None
    openrouter_model: str | None = None
    azure_region: str | None = None

    def model(self, provider: Provider) -> str | None:
        if provider == Provider.OPENROUTER:
            return self.openrouter_model or None
        if provider == Provider.OPENAI_COMPATIBLE:
            return self.openai_compatible_model or None
        return None

    def available(self, provider: Provider) -> bool:
        match provider:
            case Provider.GOOGLE_WEB | Provider.MICROSOFT_EDGE:
                return True
            case Provider.DEEPLX:
                return bool(self.deeplx_base_url)
            case Provider.OPENAI_COMPATIBLE:
                return bool(self.openai_compatible_base_url and self.openai_compatible_model)
            case Provider.DEEPL:
                return credential(DEEPL_API_KEY) is not None
            case Provider.GOOGLE_CLOUD:
                return credential(GOOGLE_CLOUD_API_KEY) is not None
            case Provider.AZURE:
                return credential(AZURE_API_KEY) is not None
            case Provider.OPENROUTER:
                return bool(credential(OPENROUTER_API_KEY) and self.openrouter_model)
        return False

    def available_providers(self) -> list[Provider]:
        return [p for p in Provider if self.available(p)]

    def validate(self, provider: Provider) -> None:
        if provider.is_llm and self.model(provider) is None:
            raise ValueError(f"{provider.value} has no model configured on this server")
        if not self.available(provider):
            raise ValueError(f"{provider.value} is not configured on this server")


@dataclass(slots=True)
class TranslationRequest:
    segments: list[str]
    target_language: LanguageInfo
    instructions: str | None = None
    image: Image.Image | None = None

    def prepare_image(self) -> None:
        if self.image is None:
            return
        w, h = self.image.size
        longest = max(w, h)
        if longest <= MAX_IMAGE_DIMENSION:
            return
        rw = max(1, (w * MAX_IMAGE_DIMENSION) // longest)
        rh = max(1, (h * MAX_IMAGE_DIMENSION) // longest)
        rgb = self.image if self.image.mode == "RGB" else self.image.convert("RGB")
        self.image = rgb.resize((rw, rh), Image.Resampling.LANCZOS)


@dataclass(frozen=True, slots=True)
class TranslationResult:
    engine: Provider
    translations: list[str]


class TranslatorError(RuntimeError):
    pass


_STROKE_CHARS = frozenset("|\\lI1/_-'`.,:;")


def is_ocr_stroke_noise(text: str) -> bool:
    """Return True for pure ASCII vertical-stroke OCR garbage (`l|I`, `|1l`, `|||`, `l/I`)."""
    chars = [ch for ch in text if not ch.isspace()]
    if len(chars) < 2 or not all(ch.isascii() and ch in _STROKE_CHARS for ch in chars):
        return False
    core = sum(ch in "|\\lI1/" for ch in chars)
    if any(ch in "|\\" for ch in chars):
        return core >= 2
    lower_l = chars.count("l")
    if lower_l == 0:
        return False
    if any(ch in "1/" for ch in chars):
        return True
    upper_i = chars.count("I")
    if upper_i == 0:
        return False
    l_before_i = chars.index("l") < len(chars) - 1 - chars[::-1].index("I")
    return l_before_i or upper_i > 1 or lower_l > 2


def segment_key(index: int, total: int) -> str:
    return f"{index:0{len(str(max(0, total - 1)))}d}"


_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


def _escape_ctrl(match: re.Match[str]) -> str:
    ch = match.group(0)
    return {"\n": r"\n", "\r": r"\r", "\t": r"\t"}.get(ch, f"\\u{{{ord(ch):04x}}}")


def snippet(text: str) -> str:
    trimmed = text.strip()
    visible = _CTRL_RE.sub(_escape_ctrl, trimmed[:2000])
    if len(trimmed) > 2000:
        return f"{visible}… ({len(trimmed.encode('utf-8'))} bytes total)"
    return visible


def output_schema(expected: int) -> dict[str, Any]:
    keys = [segment_key(i, expected) for i in range(expected)]
    return {
        "type": "object",
        "properties": {
            "translations": {
                "type": "object",
                "properties": {k: {"type": "string"} for k in keys},
                "required": keys,
                "additionalProperties": False,
            }
        },
        "required": ["translations"],
        "additionalProperties": False,
    }


def translation_system_prompt(request: TranslationRequest) -> str:
    target = request.target_language.name
    prompt = (
        "You are a professional manga translator.\n\n"
        "Translation requirements:\n"
        f"- Translate every numbered input segment from the detected source language into natural "
        f"{target}, keeping exact 1-to-1 alignment by key.\n"
        "- Preserve meaning, character voice, emotional tone, relationship nuance, "
        "emphasis, and sound effects.\n"
        "- Localize idioms and sound effects naturally while keeping wording concise "
        "enough for speech bubbles.\n"
        "- Adjacent segments may contain parts of one sentence split across bubble lobes. "
        "Translate each key's own fragment in place so every key maps strictly to its "
        "corresponding source segment; never combine two keys into one or shift subsequent "
        "translations earlier.\n"
        f"- Write every translated string only in {target}; do not include source text, "
        "notes, explanations, or alternatives.\n"
        "- Never preserve or repeat original-language text; translate names, terms, and "
        f"sound effects using natural {target} conventions.\n\n"
        "Output requirements:\n"
        "- Return only a compact JSON object whose `translations` object maps every input "
        "key to the translation of that exact key.\n"
        "- Never merge, split, omit, shift, or duplicate entries."
    )
    if request.image is not None:
        prompt += (
            "\n\nImage requirements:\n"
            "Use the attached original page image as visual context for speaker identity, "
            "tone, layout, and ambiguous OCR.\n"
            "Translate only the supplied segments; do not add text seen in the image "
            "that is absent from the input segments."
        )
    if request.instructions and request.instructions.strip():
        prompt += f"\n\nAdditional instructions:\n{request.instructions.strip()}"
    return prompt


def build_prompts(request: TranslationRequest) -> tuple[str, str]:
    total = len(request.segments)
    # Keep `source_language` and `context` fields in the canonical wire payload
    # so fine-tuned translation models receive the exact schema they were trained on.
    payload = {
        "source_language": None,
        "target_language": request.target_language.tag,
        "context": [],
        "segments": {segment_key(i, total): seg for i, seg in enumerate(request.segments)},
    }
    return translation_system_prompt(request), json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    )


def parse_translations(provider: str, text: str, source_segments: Sequence[str]) -> list[str]:
    total = len(source_segments)
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        raise TranslatorError(
            f"{provider} returned invalid translation JSON for {total} segments ({exc}); "
            f"response was: {snippet(text)}"
        ) from exc
    if not isinstance(parsed, dict) or set(parsed.keys()) != {"translations"}:
        raise TranslatorError(
            f"{provider} returned invalid translation JSON for {total} segments "
            f"(unexpected top-level keys); response was: {snippet(text)}"
        )
    mapping = parsed["translations"]
    if not isinstance(mapping, dict):
        raise TranslatorError(
            f"{provider} returned invalid translation JSON for {total} segments "
            f"(translations must be an object); response was: {snippet(text)}"
        )
    ordered: list[str] = []
    remaining = dict(mapping)
    for idx in range(total):
        key = segment_key(idx, total)
        if key not in remaining:
            raise TranslatorError(
                f"{provider} omitted translation key `{key}` for {total} segments; "
                f"response was: {snippet(text)}"
            )
        val = remaining.pop(key)
        if not isinstance(val, str):
            raise TranslatorError(
                f"{provider} returned invalid translation JSON for {total} segments "
                f"(expected a string for key `{key}`); response was: {snippet(text)}"
            )
        ordered.append(val)
    if remaining:
        raise TranslatorError(
            f"{provider} returned unexpected translation keys {sorted(remaining.keys())} "
            f"for {total} segments; response was: {snippet(text)}"
        )
    return ordered


def _image_data_url(image: Image.Image) -> str:
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x3000 <= cp <= 0x30FF
        or 0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0xFF00 <= cp <= 0xFFEF
        or cp in (0x2026, 0x2025)
    )


def machine_text(text: str) -> str:
    """Join vertical OCR line breaks without spaces between CJK characters."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    out: list[str] = []
    for line in lines:
        if out and not (_is_cjk(out[-1][-1]) and _is_cjk(line[0])):
            out.append(" ")
        out.append(line)
    return "".join(out)


def _google_lang(lang: LanguageInfo) -> str:
    return {
        "zh-CN": "zh-CN",
        "zh-TW": "zh-TW",
        "pt-PT": "pt-PT",
        "fil-PH": "tl",
        "he-IL": "iw",
    }.get(lang.tag, lang.primary)


def _ms_lang(provider: str, lang: LanguageInfo) -> str:
    if lang.tag == "be-BY":
        raise TranslatorError(f"{provider} does not support {lang.name}")
    return {"zh-CN": "zh-Hans", "zh-TW": "zh-Hant", "pt-PT": "pt-pt", "mn-MN": "mn-Cyrl"}.get(
        lang.tag, lang.primary
    )


_DEEPL_TARGETS: dict[str, str] = {
    "zh-CN": "ZH-HANS",
    "zh-TW": "ZH-HANT",
    "en-US": "EN-US",
    "fr-FR": "FR",
    "pt-PT": "PT-PT",
    "pt-BR": "PT-BR",
    "es-ES": "ES",
    "ja-JP": "JA",
    "tr-TR": "TR",
    "ru-RU": "RU",
    "ar-SA": "AR",
    "ko-KR": "KO",
    "th-TH": "TH",
    "it-IT": "IT",
    "de-DE": "DE",
    "vi-VN": "VI",
    "ms-MY": "MS",
    "id-ID": "ID",
    "hi-IN": "HI",
    "pl-PL": "PL",
    "cs-CZ": "CS",
    "nl-NL": "NL",
    "gu-IN": "GU",
    "ur-PK": "UR",
    "te-IN": "TE",
    "mr-IN": "MR",
    "he-IL": "HE",
    "bn-BD": "BN",
    "bg-BG": "BG",
    "ta-IN": "TA",
    "uk-UA": "UK",
    "kk-KZ": "KK",
    "be-BY": "BE",
    "hu-HU": "HU",
}
_DEEPLX_UNSUPPORTED = frozenset(
    {
        "th-TH",
        "ms-MY",
        "hi-IN",
        "gu-IN",
        "ur-PK",
        "te-IN",
        "mr-IN",
        "bn-BD",
        "ta-IN",
        "kk-KZ",
        "be-BY",
    }
)


def _deepl_lang(provider: str, lang: LanguageInfo) -> str:
    if provider == "deeplx" and lang.tag in _DEEPLX_UNSUPPORTED:
        raise TranslatorError(f"{provider} does not support {lang.name}")
    code = _DEEPL_TARGETS.get(lang.tag)
    if code is None:
        raise TranslatorError(f"{provider} does not support {lang.name}")
    return code


def deeplx_batches(texts: Sequence[str]) -> list[list[str]]:
    batches: list[list[str]] = []
    start = 0
    units = 0
    for idx, text in enumerate(texts):
        length = len(text.encode("utf-16-le")) // 2
        if idx > start and units + length > MAX_DEEPLX_REQUEST_UNITS:
            batches.append(list(texts[start:idx]))
            start = idx
            units = 0
        units += length
    if start < len(texts):
        batches.append(list(texts[start:]))
    return batches


def build_chat_body(
    *,
    is_openrouter: bool,
    model: str,
    request: TranslationRequest,
) -> dict[str, Any]:
    system, user = build_prompts(request)
    user_content: Any = (
        [
            {"type": "image_url", "image_url": {"url": _image_data_url(request.image)}},
            {"type": "text", "text": user},
        ]
        if request.image is not None
        else user
    )
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "manga_translation",
                "strict": True,
                "schema": output_schema(len(request.segments)),
            },
        },
    }
    if is_openrouter:
        body["provider"] = {"require_parameters": True}
    return body


def _extract_chat_translations(
    provider: str, data: dict[str, Any], segments: Sequence[str]
) -> list[str]:
    choices = data.get("choices") or []
    if not choices:
        raise TranslatorError(f"{provider} returned no choices")
    choice = choices[0]
    message = choice.get("message") or {}
    if refusal := message.get("refusal"):
        raise TranslatorError(f"{provider} refused the translation: {refusal}")
    if (reason := choice.get("finish_reason")) is not None:
        low = str(reason).lower()
        if low not in ("stop", "eos_token", "end_turn"):
            raise TranslatorError(f"{provider} did not complete the translation ({reason})")
    content = message.get("content")
    if content is None:
        raise TranslatorError(f"{provider} returned no message content")
    return parse_translations(provider, content, segments)


class Translator:
    """Async multi-provider translator with strict JSON-schema enforcement and failover."""

    def __init__(self, providers: ProvidersConfig, client: httpx.AsyncClient | None = None) -> None:
        self.providers = providers
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(connect=20.0, read=None, write=60.0, pool=60.0),
            headers={"User-Agent": "koharu/0.84.0"},
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def translate(
        self,
        engines: Sequence[Provider],
        request: TranslationRequest,
    ) -> TranslationResult:
        if not engines:
            raise TranslatorError("no translation engine selected")
        if not request.segments:
            return TranslationResult(engine=engines[0], translations=[])

        failures: list[str] = []
        for engine in engines:
            try:
                return await self._attempt(engine, request)
            except Exception as exc:
                logger.warning("translation engine %s failed: %s", engine.value, exc)
                failures.append(f"{engine.value}: {exc}")
        raise TranslatorError(f"every translation engine failed: {'; '.join(failures)}")

    async def _attempt(self, engine: Provider, request: TranslationRequest) -> TranslationResult:
        self.providers.validate(engine)
        if engine.is_llm:
            request.prepare_image()
        expected = len(request.segments)
        retried = False
        while True:
            translated = await self._call_remote(engine, request)
            if len(translated) != expected:
                raise TranslatorError(
                    f"{engine.value} returned {len(translated)} segments; expected {expected}"
                )
            blank_idx = next(
                (
                    i
                    for i, (src, dst) in enumerate(zip(request.segments, translated, strict=True))
                    if src.strip() and not dst.strip()
                ),
                None,
            )
            if blank_idx is None:
                return TranslationResult(engine=engine, translations=translated)
            if not retried and engine.is_llm:
                retried = True
                logger.warning(
                    "translation engine %s left segment %d blank; retrying page once",
                    engine.value,
                    blank_idx,
                )
                continue
            raise TranslatorError(
                f"{engine.value} returned a blank translation for segment at index {blank_idx}"
            )

    async def _send_json(self, provider: str, url: str, **kwargs: Any) -> Any:
        try:
            resp = await self._client.post(url, **kwargs)
        except httpx.HTTPError as exc:
            raise TranslatorError(f"{provider} request failed: {exc}") from exc
        if not resp.is_success:
            raise TranslatorError(
                f"{provider} API request failed with HTTP {resp.status_code}: {resp.text[:4096]}"
            )
        try:
            return resp.json()
        except ValueError as exc:
            raise TranslatorError(f"failed to decode {provider} response: {exc}") from exc

    async def _call_remote(self, provider: Provider, request: TranslationRequest) -> list[str]:
        texts = [machine_text(s) for s in request.segments]
        match provider:
            case Provider.GOOGLE_WEB:
                target = _google_lang(request.target_language)
                data = await self._send_json(
                    "google-web",
                    GOOGLE_WEB_URL,
                    headers={
                        "Content-Type": "application/json+protobuf",
                        "X-Goog-API-Key": GOOGLE_WEB_KEY,
                    },
                    content=json.dumps(
                        [[[html.escape(t, quote=False) for t in texts], "auto", target], "wt_lib"],
                        ensure_ascii=False,
                    ).encode("utf-8"),
                )
                if not isinstance(data, list) or not data or not isinstance(data[0], list):
                    raise TranslatorError("google-web returned no translations")
                if not all(isinstance(item, str) for item in data[0]):
                    raise TranslatorError("google-web returned a non-text translation")
                return [html.unescape(item) for item in data[0]]

            case Provider.GOOGLE_CLOUD:
                key = credential(GOOGLE_CLOUD_API_KEY)
                if not key:
                    raise TranslatorError(f"{GOOGLE_CLOUD_API_KEY} is required for google-cloud")
                data = await self._send_json(
                    "google-cloud",
                    GOOGLE_CLOUD_URL,
                    headers={"X-Goog-Api-Key": key},
                    json={
                        "q": texts,
                        "target": _google_lang(request.target_language),
                        "format": "text",
                    },
                )
                return [t["translatedText"] for t in data["data"]["translations"]]

            case Provider.MICROSOFT_EDGE | Provider.AZURE:
                target = _ms_lang(provider.value, request.target_language)
                if provider == Provider.MICROSOFT_EDGE:
                    data = await self._send_json(
                        "microsoft-edge",
                        MICROSOFT_EDGE_URL,
                        params={"from": "", "to": target, "isEnterpriseClient": "false"},
                        json=texts,
                    )
                else:
                    key = credential(AZURE_API_KEY)
                    if not key:
                        raise TranslatorError(f"{AZURE_API_KEY} is required for azure")
                    headers = {"Ocp-Apim-Subscription-Key": key}
                    if self.providers.azure_region:
                        headers["Ocp-Apim-Subscription-Region"] = self.providers.azure_region
                    data = await self._send_json(
                        "azure",
                        AZURE_URL,
                        params={"api-version": "3.0", "to": target},
                        headers=headers,
                        json=[{"Text": t} for t in texts],
                    )
                return [item["translations"][0]["text"] for item in data]

            case Provider.DEEPL | Provider.DEEPLX:
                target = _deepl_lang(provider.value, request.target_language)
                if provider == Provider.DEEPL:
                    key = credential(DEEPL_API_KEY)
                    if not key:
                        raise TranslatorError(f"{DEEPL_API_KEY} is required for deepl")
                    root = (
                        "https://api-free.deepl.com"
                        if key.rstrip().endswith(":fx")
                        else "https://api.deepl.com"
                    )
                    data = await self._send_json(
                        "deepl",
                        f"{root}/v2/translate",
                        headers={"Authorization": f"DeepL-Auth-Key {key}"},
                        json={"text": texts, "target_lang": target},
                    )
                    return [t["text"] for t in data["translations"]]
                base = self.providers.deeplx_base_url
                if not base:
                    raise TranslatorError("deeplx requires a server URL")
                url = f"{base.rstrip('/')}/translate"
                out: list[str] = []
                for batch in deeplx_batches(texts):
                    data = await self._send_json(
                        "deeplx", url, json={"text": batch, "target_lang": target}
                    )
                    out.extend(data["data"])
                return out

            case Provider.OPENAI_COMPATIBLE | Provider.OPENROUTER:
                model = self.providers.model(provider)
                if not model:
                    raise TranslatorError(f"{provider.value} has no configured model")
                is_or = provider == Provider.OPENROUTER
                headers = {}
                if is_or:
                    key = credential(OPENROUTER_API_KEY)
                    if not key:
                        raise TranslatorError(f"{OPENROUTER_API_KEY} is required for openrouter")
                    headers["Authorization"] = f"Bearer {key}"
                    url = OPENROUTER_URL
                else:
                    base = self.providers.openai_compatible_base_url
                    if not base:
                        raise TranslatorError("openai-compatible requires a base URL")
                    if key := credential(OPENAI_COMPATIBLE_API_KEY):
                        headers["Authorization"] = f"Bearer {key}"
                    url = f"{base.rstrip('/')}/chat/completions"
                body = build_chat_body(is_openrouter=is_or, model=model, request=request)
                data = await self._send_json(provider.value, url, headers=headers, json=body)
                return _extract_chat_translations(provider.value, data, request.segments)

        raise TranslatorError(f"unsupported provider {provider}")
