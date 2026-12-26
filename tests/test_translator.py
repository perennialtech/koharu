"""Unit tests for the multi-provider translator, prompt schema, failover, and errors."""

from __future__ import annotations

import json

import httpx
import pytest
from PIL import Image

from koharu.pipeline.translator import (
    ENGLISH,
    LANGUAGES,
    Provider,
    ProvidersConfig,
    TranslationRequest,
    Translator,
    TranslatorError,
    build_chat_body,
    build_prompts,
    deeplx_batches,
    machine_text,
    output_schema,
    parse_language,
    parse_translations,
    snippet,
)


def test_language_parsing_and_catalog() -> None:
    assert parse_language("zh").tag == "zh-CN"
    assert parse_language("Traditional Chinese").tag == "zh-TW"
    assert parse_language("TL").tag == "fil-PH"
    assert len(LANGUAGES) == 42
    with pytest.raises(ValueError):
        parse_language("not-a-language")


def test_providers_config_validation() -> None:
    cfg = ProvidersConfig(openai_compatible_base_url="http://localhost:11434/v1")
    cfg.validate(Provider.GOOGLE_WEB)
    with pytest.raises(ValueError):
        cfg.validate(Provider.OPENAI_COMPATIBLE)
    cfg.openai_compatible_model = "model"
    cfg.validate(Provider.OPENAI_COMPATIBLE)
    with pytest.raises(ValueError):
        cfg.validate(Provider.DEEPLX)


def test_prompt_schema_snippet_and_parsing() -> None:
    flattened = snippet('{\n  "translations": {\n\t"0": "hello"\n  }\n}')
    assert flattened == r'{\n  "translations": {\n\t"0": "hello"\n  }\n}'
    assert snippet("before\x07after") == r"before\u{0007}after"
    long_snip = snippet("x" * 2500)
    assert long_snip.startswith("x" * 2000)
    assert long_snip.endswith("… (2500 bytes total)")

    assert parse_translations("test", '{"translations":{"1":"world","0":"hello"}}', ["a", "b"]) == [
        "hello",
        "world",
    ]
    eleven = [f"s{i}" for i in range(11)]
    payload = json.dumps({"translations": {f"{i:02d}": f"t{i}" for i in range(11)}})
    assert parse_translations("test", payload, eleven) == [f"t{i}" for i in range(11)]

    for bad in (
        '```json\n{"translations":{"0":"hello","1":"world"}}\n```',
        '{"translations":{"0":"hello","1":"world"},"notes":[]}',
        '{"translations":{"0":"hello"}}',
        '{"translations":{"0":"hello","1":"world","2":"extra"}}',
        '{"translations":["hello","world"]}',
        '{"translations":{"0":42,"1":"world"}}',
    ):
        with pytest.raises(TranslatorError):
            parse_translations("test", bad, ["a", "b"])

    schema = output_schema(12)
    tr = schema["properties"]["translations"]
    assert tr["required"][0] == "00" and tr["required"][11] == "11"
    assert tr["additionalProperties"] is False
    assert schema["additionalProperties"] is False

    req = TranslationRequest(
        segments=["new"],
        target_language=ENGLISH,
        image=Image.new("RGB", (2, 2)),
        instructions="Use informal speech.",
    )
    sys_p, user_p = build_prompts(req)
    assert "attached original page image" in sys_p
    assert "Use informal speech." in sys_p
    parsed_user = json.loads(user_p)
    assert parsed_user == {
        "source_language": None,
        "target_language": "en-US",
        "context": [],
        "segments": {"0": "new"},
    }

    body_compat = build_chat_body(is_openrouter=False, model="m", request=req)
    assert body_compat["messages"][1]["content"][0]["type"] == "image_url"
    assert body_compat["messages"][1]["content"][1]["type"] == "text"

    body_or = build_chat_body(is_openrouter=True, model="m", request=req)
    assert body_or["provider"] == {"require_parameters": True}


def test_machine_text_and_deeplx_batches() -> None:
    assert (
        machine_text("お前、まだ\nそんなこと\n言ってるのか？")
        == "お前、まだそんなこと言ってるのか？"
    )
    assert machine_text("……\n別に。") == "……別に。"
    assert machine_text("NO\nWAY") == "NO WAY"
    assert machine_text(" 待って \n\nOK") == "待って OK"

    batches = deeplx_batches(["a" * 900, "b" * 600, "c", "d" * 2000])
    assert [len(b) for b in batches] == [2, 1, 1]


@pytest.mark.asyncio
async def test_translator_failover_refusal_and_blank_retry() -> None:
    responses: list[httpx.Response] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = ProvidersConfig(
        openai_compatible_base_url="http://mock/v1",
        openai_compatible_model="m",
        deeplx_base_url="http://mock",
    )
    translator = Translator(cfg, client=client)

    # Blank retry recovers on same LLM engine.
    responses.extend(
        [
            httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"translations":{"0":"","1":"  "}}'}}]},
            ),
            httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"translations":{"0":"","1":"ok"}}'}}]},
            ),
        ]
    )
    res = await translator.translate(
        [Provider.OPENAI_COMPATIBLE, Provider.DEEPLX],
        TranslationRequest(segments=["", "one"], target_language=ENGLISH),
    )
    assert res.engine == Provider.OPENAI_COMPATIBLE
    assert res.translations == ["", "ok"]

    # Two blanks fail over to DeepLX.
    blank_resp = httpx.Response(
        200, json={"choices": [{"message": {"content": '{"translations":{"0":"","1":" "}}'}}]}
    )
    responses.extend([blank_resp, blank_resp, httpx.Response(200, json={"data": ["", "fallback"]})])
    res2 = await translator.translate(
        [Provider.OPENAI_COMPATIBLE, Provider.DEEPLX],
        TranslationRequest(segments=["", "one"], target_language=ENGLISH),
    )
    assert res2.engine == Provider.DEEPLX
    assert res2.translations == ["", "fallback"]

    # Refusal fails over immediately.
    responses.extend(
        [
            httpx.Response(
                200, json={"choices": [{"message": {"content": None, "refusal": "policy"}}]}
            ),
            httpx.Response(400, text="fallback failed"),
        ]
    )
    with pytest.raises(TranslatorError) as exc:
        await translator.translate(
            [Provider.OPENAI_COMPATIBLE, Provider.DEEPLX],
            TranslationRequest(segments=["one"], target_language=ENGLISH),
        )
    assert "refused the translation: policy" in str(exc.value)
    assert "fallback failed" in str(exc.value)
    await client.aclose()
