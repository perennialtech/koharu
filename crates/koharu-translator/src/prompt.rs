use std::{collections::BTreeMap, fmt::Write};

use anyhow::{Context, bail};
use indoc::indoc;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{Language, TranslationContext, TranslationRequest};

/// Formats a zero-padded key so lexicographic JSON object order matches
/// segment order across Rust `BTreeMap` and provider JSON-schema grammars.
fn segment_key(index: usize, total: usize) -> String {
    let width = total.saturating_sub(1).to_string().len();
    format!("{index:0width$}")
}

pub(crate) fn prompts(request: &TranslationRequest) -> anyhow::Result<(String, String)> {
    let total = request.segments.len();
    let segments = request
        .segments
        .iter()
        .enumerate()
        .map(|(index, text)| (segment_key(index, total), text.as_str()))
        .collect();
    let input = TranslationInput {
        source_language: request.source_language,
        target_language: request.target_language,
        context: &request.context,
        segments,
    };
    let user = serde_json::to_string(&input).context("failed to serialize translation input")?;
    Ok((translation_system_prompt(request), user))
}

pub(crate) fn translations(
    provider: &str,
    text: &str,
    source_segments: &[String],
) -> anyhow::Result<Vec<String>> {
    let mut output = serde_json::from_str::<TranslationOutput>(text).with_context(|| {
        format!(
            "{provider} returned invalid translation JSON for {} segments; response was: {}",
            source_segments.len(),
            snippet(text),
        )
    })?;
    let total = source_segments.len();
    let mut ordered = Vec::with_capacity(total);
    for index in 0..total {
        let key = segment_key(index, total);
        let Some(value) = output.translations.remove(&key) else {
            bail!(
                "{provider} omitted translation key `{key}` for {total} segments; response was: {}",
                snippet(text),
            );
        };
        ordered.push(value);
    }
    if !output.translations.is_empty() {
        let unexpected: Vec<_> = output.translations.keys().map(String::as_str).collect();
        bail!(
            "{provider} returned unexpected translation keys {:?} for {total} segments; response was: {}",
            unexpected,
            snippet(text),
        );
    }
    Ok(ordered)
}

/// Keeps a model response readable in a log line without truncating so hard
/// that the shape of the failure is lost.
///
/// Responses are usually pretty-printed, so line breaks and other control
/// characters are escaped rather than passed through: the snippet is formatted
/// into an error context, and one failure should stay one line.
pub(crate) fn snippet(text: &str) -> String {
    const LIMIT: usize = 2000;
    let trimmed = text.trim();
    let (visible, elided) = match trimmed.char_indices().nth(LIMIT) {
        Some((end, _)) => (&trimmed[..end], true),
        None => (trimmed, false),
    };

    let mut output = String::with_capacity(visible.len());
    for character in visible.chars() {
        match character {
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            control if control.is_control() => {
                let _ = write!(output, "\\u{{{:04x}}}", control as u32);
            }
            character => output.push(character),
        }
    }
    if elided {
        let _ = write!(output, "… ({} bytes total)", trimmed.len());
    }
    output
}

pub(crate) fn output_schema(expected: usize) -> Value {
    let mut properties = serde_json::Map::with_capacity(expected);
    let mut required = Vec::with_capacity(expected);
    for index in 0..expected {
        let key = segment_key(index, expected);
        properties.insert(key.clone(), json!({ "type": "string" }));
        required.push(key);
    }
    json!({
        "type": "object",
        "properties": {
            "translations": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": false
            }
        },
        "required": ["translations"],
        "additionalProperties": false
    })
}

fn translation_system_prompt(request: &TranslationRequest) -> String {
    let source = request
        .source_language
        .map(|language| language.to_string())
        .unwrap_or_else(|| "the detected source language".to_owned());
    let mut prompt = format!(
        indoc! {"
            You are a professional manga translator.

            Translation requirements:
            - Translate every numbered input segment from {source} into natural {target}, keeping exact 1-to-1 alignment by key.
            - Preserve meaning, character voice, emotional tone, relationship nuance, emphasis, and sound effects.
            - Localize idioms and sound effects naturally while keeping wording concise enough for speech bubbles.
            - Adjacent segments may contain parts of one sentence split across bubble lobes. Translate each key's own fragment in place so every key maps strictly to its corresponding source segment; never combine two keys into one or shift subsequent translations earlier.
            - Write every translated string only in {target}; do not include source text, notes, explanations, or alternatives.
            - Never preserve or repeat original-language text; translate names, terms, and sound effects using natural {target} conventions.

            Output requirements:
            - Return only a compact JSON object whose `translations` object maps every input key to the translation of that exact key.
            - Never merge, split, omit, shift, or duplicate entries.
        "},
        source = source,
        target = request.target_language,
    )
    .trim_end()
    .to_owned();

    if !request.context.is_empty() {
        prompt.push_str("\n\n");
        prompt.push_str(indoc! {"
            Context requirements:
            Use the supplied context only to preserve terminology, character voice, and dialogue continuity.
            Do not translate or return the context entries.
        "}.trim_end());
    }

    if request.image.is_some() {
        prompt.push_str("\n\n");
        prompt.push_str(indoc! {"
            Image requirements:
            Use the attached original page image as visual context for speaker identity, tone, layout, and ambiguous OCR.
            Translate only the supplied segments; do not add text seen in the image that is absent from the input segments.
        "}.trim_end());
    }

    if let Some(instructions) = request
        .instructions
        .as_deref()
        .map(str::trim)
        .filter(|instructions| !instructions.is_empty())
    {
        prompt.push_str("\n\nAdditional instructions:\n");
        prompt.push_str(instructions);
    }
    prompt
}

#[derive(Serialize)]
struct TranslationInput<'a> {
    source_language: Option<Language>,
    target_language: Language,
    context: &'a [TranslationContext],
    segments: BTreeMap<String, &'a str>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TranslationOutput {
    translations: BTreeMap<String, String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snippet_keeps_a_response_on_one_line() {
        let flattened = snippet("{\n  \"translations\": {\n\t\"0\": \"hello\"\n  }\n}");

        assert!(!flattened.contains('\n'), "{flattened}");
        assert!(!flattened.contains('\t'), "{flattened}");
        assert_eq!(
            flattened,
            r#"{\n  "translations": {\n\t"0": "hello"\n  }\n}"#
        );
    }

    #[test]
    fn snippet_escapes_other_control_characters() {
        assert_eq!(snippet("before\u{7}after"), r"before\u{0007}after");
    }

    #[test]
    fn snippet_reports_the_length_it_elided() {
        let flattened = snippet(&"x".repeat(2_500));

        assert!(flattened.starts_with(&"x".repeat(2_000)));
        assert!(
            flattened.ends_with("\u{2026} (2500 bytes total)"),
            "{flattened}"
        );
    }

    #[test]
    fn parses_keyed_json_and_zero_pads_multidigit_keys() {
        let source = ["one".to_owned(), "two".to_owned()];
        let response = r#"{"translations":{"1":"world","0":"hello"}}"#;

        assert_eq!(
            translations("test", response, &source).unwrap(),
            ["hello", "world"]
        );

        let eleven: Vec<String> = (0..11).map(|i| format!("s{i}")).collect();
        let pairs: Vec<String> = (0..11).map(|i| format!(r#""{i:02}":"t{i}""#)).collect();
        let response = format!(r#"{{"translations":{{{}}}}}"#, pairs.join(","));
        let expected: Vec<String> = (0..11).map(|i| format!("t{i}")).collect();
        assert_eq!(translations("test", &response, &eleven).unwrap(), expected);
    }

    #[test]
    fn rejects_wrapped_malformed_and_mismatched_key_json() {
        let source = ["one".to_owned(), "two".to_owned()];
        for response in [
            "```json\n{\"translations\":{\"0\":\"hello\",\"1\":\"world\"}}\n```",
            r#"{"translations":{"0":"hello","1":"world"},"notes":[]}"#,
            r#"{"translations":{"0":"hello"}}"#,
            r#"{"translations":{"0":"hello","1":"world","2":"extra"}}"#,
            r#"{"translations":["hello","world"]}"#,
            r#"{translations: {'0': 'hello', '1': 'world'}}"#,
            r#"Here is the result: {"translations": {"0": "hello", "1": "world"}}"#,
            "{\"translations\":{\"0\":\"hello\",\"1\":\"world\"",
        ] {
            assert!(
                translations("test", response, &source).is_err(),
                "{response}"
            );
        }
    }

    #[test]
    fn parse_error_preserves_the_root_failure_and_response() {
        let source = ["one".to_owned()];
        let response = "{\n  \"translations\": {\"0\": 42}\n}";
        let error = format!(
            "{:#}",
            translations("test", response, &source).expect_err("non-string item should fail")
        );

        assert!(error.contains("expected a string"), "{error}");
        assert!(
            error.contains(r#"response was: {\n  "translations": {"0": 42}\n}"#),
            "{error}"
        );
    }

    #[test]
    fn prompt_payload_contains_ordered_context_and_keyed_segments() {
        let request = TranslationRequest::new(["new"], Language::English)
            .with_context([TranslationContext::new("old", "previous")]);
        let (_, user) = prompts(&request).unwrap();
        let input: serde_json::Value = serde_json::from_str(&user).unwrap();
        assert_eq!(input["context"][0]["source"], "old");
        assert_eq!(input["context"][0]["translation"], "previous");
        assert_eq!(input["segments"]["0"], "new");
    }

    #[test]
    fn system_prompt_encodes_invariants_and_custom_instructions() {
        let request = TranslationRequest::new(["hello"], Language::Korean)
            .with_source_language(Language::Japanese)
            .with_instructions("Use informal speech.");
        let prompt = translation_system_prompt(&request);
        assert!(prompt.contains("from Japanese into natural Korean"));
        assert!(prompt.contains("1-to-1 alignment by key"));
        assert!(prompt.contains("Use informal speech."));
    }

    #[test]
    fn schema_requires_every_zero_padded_segment_key() {
        let schema = output_schema(12);
        let translations = &schema["properties"]["translations"];
        assert_eq!(translations["type"], "object");
        assert_eq!(translations["additionalProperties"], false);
        assert_eq!(translations["required"][0], "00");
        assert_eq!(translations["required"][11], "11");
        assert_eq!(translations["properties"]["00"]["type"], "string");
        assert_eq!(translations["properties"]["11"]["type"], "string");
        assert_eq!(schema["additionalProperties"], false);
    }

    #[test]
    fn empty_custom_instructions_are_ignored() {
        let request = TranslationRequest::new(["hello"], Language::English).with_instructions("  ");
        assert!(!translation_system_prompt(&request).contains("Additional instructions"));
    }

    #[test]
    fn context_is_reference_only() {
        let request = TranslationRequest::new(["Where is she?"], Language::Japanese)
            .with_context([TranslationContext::new("I saw Alice.", "アリスを見た。")]);
        let prompt = translation_system_prompt(&request);
        assert!(prompt.contains("dialogue continuity"));
        assert!(prompt.contains("Do not translate or return the context"));
    }

    #[test]
    fn image_context_does_not_expand_the_translation_scope() {
        let request = TranslationRequest::new(["text"], Language::English)
            .with_image(std::sync::Arc::new(image::DynamicImage::new_rgb8(1, 1)));
        let prompt = translation_system_prompt(&request);
        assert!(prompt.contains("attached original page image"));
        assert!(prompt.contains("Translate only the supplied segments"));
    }
}
