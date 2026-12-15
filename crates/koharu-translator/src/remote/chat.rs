use anyhow::Context;
use reqwest::Client;
use serde::Serialize;
use serde_json::{Value, json};
use url::Url;

use super::{ChatResponse, send_json};
use crate::{
    GenerationConfig, Result, TranslationRequest,
    backend::image_data_url,
    prompt,
    provider::{OPENAI_COMPATIBLE_API_KEY, OPENROUTER_API_KEY, credential},
};

pub(super) enum ChatEndpoint<'a> {
    Compatible(&'a Url),
    OpenRouter,
}

impl ChatEndpoint<'_> {
    pub(super) async fn translate(
        self,
        client: &Client,
        model: &str,
        generation: &GenerationConfig,
        request: &TranslationRequest,
    ) -> Result<Vec<String>> {
        let (provider, http) = match self {
            Self::Compatible(base) => {
                let mut http = client.post(endpoint(base, "chat/completions"));
                if let Some(key) = credential(OPENAI_COMPATIBLE_API_KEY) {
                    http = http.bearer_auth(key);
                }
                ("openai-compatible", http)
            }
            Self::OpenRouter => {
                let key = credential(OPENROUTER_API_KEY)
                    .with_context(|| format!("{OPENROUTER_API_KEY} is required for openrouter"))?;
                (
                    "openrouter",
                    client
                        .post("https://openrouter.ai/api/v1/chat/completions")
                        .bearer_auth(key),
                )
            }
        };
        let body = self.body(model, generation, request)?;
        let response: ChatResponse = send_json(provider, http.json(&body)).await?;
        Ok(response.translations(provider, &request.segments)?)
    }

    fn body<'a>(
        &self,
        model: &'a str,
        generation: &GenerationConfig,
        request: &TranslationRequest,
    ) -> anyhow::Result<ChatRequest<'a>> {
        let (system, user) = prompt::prompts(request)?;
        let image = request.image.as_deref().map(image_data_url).transpose()?;
        let mut options = serde_json::Map::new();
        match self {
            Self::Compatible(_) => {
                if let Some(enabled) = generation.reasoning {
                    options.insert(
                        "reasoning_effort".into(),
                        json!(if enabled { "medium" } else { "none" }),
                    );
                }
            }
            Self::OpenRouter => {
                options.insert("provider".into(), json!({"require_parameters": true}));
                if let Some(enabled) = generation.reasoning {
                    options.insert("reasoning".into(), json!({"enabled": enabled}));
                }
            }
        }
        Ok(ChatRequest {
            model,
            messages: [
                json!({"role": "system", "content": system}),
                json!({"role": "user", "content": user_content(user, image)}),
            ],
            temperature: generation.temperature,
            top_p: generation.top_p,
            max_tokens: generation.max_tokens,
            frequency_penalty: generation.frequency_penalty,
            presence_penalty: generation.presence_penalty,
            response_format: json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "manga_translation", "strict": true,
                    "schema": prompt::output_schema(request.segments.len())
                }
            }),
            options,
        })
    }
}

fn endpoint(base: &Url, suffix: &str) -> String {
    format!(
        "{}/{}",
        base.as_str().trim_end_matches('/'),
        suffix.trim_start_matches('/')
    )
}

fn user_content(text: String, image: Option<String>) -> Value {
    match image {
        None => Value::String(text),
        // Multimodal chat templates (including Gemma 4) expect visual inputs
        // before the text payload in a user turn.
        Some(url) => json!([
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": text}
        ]),
    }
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: [Value; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f32>,
    response_format: Value,
    #[serde(flatten)]
    options: serde_json::Map<String, Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_preserves_base_path() {
        let url = Url::parse("http://localhost:1234/v1").unwrap();
        assert_eq!(endpoint(&url, "models"), "http://localhost:1234/v1/models");
    }

    #[test]
    fn serializes_both_request_contracts() {
        let url = Url::parse("http://localhost/v1").unwrap();
        let request = TranslationRequest::new(["one", "two"], crate::Language::English);
        for (endpoint, reasoning) in [
            (ChatEndpoint::Compatible(&url), false),
            (ChatEndpoint::OpenRouter, true),
        ] {
            let generation = GenerationConfig {
                max_tokens: Some(1024),
                reasoning: Some(reasoning),
                ..Default::default()
            };
            let value =
                serde_json::to_value(endpoint.body("model", &generation, &request).unwrap())
                    .unwrap();
            assert_eq!(value["max_tokens"], 1024);
            assert_eq!(value["response_format"]["type"], "json_schema");
            assert_eq!(value["response_format"]["json_schema"]["strict"], true);
            assert_eq!(
                value["response_format"]["json_schema"]["schema"]["properties"]["translations"]["required"],
                json!(["0", "1"])
            );
            match endpoint {
                ChatEndpoint::Compatible(_) => assert_eq!(value["reasoning_effort"], "none"),
                ChatEndpoint::OpenRouter => {
                    assert_eq!(value["reasoning"]["enabled"], true);
                    assert_eq!(value["provider"]["require_parameters"], true);
                }
            }
        }
    }

    #[test]
    fn serializes_an_attached_image_before_text() {
        let value = user_content(
            "translate".into(),
            Some("data:image/jpeg;base64,image".into()),
        );
        assert_eq!(value[0]["type"], "image_url");
        assert_eq!(value[0]["image_url"]["url"], "data:image/jpeg;base64,image");
        assert_eq!(value[1], json!({"type": "text", "text": "translate"}));
    }
}
