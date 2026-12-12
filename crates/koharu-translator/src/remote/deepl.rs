// DeepL API v2. Ported from:
// https://github.com/koharu-rs/koharu/blob/f4ce03999ed1ae2faaec938dd52c2f41a87d03d9/crates/koharu-llm/src/providers/deepl.rs
// The key now comes from the environment, and keys ending in `:fx` use the
// Developer plan's endpoint.

use anyhow::Context;
use reqwest::Client;
use serde::{Deserialize, Serialize};

use super::{languages, machine_text, send_json};
use crate::{
    Language, ProvidersConfig, Result, TranslationRequest,
    provider::{DEEPL_API_KEY, credential},
};

pub(super) async fn translate(
    client: &Client,
    request: &TranslationRequest,
) -> Result<Vec<String>> {
    let api_key = credential(DEEPL_API_KEY)
        .with_context(|| format!("{DEEPL_API_KEY} is required for deepl"))?;
    let (source, target) = languages("deepl", request, target)?;
    let root = if api_key.trim_end().ends_with(":fx") {
        "https://api-free.deepl.com"
    } else {
        "https://api.deepl.com"
    };
    let texts = request
        .segments
        .iter()
        .map(|text| machine_text(text))
        .collect::<Vec<_>>();
    let response: Response = send_json(
        "deepl",
        client
            .post(format!("{root}/v2/translate"))
            .header("Authorization", format!("DeepL-Auth-Key {api_key}"))
            .json(&Body {
                text: &texts,
                target_lang: target,
                source_lang: source.map(source_code),
            }),
    )
    .await?;
    Ok(response
        .translations
        .into_iter()
        .map(|translation| translation.text)
        .collect())
}

#[derive(Serialize)]
struct Body<'a> {
    text: &'a [String],
    target_lang: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_lang: Option<&'a str>,
}

#[derive(Deserialize)]
struct Response {
    translations: Vec<Translation>,
}

#[derive(Deserialize)]
struct Translation {
    text: String,
}

fn target(language: Language) -> Option<&'static str> {
    use Language::*;
    Some(match language {
        ChineseSimplified => "ZH-HANS",
        ChineseTraditional => "ZH-HANT",
        English => "EN-US",
        French => "FR",
        Portuguese => "PT-PT",
        BrazilianPortuguese => "PT-BR",
        Spanish => "ES",
        Japanese => "JA",
        Turkish => "TR",
        Russian => "RU",
        Arabic => "AR",
        Korean => "KO",
        Thai => "TH",
        Italian => "IT",
        German => "DE",
        Vietnamese => "VI",
        Malay => "MS",
        Indonesian => "ID",
        Hindi => "HI",
        Polish => "PL",
        Czech => "CS",
        Dutch => "NL",
        Gujarati => "GU",
        Urdu => "UR",
        Telugu => "TE",
        Marathi => "MR",
        Hebrew => "HE",
        Bengali => "BN",
        Bulgarian => "BG",
        Tamil => "TA",
        Ukrainian => "UK",
        Kazakh => "KK",
        Belarusian => "BE",
        Hungarian => "HU",
        Filipino | Khmer | Burmese | Persian | Tibetan | Mongolian | Uyghur | Cantonese => {
            return None;
        }
    })
}

fn source_code(target: &'static str) -> &'static str {
    // DeepL accepts regional targets but only the base source language.
    target
        .split_once('-')
        .map_or(target, |(language, _)| language)
}

// DeepL's web translator through a DeepLX server's `POST /translate`, which
// takes a list of texts and answers in the same order. DeepLX keeps up the
// client profile DeepL's anonymous endpoint checks, so Koharu does not.
// https://github.com/OwO-Network/DeepLX/blob/0f2b50d/service/service.go
//
// `/v2/translate` is not used: it reads only the first form text and joins
// JSON lists with newlines, which loses segment boundaries.

// DeepL's anonymous endpoint rejects requests whose texts total more than
// 1500 UTF-16 code units, so longer pages are sent in several requests.
const MAX_REQUEST_UNITS: usize = 1500;

pub(super) async fn translate_web(
    client: &Client,
    providers: &ProvidersConfig,
    request: &TranslationRequest,
) -> Result<Vec<String>> {
    let base_url = providers
        .deeplx_base_url
        .as_ref()
        .context("deeplx requires a server URL")?;
    let url = format!("{}/translate", base_url.as_str().trim_end_matches('/'));
    let (source, target) = languages("deeplx", request, |language| {
        use Language::*;
        match language {
            Thai | Malay | Hindi | Gujarati | Urdu | Telugu | Marathi | Bengali | Tamil
            | Kazakh | Belarusian => None,
            _ => target(language),
        }
    })?;
    let texts = request
        .segments
        .iter()
        .map(|text| machine_text(text))
        .collect::<Vec<_>>();
    let mut translations = Vec::with_capacity(texts.len());
    for batch in batches(&texts) {
        let response: WebResponse = send_json(
            "deeplx",
            client.post(&url).json(&Body {
                text: batch,
                target_lang: target,
                source_lang: source.map(source_code),
            }),
        )
        .await?;
        translations.extend(response.data);
    }
    Ok(translations)
}

fn batches(texts: &[String]) -> Vec<&[String]> {
    let mut batches = Vec::new();
    let (mut start, mut units) = (0, 0);
    for (index, text) in texts.iter().enumerate() {
        let length = text.encode_utf16().count();
        if index > start && units + length > MAX_REQUEST_UNITS {
            batches.push(&texts[start..index]);
            (start, units) = (index, 0);
        }
        units += length;
    }
    if start < texts.len() {
        batches.push(&texts[start..]);
    }
    batches
}

#[derive(Deserialize)]
struct WebResponse {
    data: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_stay_under_the_anonymous_limit() {
        let texts = [
            "a".repeat(900),
            "b".repeat(600),
            "c".to_owned(),
            "d".repeat(2000),
        ]
        .map(String::from)
        .to_vec();
        let lengths = batches(&texts)
            .into_iter()
            .map(<[String]>::len)
            .collect::<Vec<_>>();
        assert_eq!(lengths, [2, 1, 1]);
    }
}
