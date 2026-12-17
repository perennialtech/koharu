use anyhow::Result;
use async_trait::async_trait;
use koharu_scene::{Authored, LanguageTag, Origin, SourceText, Translation};
use koharu_translator::{TranslationRequest, Translator};

use crate::TranslationConfig;

use super::{StageInput, StageProcessor, finish, generation};

const PRODUCER: &str = "dev.koharu.pipeline.translation";

pub(super) struct Processor {
    config: TranslationConfig,
    translator: Translator,
}

impl Processor {
    pub(super) fn new(config: TranslationConfig, translator: Translator) -> Self {
        Self { config, translator }
    }
}

#[async_trait]
impl StageProcessor for Processor {
    // Which engine answers is only known per page, so the stage reports the
    // engine it used in the generation it records.
    fn model(&self) -> &'static str {
        "translator"
    }

    fn unload(&self) -> bool {
        false
    }

    async fn load(&self) -> Result<()> {
        Ok(())
    }

    async fn process(&self, input: &StageInput) -> Result<koharu_scene::Patch> {
        let mut targets = Vec::new();
        let mut ignored = Vec::new();
        if let Some(group) = input.scene.page(input.page)?.text_group()? {
            for layer in group.text_layers()? {
                if !input.contains_entity(layer.id())? {
                    continue;
                }
                let content = layer.content()?;
                let Some(source) = content.source()? else {
                    continue;
                };
                if source.text.value.trim().is_empty() {
                    continue;
                }
                if is_ocr_stroke_noise(&source.text.value) {
                    ignored.push(content.id());
                } else {
                    targets.push((content.id(), source.text.value));
                }
            }
        }
        let options = input.translation.as_ref();
        let target_language = options.map_or(self.config.target_language, |options| {
            options.target_language
        });
        let instructions = options.map_or(self.config.instructions.as_deref(), |options| {
            options.instructions.as_deref()
        });
        let engines = options
            .and_then(|options| options.engines.as_deref())
            .unwrap_or(&self.config.engines);
        let mut request = TranslationRequest::new(
            targets.iter().map(|(_, source)| source.clone()),
            target_language,
        );
        if let Some(instructions) = instructions {
            request = request.with_instructions(instructions);
        }
        if !targets.is_empty()
            && engines
                .iter()
                .any(|&engine| Translator::uses_image(engine, &self.config.generation))
            && let Some(image) = input.images.get(&input.scene, input.page, "source").await?
        {
            request = request.with_image(image);
        }
        let result = self
            .translator
            .translate(engines, self.config.generation, request)
            .await?;
        let language = LanguageTag::new(target_language.tag())?;
        let generated = generation(PRODUCER, result.engine.into())?;
        let mut edit = input.scene.edit_as(generated.clone());
        if result.used_image {
            edit.observe_assets(input.page)?;
        }
        for (entity, _) in &targets {
            edit.observe::<SourceText>(*entity)?;
            edit.observe::<Translation>(*entity)?;
        }
        for &entity in &ignored {
            edit.observe::<SourceText>(entity)?;
            edit.observe::<Translation>(entity)?;
        }
        for entity in ignored {
            if input
                .scene
                .component::<Translation>(entity)?
                .is_some_and(|value| matches!(value.text.origin, Origin::User))
            {
                continue;
            }
            edit.set(
                entity,
                &Translation {
                    text: Authored::generated(String::new(), generated.clone()),
                    language: Some(language.clone()),
                },
            )?;
        }
        for ((entity, source), text) in targets.into_iter().zip(result.translations) {
            if input
                .scene
                .component::<Translation>(entity)?
                .is_some_and(|value| matches!(value.text.origin, Origin::User))
            {
                continue;
            }
            let text = if source.trim() == "\u{2026}" {
                "\u{2026}".to_owned()
            } else {
                text
            };
            edit.set(
                entity,
                &Translation {
                    text: Authored::generated(text, generated.clone()),
                    language: Some(language.clone()),
                },
            )?;
        }
        finish(edit)
    }
}

/// Returns true for pure ASCII vertical-stroke OCR garbage such as `l|I`, `|1l`,
/// `|||`, or `l/I` that carries no translatable text and can otherwise cause
/// multimodal LLMs to hallucinate dialogue from unrelated bubbles on the page.
fn is_ocr_stroke_noise(text: &str) -> bool {
    let mut non_ws = 0usize;
    let mut core_strokes = 0usize;
    let mut has_bar = false;
    let mut has_one = false;
    let mut has_slash = false;
    let mut upper_i = 0usize;
    let mut lower_l = 0usize;
    let mut l_before_i = false;

    for ch in text.chars().filter(|ch| !ch.is_whitespace()) {
        if !ch.is_ascii() {
            return false;
        }
        non_ws += 1;
        match ch {
            '|' | '\\' => {
                has_bar = true;
                core_strokes += 1;
            }
            'l' => {
                lower_l += 1;
                core_strokes += 1;
            }
            'I' => {
                if lower_l > 0 {
                    l_before_i = true;
                }
                upper_i += 1;
                core_strokes += 1;
            }
            '1' => {
                has_one = true;
                core_strokes += 1;
            }
            '/' => {
                has_slash = true;
                core_strokes += 1;
            }
            '_' | '-' | '\'' | '`' | '.' | ',' | ':' | ';' => {}
            _ => return false,
        }
    }

    if non_ws < 2 {
        return false;
    }
    if has_bar {
        return core_strokes >= 2;
    }
    if lower_l > 0 && (has_one || has_slash) {
        return true;
    }
    lower_l > 0 && upper_i > 0 && (l_before_i || upper_i > 1 || lower_l > 2)
}
