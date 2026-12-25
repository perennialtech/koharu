use koharu_translator::{GenerationConfig, Language, Provider};
use serde::{Deserialize, Serialize};

use crate::stages::KoharuLayout3Config;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PipelineConfig {
    pub detection: DetectionModel,
    pub ocr: OcrModel,
    pub translation: TranslationConfig,
    pub inpainting: InpaintingModel,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            detection: DetectionModel::KoharuLayout3(KoharuLayout3Config::default()),
            ocr: OcrModel::HayaiOcr,
            translation: TranslationConfig::default(),
            inpainting: InpaintingModel::LaMa {},
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TranslationConfig {
    /// Engines to try in order until one returns a complete translation.
    pub engines: Vec<Provider>,
    pub generation: GenerationConfig,

    pub target_language: Language,
    pub instructions: Option<String>,
}

impl Default for TranslationConfig {
    fn default() -> Self {
        Self {
            engines: vec![Provider::GoogleWeb, Provider::MicrosoftEdge],
            generation: GenerationConfig::default(),
            target_language: Language::English,
            instructions: None,
        }
    }
}

impl PipelineConfig {
    pub fn load() -> anyhow::Result<Self> {
        koharu_config::load("pipeline")
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model")]
pub enum DetectionModel {
    #[serde(rename = "koharu-layout-3")]
    KoharuLayout3(KoharuLayout3Config),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model")]
pub enum OcrModel {
    #[serde(rename = "hayai-ocr")]
    HayaiOcr,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model")]
pub enum InpaintingModel {
    #[serde(rename = "lama")]
    LaMa {},
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_select_one_processor_for_each_phase() {
        let config = PipelineConfig::default();

        assert!(matches!(
            config.detection,
            DetectionModel::KoharuLayout3(ref settings) if !settings.accept_dinov3_license
        ));
        assert!(matches!(config.ocr, OcrModel::HayaiOcr));
        assert!(matches!(config.inpainting, InpaintingModel::LaMa {}));
    }

    #[test]
    fn parses_phase_keyed_processor_configuration() {
        let config: PipelineConfig = toml::from_str(
            r#"
                [detection]
                model = "koharu-layout-3"
                accept_dinov3_license = true

                [ocr]
                model = "hayai-ocr"

                [inpainting]
                model = "lama"
            "#,
        )
        .unwrap();

        assert!(matches!(
            config.detection,
            DetectionModel::KoharuLayout3(ref settings) if settings.accept_dinov3_license
        ));
        assert!(matches!(config.ocr, OcrModel::HayaiOcr));
        assert!(matches!(config.inpainting, InpaintingModel::LaMa {}));
    }

    #[test]
    fn missing_slots_use_defaults() {
        let config = toml::from_str::<PipelineConfig>("").unwrap();

        assert_eq!(config, PipelineConfig::default());
    }

    #[test]
    fn ignores_unknown_model_configuration_fields() {
        let config = toml::from_str::<PipelineConfig>(
            r#"
                [detection]
                model = "koharu-layout-3"
                legacy_threshold = 0.5

                [ocr]
                model = "hayai-ocr"
                legacy_language = "ja"

                [inpainting]
                model = "lama"
                legacy_resolution = 1024
            "#,
        )
        .unwrap();

        assert!(matches!(config.detection, DetectionModel::KoharuLayout3(_)));
        assert!(matches!(config.ocr, OcrModel::HayaiOcr));
        assert!(matches!(config.inpainting, InpaintingModel::LaMa {}));
    }

    #[test]
    fn parses_detection_options() {
        let config = toml::from_str::<PipelineConfig>(
            r#"
                [detection]
                model = "koharu-layout-3"
                accept_dinov3_license = true
                text_threshold = 0.25
                onomatopoeia_threshold = 0.40
                bubble_threshold = 0.50
                panel_threshold = 0.45
            "#,
        )
        .unwrap();

        assert!(matches!(
            config.detection,
            DetectionModel::KoharuLayout3(config)
                if config.accept_dinov3_license
                    && config.text_threshold == Some(0.25)
                    && config.onomatopoeia_threshold == Some(0.40)
                    && config.bubble_threshold == Some(0.50)
                    && config.panel_threshold == Some(0.45)
        ));
    }

    #[test]
    fn round_trips_model_settings_under_their_stage() {
        let config = PipelineConfig {
            detection: DetectionModel::KoharuLayout3(KoharuLayout3Config {
                accept_dinov3_license: true,
                text_threshold: Some(0.25),
                ..Default::default()
            }),
            ocr: OcrModel::HayaiOcr,
            translation: TranslationConfig::default(),
            inpainting: InpaintingModel::LaMa {},
        };
        let document = toml::to_string(&config).unwrap();
        assert!(document.contains("[detection]\nmodel = \"koharu-layout-3\""));
        assert!(document.contains("accept_dinov3_license = true"));
        assert!(document.contains("text_threshold = 0.25"));
        assert!(document.contains("[ocr]\nmodel = \"hayai-ocr\""));
        assert!(document.contains("[translation]"));

        let restored = toml::from_str::<PipelineConfig>(&document).unwrap();
        assert_eq!(restored.ocr, config.ocr);
        assert_eq!(restored.detection, config.detection);
    }
}
