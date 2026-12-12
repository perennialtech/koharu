use std::sync::Arc;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::Scope;
use koharu_scene::EntityId;
use koharu_translator::{Language, Provider};

#[derive(Clone, Debug)]
pub struct InpaintingMask {
    pub page: EntityId,
    pub png: Arc<[u8]>,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "operation", rename_all = "snake_case")]
pub enum Operation {
    #[default]
    Full,
    Through {
        stage: Stage,
    },
    Only {
        stage: Stage,
    },
    Stages {
        stages: Vec<Stage>,
    },
}

impl Operation {
    pub(crate) fn stages(&self) -> Result<Vec<Stage>> {
        let stages = match self {
            Self::Full => Stage::ALL.to_vec(),
            Self::Through { stage } => {
                let mut stages = vec![*stage];
                let mut current = *stage;
                while let Some(required) = current.prerequisite() {
                    stages.push(required);
                    current = required;
                }
                stages.reverse();
                stages
            }
            Self::Only { stage } => vec![*stage],
            Self::Stages { stages } => Stage::ALL
                .into_iter()
                .filter(|stage| stages.contains(stage))
                .collect(),
        };
        if stages.is_empty() {
            bail!("at least one pipeline stage must be selected");
        }
        Ok(stages)
    }
}

/// Translation choices scoped to one request without reloading the pipeline.
#[derive(Clone, Debug)]
pub struct RequestTranslation {
    pub target_language: Language,
    /// Optional guidance for engines that can follow it.
    pub instructions: Option<String>,
    /// Replaces the configured engine order for this request.
    pub engines: Option<Vec<Provider>>,
}

#[derive(Clone, Default)]
pub struct Request {
    pub operation: Operation,
    pub scope: Scope,
    pub stop: StopToken,
    pub progress: Option<ProgressSink>,
    pub inpainting_mask: Option<InpaintingMask>,
    pub translation: Option<RequestTranslation>,
}

#[derive(Clone, Default)]
pub struct StopToken(tokio::sync::watch::Sender<bool>);

impl StopToken {
    pub fn stop(&self) {
        self.0.send_replace(true);
    }

    #[must_use]
    pub fn stopped(&self) -> bool {
        *self.0.borrow()
    }

    pub async fn cancelled(&self) {
        let mut receiver = self.0.subscribe();
        receiver
            .wait_for(|&stopped| stopped)
            .await
            .expect("the stop token holds the sender");
    }
}

#[derive(
    Clone,
    Copy,
    Debug,
    Deserialize,
    Eq,
    Hash,
    Ord,
    PartialEq,
    PartialOrd,
    Serialize,
    strum::Display,
    strum::EnumIter,
    strum::EnumString,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case", ascii_case_insensitive)]
pub enum Stage {
    Detection,
    Ocr,
    Translation,
    Inpainting,
}

impl Stage {
    pub const ALL: [Self; 4] = [
        Self::Detection,
        Self::Ocr,
        Self::Translation,
        Self::Inpainting,
    ];

    pub(crate) fn prerequisite(self) -> Option<Self> {
        match self {
            Self::Detection => None,
            Self::Ocr | Self::Inpainting => Some(Self::Detection),
            Self::Translation => Some(Self::Ocr),
        }
    }
}

#[derive(Clone, Debug)]
pub enum Progress {
    Started {
        pages: Vec<EntityId>,
        stages: Vec<Stage>,
    },
    Loading {
        page: EntityId,
        stage: Stage,
        model: String,
    },
    Running {
        page: EntityId,
        stage: Stage,
        model: String,
    },
    Finished {
        page: EntityId,
        stage: Stage,
        model: String,
        elapsed: std::time::Duration,
    },
    Skipped {
        page: EntityId,
        stage: Stage,
    },
}

pub type ProgressSink = Arc<dyn Fn(Progress) + Send + Sync>;

impl Request {
    pub(crate) fn emit(&self, event: Progress) {
        if let Some(sink) = &self.progress {
            sink(event);
        }
    }
}
