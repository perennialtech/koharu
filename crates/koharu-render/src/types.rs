//! Shared geometry, typography, and scene input types.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Bounds {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Bounds {
    #[must_use]
    pub fn corners(self) -> [(f32, f32); 4] {
        let (right, bottom) = (self.x + self.width, self.y + self.height);
        [
            (self.x, self.y),
            (right, self.y),
            (right, bottom),
            (self.x, bottom),
        ]
    }
}

/// Inline-axis alignment within a text layout box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextAlign {
    #[default]
    Left,
    Center,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextDirection {
    Horizontal,
    Vertical,
    #[default]
    Auto,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PanelInput {
    pub points: Vec<[f64; 2]>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BubbleInput {
    pub id: usize,
    pub points: Vec<[f64; 2]>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TypographyInput {
    pub size: Option<f32>,
    pub color: Option<[u8; 4]>,
    pub stroke_color: Option<[u8; 4]>,
    pub stroke_width: Option<f32>,
    pub writing_mode: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextInput {
    pub points: Vec<[f64; 2]>,
    pub bubble_id: Option<usize>,
    #[serde(default)]
    pub source: String,
    pub translation: Option<String>,
    pub target_language: Option<String>,
    pub direction: Option<String>,
    pub typography: Option<TypographyInput>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RenderSceneInput {
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub panels: Vec<PanelInput>,
    #[serde(default)]
    pub bubbles: Vec<BubbleInput>,
    #[serde(default)]
    pub texts: Vec<TextInput>,
}
