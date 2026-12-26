//! Synchronous system font discovery, lazy bundled-font loading, fallback, and byte caching.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    fmt, fs,
    ops::Range,
    path::PathBuf,
    sync::{Arc, LazyLock, Mutex, OnceLock},
};

use anyhow::{Context, Result, bail};
use fontique::{
    Attributes, Blob, Collection, CollectionOptions, FallbackKey, FontInfoOverride, GenericFamily,
    Language, QueryFamily, QueryFont, QueryStatus, Script, SourceCache,
};
use harfrust::{
    Buffer, Direction, Feature, ShapeOptions, ShapePlan, ShapePlanKey, ShaperFont, Tag,
    font::{Blob as HarfBlob, Variation},
};
use peniko::FontData;
use serde::Deserialize;
use skrifa::{
    MetadataProvider,
    instance::{LocationRef, Size},
    outline::{DrawSettings, OutlinePen},
    raw::TableProvider,
    string::StringId,
};

use crate::script::fontique_scripts;

/// Resolves a pinned Hugging Face dataset file `(repository, revision, filename)`
/// to a local path. Supplied by Python (`huggingface_hub`) in production.
pub type FontResolver = Arc<dyn Fn(&str, &str, &str) -> Result<PathBuf> + Send + Sync>;

const FONT_REPOSITORY: &str = "mayocream/fonts";
// The catalog and every referenced face must come from one immutable snapshot.
const FONT_REVISION: &str = "304901a868bebd5f31f95664a462e5839873d939";
const FONT_INDEX: &str = "index.json";
const FONT_INDEX_SCHEMA: u32 = 3;
const SHAPE_PLAN_CACHE_CAPACITY: usize = 8;
const SYMBOL_FALLBACK_FAMILIES: &[&str] = &[
    "Segoe UI Symbol",
    "Segoe UI Emoji",
    "Noto Sans Symbols 2",
    // Older Noto releases, such as the 20201225 one Debian and Ubuntu package,
    // name the family without the space.
    "Noto Sans Symbols2",
    "Noto Sans Symbols",
    "Noto Color Emoji",
    "Apple Symbols",
    "Apple Color Emoji",
    "Symbola",
    "Arial Unicode MS",
];

fn symbol_fallback_families() -> &'static [String] {
    static FAMILIES: LazyLock<Vec<String>> = LazyLock::new(|| {
        SYMBOL_FALLBACK_FAMILIES
            .iter()
            .map(|family| (*family).to_owned())
            .collect()
    });
    &FAMILIES
}

/// A slice of a font file backing one OpenType table.
struct FontTable(Arc<dyn AsRef<[u8]> + Send + Sync>, Range<usize>);

impl AsRef<[u8]> for FontTable {
    fn as_ref(&self) -> &[u8] {
        &(*self.0).as_ref()[self.1.clone()]
    }
}

/// A resolved face and variable-font instance used by shaping, metrics, and drawing.
#[derive(Clone)]
pub struct Font {
    data: Blob<u8>,
    font_data: Arc<OnceLock<FontData>>,
    index: u32,
    #[cfg(test)]
    family_name: String,
    post_script_name: String,
    synthesis: fontique::Synthesis,
    shaper_font: harfrust::Font,
    shape_plans: Arc<Mutex<VecDeque<Arc<ShapePlan>>>>,
    vertical_forms: Arc<Mutex<HashMap<char, bool>>>,
    normalized_coords: Vec<skrifa::instance::NormalizedCoord>,
    vello_coords: Vec<i16>,
    units_per_em: f32,
    /// Height of the ideographic em-box center above the baseline in font units.
    em_centre: f32,
}

impl fmt::Debug for Font {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Font")
            .field("index", &self.index)
            .field("post_script_name", &self.post_script_name)
            .field("synthesis", &self.synthesis)
            .finish_non_exhaustive()
    }
}

impl Font {
    fn from_query(font: QueryFont, family_name: String) -> Result<Self> {
        let variations = font
            .synthesis
            .variation_settings()
            .iter()
            .map(|(tag, value)| Variation {
                tag: Tag::new(&tag.to_be_bytes()),
                value: *value,
            })
            .collect::<Vec<_>>();
        let skrifa_font = skrifa::FontRef::from_index(font.blob.as_ref(), font.index)
            .context("failed to create Skrifa font reference")?;
        // Shape with OpenType tables only: strip Apple `morx`/`mort` tables so
        // AAT horizontal-by-default subtables cannot substitute vertical forms
        // of `…` or brackets in horizontal text or fight OpenType `vert`.
        let apple = [b"morx", b"mort"].map(skrifa::Tag::new);
        let blob_len = font.blob.as_ref().len();
        let bytes = font.blob.clone().into_raw_parts().0;
        let source: harfrust::font::Source = match apple
            .iter()
            .any(|tag| skrifa_font.table_data(*tag).is_some())
        {
            false => bytes.into(),
            true => {
                let tables: HashMap<Tag, Range<usize>> = skrifa_font
                    .table_directory
                    .table_records()
                    .iter()
                    .filter(|record| !apple.contains(&record.tag()))
                    .filter_map(|record| {
                        let start = record.offset() as usize;
                        let end = start.checked_add(record.length() as usize)?;
                        let tag = Tag::new(&record.tag().into_bytes());
                        (end <= blob_len).then_some((tag, start..end))
                    })
                    .collect();
                let table: Arc<dyn Fn(Tag) -> Option<HarfBlob> + Send + Sync> =
                    Arc::new(move |tag| {
                        let range = tables.get(&tag)?.clone();
                        let table: Arc<dyn AsRef<[u8]> + Send + Sync> =
                            Arc::new(FontTable(bytes.clone(), range));
                        Some(HarfBlob::from(table))
                    });
                table.into()
            }
        };
        let shaper_font = harfrust::Font::new(source, font.index)
            .context("failed to create HarfRust font")?
            .instance_builder()
            .variations(&variations)
            .build();
        let location = skrifa_font
            .axes()
            .location(variations.iter().map(|variation| {
                (
                    skrifa::Tag::new(&variation.tag.into_bytes()),
                    variation.value,
                )
            }));
        let metrics = skrifa_font.metrics(Size::unscaled(), &location);
        let units_per_em = f32::from(metrics.units_per_em).max(1.0);
        let em_centre = skrifa_font
            .os2()
            .ok()
            .map(|os2| (os2.s_typo_ascender(), os2.s_typo_descender()))
            .filter(|&typo| typo != (0, 0))
            .map_or(metrics.ascent + metrics.descent, |(ascent, descent)| {
                f32::from(ascent) + f32::from(descent)
            })
            * 0.5;
        let normalized_coords = location.coords().to_vec();
        let vello_coords = normalized_coords
            .iter()
            .map(|coord| coord.to_bits())
            .collect();
        let post_script_name = skrifa_font
            .localized_strings(StringId::new(6))
            .english_or_first()
            .map(|name| name.to_string())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| family_name.clone());

        Ok(Self {
            data: font.blob,
            font_data: Arc::new(OnceLock::new()),
            index: font.index,
            #[cfg(test)]
            family_name,
            post_script_name,
            synthesis: font.synthesis,
            shaper_font,
            shape_plans: Arc::new(Mutex::new(VecDeque::new())),
            vertical_forms: Arc::new(Mutex::new(HashMap::new())),
            normalized_coords,
            vello_coords,
            units_per_em,
            em_centre,
        })
    }

    /// Distance above the baseline to the center of the ideographic em box at `size`.
    pub(crate) fn em_centre(&self, size: f32) -> f32 {
        self.em_centre * (size / self.units_per_em)
    }

    /// Whether the face provides a drawing vertical form for `ch` via OpenType `vert`.
    pub(crate) fn has_vertical_form(&self, ch: char) -> bool {
        if let Some(&known) = self.vertical_forms.lock().unwrap().get(&ch) {
            return known;
        }
        let Ok(face) = self.skrifa_ref() else {
            return false;
        };
        let Some(horizontal) = face
            .charmap()
            .map(ch)
            .map(|gid| gid.to_u32())
            .filter(|&id| id != 0)
        else {
            self.vertical_forms.lock().unwrap().insert(ch, false);
            return false;
        };
        let features = [Feature::new(Tag::new(b"vert"), 1, ..)];
        let shapes_vertical = |script: Option<harfrust::Script>| {
            let mut buffer = Buffer::new();
            buffer.push_str(ch.encode_utf8(&mut [0; 4]));
            buffer.guess_segment_properties();
            buffer.set_direction(Direction::TopToBottom);
            if let Some(script) = script {
                buffer.set_script(Some(script));
            }
            let plan = self.shape_plan(
                buffer.direction(),
                buffer.script(),
                buffer.language(),
                &features,
            );
            harfrust::shape(
                &ShaperFont::new(&self.shaper_font),
                &mut buffer,
                ShapeOptions::new().plan(Some(&plan)).features(&features),
            )
            .is_ok()
                && buffer.glyph_infos().first().is_some_and(|info| {
                    if info.glyph_id == 0 || info.glyph_id == horizontal {
                        return false;
                    }
                    let gid = skrifa::GlyphId::new(info.glyph_id);
                    let Some(outline) = face.outline_glyphs().get(gid) else {
                        return false;
                    };
                    let mut pen = OutlinePresence::default();
                    outline
                        .draw(
                            DrawSettings::unhinted(Size::new(16.0), self.location()),
                            &mut pen,
                        )
                        .is_ok()
                        && pen.has_ink
                })
        };
        // Check DFLT first; if a CJK face attaches `vert` only under `hani`,
        // check Han too since `shape_script_runs` merges Common into Han.
        let vertical = shapes_vertical(None)
            || shapes_vertical(harfrust::Script::from_iso15924_tag(Tag::new(b"Hani")));
        self.vertical_forms.lock().unwrap().insert(ch, vertical);
        vertical
    }

    pub(crate) fn font_data(&self) -> FontData {
        self.font_data
            .get_or_init(|| FontData::new(self.data.clone(), self.index))
            .clone()
    }

    pub(crate) fn normalized_coords(&self) -> &[i16] {
        &self.vello_coords
    }

    pub(crate) fn location(&self) -> LocationRef<'_> {
        LocationRef::new(&self.normalized_coords)
    }

    pub(crate) fn shaper_font(&self) -> &harfrust::Font {
        &self.shaper_font
    }

    pub(crate) fn shape_plan(
        &self,
        direction: harfrust::Direction,
        script: Option<harfrust::Script>,
        language: Option<&harfrust::Language>,
        features: &[harfrust::Feature],
    ) -> Arc<ShapePlan> {
        let key = ShapePlanKey::new(&self.shaper_font, script, direction)
            .language(language)
            .features(features);
        let mut plans = self.shape_plans.lock().unwrap();
        if let Some(index) = plans.iter().position(|plan| key.matches(plan)) {
            let plan = plans.remove(index).expect("shape plan index must exist");
            plans.push_back(plan.clone());
            return plan;
        }

        let plan = Arc::new(ShapePlan::new(
            &self.shaper_font,
            direction,
            script,
            language,
            features,
        ));
        if plans.len() == SHAPE_PLAN_CACHE_CAPACITY {
            plans.pop_front();
        }
        plans.push_back(plan.clone());
        plan
    }

    pub(crate) fn synthetic_bold(&self) -> bool {
        self.synthesis.embolden()
    }

    pub(crate) fn synthetic_skew(&self) -> Option<f32> {
        self.synthesis.skew()
    }

    pub(crate) fn skrifa_ref(&self) -> Result<skrifa::FontRef<'_>> {
        skrifa::FontRef::from_index(self.data.as_ref(), self.index)
            .context("failed to create Skrifa font reference")
    }

    #[cfg(test)]
    pub fn has_glyph(&self, character: char) -> bool {
        self.skrifa_ref()
            .is_ok_and(|font| font.charmap().map(character).is_some())
    }

    pub(crate) fn covers(&self, text: &str) -> bool {
        self.skrifa_ref().is_ok_and(|font| {
            let charmap = font.charmap();
            text.chars()
                .filter(|character| {
                    !character.is_control()
                        && !character.is_whitespace()
                        && !is_default_ignorable(*character)
                })
                .all(|character| charmap.map(character).is_some())
        })
    }

    #[cfg(test)]
    pub fn family_name(&self) -> &str {
        &self.family_name
    }

    pub fn post_script_name(&self) -> &str {
        &self.post_script_name
    }
}

#[derive(Default)]
struct OutlinePresence {
    has_ink: bool,
}

impl OutlinePen for OutlinePresence {
    fn move_to(&mut self, _x: f32, _y: f32) {}

    fn line_to(&mut self, _x: f32, _y: f32) {
        self.has_ink = true;
    }

    fn quad_to(&mut self, _cx0: f32, _cy0: f32, _x: f32, _y: f32) {
        self.has_ink = true;
    }

    fn curve_to(&mut self, _cx0: f32, _cy0: f32, _cx1: f32, _cy1: f32, _x: f32, _y: f32) {
        self.has_ink = true;
    }

    fn close(&mut self) {}
}

fn is_default_ignorable(character: char) -> bool {
    matches!(
        character as u32,
        0x200C | 0x200D | 0xFE00..=0xFE0F | 0xE0020..=0xE007F | 0xE0100..=0xE01EF
    )
}

pub(crate) fn font_key(font: &Font) -> usize {
    font as *const Font as usize
}

/// Font discovery, matching, fallback, and source caching.
pub struct FontSystem {
    collection: Collection,
    sources: SourceCache,
    resolved: HashMap<ResolveKey, Vec<Font>>,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct ResolveKey {
    families: Vec<String>,
    fallback_families: Vec<String>,
    scripts: Vec<[u8; 4]>,
    language: Option<String>,
}

impl FontSystem {
    #[must_use]
    pub fn new() -> Self {
        Self {
            collection: Collection::new(CollectionOptions::default()),
            sources: SourceCache::new_shared(),
            resolved: HashMap::new(),
        }
    }

    pub(crate) fn resolve_with_fallback_families(
        &mut self,
        families: &[String],
        fallback_families: &[String],
        scripts: &[Script],
        language: Option<&str>,
    ) -> Result<Vec<Font>> {
        let language = language.and_then(|tag| Language::parse(tag).ok());
        let scripts = if scripts.is_empty() {
            &[Script::from_bytes(*b"Latn")][..]
        } else {
            scripts
        };
        let key = ResolveKey {
            families: families.to_vec(),
            fallback_families: fallback_families.to_vec(),
            scripts: scripts.iter().map(|script| script.to_bytes()).collect(),
            language: language
                .as_ref()
                .map(|language| language.as_str().to_owned()),
        };
        if let Some(fonts) = self.resolved.get(&key) {
            return Ok(fonts.clone());
        }
        let attributes = Attributes::default();
        let mut seen = HashSet::new();
        let mut resolved = Vec::new();

        for &script in scripts {
            let mut candidates = Vec::new();
            {
                let mut query = self.collection.query(&mut self.sources);
                if families.is_empty() {
                    query.set_families([QueryFamily::Generic(GenericFamily::SansSerif)]);
                } else {
                    query.set_families(
                        families
                            .iter()
                            .map(|family| QueryFamily::Named(family.as_str())),
                    );
                }
                query.set_attributes(attributes);
                query.set_fallbacks(FallbackKey::new(script, language.as_ref()));
                query.matches_with(|font| {
                    candidates.push(font.clone());
                    QueryStatus::Continue
                });
            }
            if fallback_families.iter().any(|fallback| {
                !families
                    .iter()
                    .any(|family| family.eq_ignore_ascii_case(fallback))
            }) {
                let mut query = self.collection.query(&mut self.sources);
                query.set_families(
                    fallback_families
                        .iter()
                        .filter(|fallback| {
                            !families
                                .iter()
                                .any(|family| family.eq_ignore_ascii_case(fallback))
                        })
                        .map(|family| QueryFamily::Named(family.as_str())),
                );
                query.set_attributes(attributes);
                query.matches_with(|font| {
                    candidates.push(font.clone());
                    QueryStatus::Continue
                });
            }

            for candidate in candidates {
                if !seen.insert((candidate.blob.id(), candidate.index)) {
                    continue;
                }
                let family_name = self
                    .collection
                    .family_name(candidate.family.0)
                    .unwrap_or("Unknown")
                    .to_owned();
                resolved.push(Font::from_query(candidate, family_name)?);
            }
        }

        if resolved.is_empty() && !families.is_empty() {
            resolved = self.resolve_with_fallback_families(
                &[],
                fallback_families,
                scripts,
                language.as_ref().map(Language::as_str),
            )?;
        }
        if resolved.is_empty() {
            bail!("no usable fonts are installed");
        }
        if self.resolved.len() >= 256 {
            self.resolved.clear();
        }
        self.resolved.insert(key, resolved.clone());
        Ok(resolved)
    }

    #[cfg(test)]
    pub fn query_family(&mut self, family: &str) -> Result<Font> {
        self.resolve_with_fallback_families(
            &[family.to_owned()],
            &[],
            &[Script::from_bytes(*b"Latn")],
            None,
        )?
        .into_iter()
        .find(|font| font.family_name().eq_ignore_ascii_case(family))
        .with_context(|| format!("no font found for family {family:?}"))
    }

    #[cfg(test)]
    pub fn first_font(&mut self) -> Result<Font> {
        self.resolve_with_fallback_families(&[], &[], &[Script::from_bytes(*b"Latn")], None)?
            .into_iter()
            .next()
            .context("no usable fonts are installed")
    }
}

impl Default for FontSystem {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) struct Fonts {
    system: OnceLock<Mutex<FontSystem>>,
    bundled: Mutex<HashMap<String, Option<Font>>>,
    resolver: Option<FontResolver>,
}

impl Fonts {
    pub(crate) fn with_resolver(resolver: Option<FontResolver>) -> Self {
        Self {
            system: OnceLock::new(),
            bundled: Mutex::new(HashMap::new()),
            resolver,
        }
    }

    pub(crate) fn resolve(
        &self,
        theme_families: &[String],
        text: &str,
        language: Option<&str>,
    ) -> Result<Vec<Font>> {
        let mut families: Vec<String> = Vec::with_capacity(theme_families.len() + 1);
        for family in theme_families {
            if !families
                .iter()
                .any(|value| value.eq_ignore_ascii_case(family))
            {
                families.push(family.clone());
            }
        }
        if !families
            .iter()
            .any(|family| family.eq_ignore_ascii_case("Arial"))
        {
            families.push("Arial".to_owned());
        }

        let system = self
            .system
            .get()
            .context("font system was not prepared before shaping")?;
        let bundled = families
            .first()
            .filter(|family| {
                system
                    .lock()
                    .unwrap()
                    .collection
                    .family_by_name(family)
                    .is_none()
            })
            .and_then(|family| {
                self.bundled
                    .lock()
                    .unwrap()
                    .get(&family.trim().to_lowercase())
                    .cloned()
                    .flatten()
            });

        let mut resolved = system.lock().unwrap().resolve_with_fallback_families(
            &families,
            symbol_fallback_families(),
            &fontique_scripts(text),
            language,
        )?;
        if let Some(font) = bundled {
            resolved.retain(|candidate| {
                candidate.data.id() != font.data.id() || candidate.index != font.index
            });
            resolved.insert(0, font);
        }
        Ok(resolved)
    }

    pub(crate) fn prepare(&self, primary_family: Option<&str>) -> Result<()> {
        let system = self.system.get_or_init(|| Mutex::new(FontSystem::new()));
        let Some(family) = primary_family else {
            return Ok(());
        };
        if system
            .lock()
            .unwrap()
            .collection
            .family_by_name(family)
            .is_some()
        {
            return Ok(());
        }
        let key = family.trim().to_lowercase();
        let mut bundled = self.bundled.lock().unwrap();
        if bundled.contains_key(&key) {
            return Ok(());
        }
        let Some(index_path) = self.resolve_asset(FONT_INDEX)? else {
            bundled.insert(key, None);
            return Ok(());
        };
        let bytes = fs::read(&index_path)
            .with_context(|| format!("failed to read {}", index_path.display()))?;
        let index: CatalogIndex =
            serde_json::from_slice(&bytes).context("invalid bundled font index")?;
        if index.schema_version != FONT_INDEX_SCHEMA {
            bail!(
                "unsupported bundled font index schema {}",
                index.schema_version
            );
        }
        let Some(face) = select_catalog_face(&index, family) else {
            bundled.insert(key, None);
            return Ok(());
        };
        let Some(font_path) = self.resolve_asset(&face.file_name)? else {
            bundled.insert(key, None);
            return Ok(());
        };
        let data = fs::read(&font_path)
            .with_context(|| format!("failed to read {}", font_path.display()))?;
        let font = font_from_blob(
            Blob::from(data),
            &face,
            Attributes {
                weight: fontique::FontWeight::new(f32::from(face.weight)),
                style: face.style.into(),
                ..Attributes::default()
            },
        )?;
        bundled.insert(key, Some(font));
        Ok(())
    }

    fn resolve_asset(&self, filename: &str) -> Result<Option<PathBuf>> {
        let Some(resolver) = self.resolver.as_ref() else {
            return Ok(None);
        };
        Ok(Some(resolver(FONT_REPOSITORY, FONT_REVISION, filename)?))
    }
}

fn font_from_blob(blob: Blob<u8>, face: &SelectedFace, attributes: Attributes) -> Result<Font> {
    let mut collection = Collection::new(CollectionOptions {
        shared: false,
        system_fonts: false,
    });
    if collection
        .register_fonts(
            blob,
            Some(FontInfoOverride {
                family_name: Some(&face.family_name),
                ..FontInfoOverride::default()
            }),
        )
        .is_empty()
    {
        bail!("font file {:?} contained no usable faces", face.file_name);
    }
    let mut sources = SourceCache::new(Default::default());
    let mut candidates = Vec::new();
    let mut query = collection.query(&mut sources);
    query.set_families([QueryFamily::Named(&face.family_name)]);
    query.set_attributes(attributes);
    query.matches_with(|font| {
        candidates.push(font.clone());
        QueryStatus::Continue
    });
    let mut fallback = None;
    for candidate in candidates {
        let font = Font::from_query(candidate, face.family_name.clone())?;
        if font
            .post_script_name()
            .eq_ignore_ascii_case(&face.post_script_name)
        {
            return Ok(font);
        }
        fallback.get_or_insert(font);
    }
    fallback.with_context(|| format!("could not load bundled font {:?}", face.family_name))
}

struct SelectedFace {
    family_name: String,
    file_name: String,
    post_script_name: String,
    weight: u16,
    style: CatalogStyle,
}

fn select_catalog_face(index: &CatalogIndex, name: &str) -> Option<SelectedFace> {
    let wanted = name.trim();
    let family = index
        .families
        .iter()
        .find(|f| f.family_name.trim().eq_ignore_ascii_case(wanted))?;
    family
        .weights
        .iter()
        .flat_map(|w| {
            w.fonts.iter().map(move |font| SelectedFace {
                family_name: family.family_name.clone(),
                file_name: font.file_name.clone(),
                post_script_name: font.postscript_name.clone(),
                weight: w.weight,
                style: font.style,
            })
        })
        .min_by_key(|face| {
            (
                face.style != CatalogStyle::Normal,
                face.weight.abs_diff(400),
            )
        })
}

#[derive(Deserialize)]
struct CatalogIndex {
    schema_version: u32,
    families: Vec<CatalogFamily>,
}

#[derive(Deserialize)]
struct CatalogFamily {
    family_name: String,
    weights: Vec<CatalogWeight>,
}

#[derive(Deserialize)]
struct CatalogWeight {
    weight: u16,
    fonts: Vec<CatalogFont>,
}

#[derive(Deserialize)]
struct CatalogFont {
    file_name: String,
    postscript_name: String,
    style: CatalogStyle,
}

#[derive(Clone, Copy, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
enum CatalogStyle {
    Normal,
    Italic,
    Oblique,
}

impl From<CatalogStyle> for fontique::FontStyle {
    fn from(value: CatalogStyle) -> Self {
        match value {
            CatalogStyle::Normal => Self::Normal,
            CatalogStyle::Italic => Self::Italic,
            CatalogStyle::Oblique => Self::Oblique(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_selects_regular_face() {
        let index = serde_json::from_str::<CatalogIndex>(
            r#"{
                "schema_version": 3,
                "families": [{
                    "family_name": "Example Sans",
                    "weights": [
                        {
                            "weight": 700,
                            "fonts": [{
                                "file_name": "ExampleSans-Bold.ttf",
                                "postscript_name": "ExampleSans-Bold",
                                "style": "normal"
                            }]
                        },
                        {
                            "weight": 400,
                            "fonts": [{
                                "file_name": "ExampleSans.ttf",
                                "postscript_name": "ExampleSans-Regular",
                                "style": "normal"
                            }]
                        }
                    ]
                }]
            }"#,
        )
        .expect("the index fixture must deserialize");

        let face = select_catalog_face(&index, "example sans")
            .expect("family must match case-insensitively");
        assert_eq!(face.file_name, "ExampleSans.ttf");
    }
}
