use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use strum::{Display, EnumIter, EnumProperty, EnumString, VariantArray};

// Language catalog ported from:
// https://github.com/koharu-rs/koharu/blob/f4ce03999ed1ae2faaec938dd52c2f41a87d03d9/crates/koharu-llm/src/language.rs
macro_rules! languages {
    ($($variant:ident => $name:literal, $tag:literal $(, $alias:literal)*;)+) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display, EnumString, EnumIter, EnumProperty, VariantArray)]
        #[strum(ascii_case_insensitive)]
        pub enum Language {
            $(
                #[strum(to_string = $name, serialize = $tag, $(serialize = $alias,)* props(tag = $tag))]
                $variant,
            )+
        }
    };
}

languages! {
    ChineseSimplified => "Simplified Chinese", "zh-CN", "zh", "zh-Hans";
    English => "English", "en-US", "en";
    French => "French", "fr-FR", "fr";
    Portuguese => "Portuguese", "pt-PT", "pt";
    BrazilianPortuguese => "Brazilian Portuguese", "pt-BR";
    Spanish => "Spanish", "es-ES", "es";
    Japanese => "Japanese", "ja-JP", "ja";
    Turkish => "Turkish", "tr-TR", "tr";
    Russian => "Russian", "ru-RU", "ru";
    Arabic => "Arabic", "ar-SA", "ar";
    Korean => "Korean", "ko-KR", "ko";
    Thai => "Thai", "th-TH", "th";
    Italian => "Italian", "it-IT", "it";
    German => "German", "de-DE", "de";
    Vietnamese => "Vietnamese", "vi-VN", "vi";
    Malay => "Malay", "ms-MY", "ms";
    Indonesian => "Indonesian", "id-ID", "id";
    Filipino => "Filipino", "fil-PH", "fil", "tl";
    Hindi => "Hindi", "hi-IN", "hi";
    ChineseTraditional => "Traditional Chinese", "zh-TW", "zh-Hant";
    Polish => "Polish", "pl-PL", "pl";
    Czech => "Czech", "cs-CZ", "cs";
    Dutch => "Dutch", "nl-NL", "nl";
    Khmer => "Khmer", "km-KH", "km";
    Burmese => "Burmese", "my-MM", "my";
    Persian => "Persian", "fa-IR", "fa";
    Gujarati => "Gujarati", "gu-IN", "gu";
    Urdu => "Urdu", "ur-PK", "ur";
    Telugu => "Telugu", "te-IN", "te";
    Marathi => "Marathi", "mr-IN", "mr";
    Hebrew => "Hebrew", "he-IL", "he";
    Bengali => "Bengali", "bn-BD", "bn";
    Bulgarian => "Bulgarian", "bg-BG", "bg";
    Tamil => "Tamil", "ta-IN", "ta";
    Ukrainian => "Ukrainian", "uk-UA", "uk";
    Tibetan => "Tibetan", "bo-CN", "bo";
    Kazakh => "Kazakh", "kk-KZ", "kk";
    Mongolian => "Mongolian", "mn-MN", "mn";
    Uyghur => "Uyghur", "ug-CN", "ug";
    Cantonese => "Cantonese", "yue-HK", "yue";
    Belarusian => "Belarusian", "be-BY", "be";
    Hungarian => "Hungarian", "hu-HU", "hu";
}

impl Language {
    pub const ALL: &'static [Self] = Self::VARIANTS;

    pub(crate) fn primary(self) -> &'static str {
        let tag = self.tag();
        tag.split_once('-').map_or(tag, |(language, _)| language)
    }

    #[must_use]
    pub fn tag(self) -> &'static str {
        self.get_str("tag").expect("every language has a tag")
    }
}

impl Serialize for Language {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.tag())
    }
}

impl<'de> Deserialize<'de> for Language {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        String::deserialize(deserializer)?
            .parse()
            .map_err(de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_names_tags_and_aliases() {
        assert_eq!("zh".parse(), Ok(Language::ChineseSimplified));
        assert_eq!(
            "Traditional Chinese".parse(),
            Ok(Language::ChineseTraditional)
        );
        assert_eq!("TL".parse(), Ok(Language::Filipino));
        assert!("not-a-language".parse::<Language>().is_err());
    }

    #[test]
    fn serde_uses_canonical_tags() {
        assert_eq!(
            serde_json::to_string(&Language::Japanese).unwrap(),
            "\"ja-JP\""
        );
        assert_eq!(
            serde_json::from_str::<Language>("\"ja\"").unwrap(),
            Language::Japanese
        );
    }
}
