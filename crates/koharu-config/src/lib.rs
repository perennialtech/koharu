//! Startup settings from the independently owned sections of ~/.koharu/config.toml.

use std::{fs, io::ErrorKind, path::Path};

use anyhow::{Context, Result};
use serde::de::DeserializeOwned;

/// Loads one top-level section. Each consumer owns its Serde defaults.
pub fn load<T: Default + DeserializeOwned>(section: &str) -> Result<T> {
    let home = dirs::home_dir().context("could not determine the home directory")?;
    read_section(&home.join(".koharu/config.toml"), section)
}

fn read_section<T: Default + DeserializeOwned>(path: &Path, section: &str) -> Result<T> {
    let content = match fs::read_to_string(path) {
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(T::default()),
        result => result.with_context(|| format!("failed to read {}", path.display()))?,
    };
    let mut document: toml::Table =
        toml::from_str(&content).with_context(|| format!("failed to parse {}", path.display()))?;
    match document.remove(section) {
        Some(value) => value.try_into().with_context(|| {
            format!(
                "failed to deserialize section {section} from {}",
                path.display()
            )
        }),
        None => Ok(T::default()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Debug, Deserialize, Eq, PartialEq)]
    #[serde(default)]
    struct HttpConfig {
        connect_timeout: u64,
        read_timeout: u64,
    }

    impl Default for HttpConfig {
        fn default() -> Self {
            Self {
                connect_timeout: 20,
                read_timeout: 300,
            }
        }
    }

    #[test]
    fn reads_partial_sections_and_reports_invalid_settings() {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("config.toml");
        assert_eq!(
            read_section::<HttpConfig>(&file, "http").unwrap(),
            HttpConfig::default()
        );
        fs::write(&file, "[plugin]\nenabled = true\n").unwrap();
        assert_eq!(
            read_section::<HttpConfig>(&file, "http").unwrap(),
            HttpConfig::default()
        );
        fs::write(&file, "[http]\nconnect_timeout = 45\n").unwrap();
        assert_eq!(
            read_section::<HttpConfig>(&file, "http").unwrap(),
            HttpConfig {
                connect_timeout: 45,
                read_timeout: 300
            }
        );
        fs::write(&file, "[http]\nread_timeout = 'invalid'\n").unwrap();
        assert!(read_section::<HttpConfig>(&file, "http").is_err());
    }
}
