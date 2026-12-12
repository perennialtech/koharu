//! SHA-256 digests for the 3840×2074 fixtures credited in the workspace README.
//! - image_4k.jpg  1b6c0a50f8a4a5101d745bda7ee311abb3f4ee011433c71f83e71a9f718eec7a
//! - mask_4k.png   53f772430d81b5ded3f0b243641b5595d921c37da3fd8f026036090a98d5bb57

use std::{hint::black_box, path::PathBuf, time::Duration};

use anyhow::Result;
use criterion::Criterion;
use koharu_ml::lama::{InpaintRequest, LaMa};

#[tokio::main]
async fn main() -> Result<()> {
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("benches")
        .join("fixtures")
        .join("inpaint");
    let image_path = fixtures.join("image_4k.jpg");
    let mask_path = fixtures.join("mask_4k.png");

    let image = image::open(&image_path)?;
    let mask = image::open(&mask_path)?.to_luma8();

    koharu_ml::init(&[koharu_ml::Feature::Torch]).await?;
    let model = LaMa::load(koharu_ml::Device::default()).await?;
    let config = InpaintRequest::default();

    let mut criterion = Criterion::default()
        .sample_size(10)
        .warm_up_time(Duration::from_secs(3))
        .measurement_time(Duration::from_secs(10))
        .configure_from_args();

    criterion.bench_function("lama/inference/3840x2074", |bencher| {
        bencher.iter(|| {
            let output = model
                .inference(black_box(&image), black_box(&mask), black_box(&config))
                .expect("LaMa inference failed");
            black_box(output);
        });
    });
    criterion.final_summary();

    Ok(())
}
