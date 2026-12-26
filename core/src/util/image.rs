#[cfg(feature = "std")]
use std::path::Path;

use image::{DynamicImage, ImageError, ImageReader};

use crate::{
    math::{Color3, Color3f, Color4, Color4f},
    util::{Buf2, Dims},
};

impl Buf2<Color3> {
    #[cfg(feature = "std")]
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ImageError> {
        Ok(Self::from_image(&ImageReader::open(path)?.decode()?))
    }

    pub fn from_image(img: &DynamicImage) -> Self {
        let img = &img.to_rgb8();
        let (w, h) = img.dimensions();
        Buf2::new_from(Dims(w, h), img.pixels().map(|rgb| rgb.0.into()))
    }
}

impl Buf2<Color4> {
    #[cfg(feature = "std")]
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ImageError> {
        Ok(Self::from_image(&ImageReader::open(path)?.decode()?))
    }

    pub fn from_image(img: &DynamicImage) -> Self {
        let img = &img.to_rgba8();
        let (w, h) = img.dimensions();
        Buf2::new_from(Dims(w, h), img.pixels().map(|rgba| rgba.0.into()))
    }
}

impl Buf2<Color3f> {
    #[cfg(feature = "std")]
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ImageError> {
        Ok(Self::from_image(&ImageReader::open(path)?.decode()?))
    }

    pub fn from_image(img: &DynamicImage) -> Self {
        let img = &img.to_rgb32f();
        let (w, h) = img.dimensions();
        Buf2::new_from(Dims(w, h), img.pixels().map(|rgb| rgb.0.into()))
    }
}

impl Buf2<Color4f> {
    #[cfg(feature = "std")]
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ImageError> {
        Ok(Self::from_image(&ImageReader::open(path)?.decode()?))
    }

    pub fn from_image(img: &DynamicImage) -> Self {
        let img = &img.to_rgba32f();
        let (w, h) = img.dimensions();
        Buf2::new_from(Dims(w, h), img.pixels().map(|rgba| rgba.0.into()))
    }
}
