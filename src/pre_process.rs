//! JPEG decoding and letterbox pre-processing.
//!
//! The model expects an `NCHW`, RGB, `0.0..=1.0` normalised tensor at the model's
//! input resolution. Images are resized preserving aspect ratio and padded with
//! neutral grey to fill the target rectangle ("letterboxing"), and the transform
//! is captured in a [`Letterbox`] so detections can later be mapped back to
//! original-image coordinates.

use image::RgbImage;
use image::imageops::FilterType;
use ort::value::Tensor;

use crate::Error;

/// Neutral grey used to pad the letterbox. Matches the value Ultralytics pads
/// with during training, so the border looks the same to the model.
const PAD_VALUE: u8 = 114;

/// Geometry of the letterbox transform applied to one image, retained so boxes in
/// model-input space can be mapped back to original-image pixel coordinates.
pub struct Letterbox {
    /// Uniform resize factor applied to the original image (model_px / original_px).
    scale: f32,
    /// Padding added to the left edge of the canvas, in model pixels.
    pad_x: f32,
    /// Padding added to the top edge of the canvas, in model pixels.
    pad_y: f32,
    /// Original image width in pixels, used to clamp mapped coordinates.
    orig_w: f32,
    /// Original image height in pixels, used to clamp mapped coordinates.
    orig_h: f32,
}

impl Letterbox {
    /// Maps a point from model-input space back to original-image pixels, clamped
    /// to the image bounds.
    pub fn to_original(&self, x: f32, y: f32) -> (f32, f32) {
        let ox = ((x - self.pad_x) / self.scale).clamp(0.0, self.orig_w);
        let oy = ((y - self.pad_y) / self.scale).clamp(0.0, self.orig_h);
        (ox, oy)
    }
}

/// Decodes a JPEG image and builds the model input tensor via a letterbox resize
/// onto an `input_w` x `input_h` canvas. Returns the [`Letterbox`] geometry
/// together with an `NCHW`, RGB, `0.0..=1.0` normalised `f32` tensor of shape
/// `[1, 3, input_h, input_w]`.
pub fn process_jpeg(
    jpeg_img: &[u8],
    input_w: u32,
    input_h: u32,
) -> Result<(Letterbox, Tensor<f32>), Error> {
    let img = image::load_from_memory_with_format(jpeg_img, image::ImageFormat::Jpeg)?.to_rgb8();
    let (orig_w, orig_h) = img.dimensions();
    let scale = (input_w as f32 / orig_w as f32).min(input_h as f32 / orig_h as f32);
    let new_w = (orig_w as f32 * scale).round() as u32;
    let new_h = (orig_h as f32 * scale).round() as u32;
    // Centre the resized image; pad the remainder symmetrically (floor split).
    let pad_x = (input_w - new_w) / 2;
    let pad_y = (input_h - new_h) / 2;
    let resized = image::imageops::resize(&img, new_w, new_h, FilterType::Triangle);
    let mut canvas = RgbImage::from_pixel(input_w, input_h, image::Rgb([PAD_VALUE; 3]));
    image::imageops::overlay(&mut canvas, &resized, pad_x as i64, pad_y as i64);
    let tensor = to_nchw_tensor(&canvas)?;
    let letterbox = Letterbox {
        scale,
        pad_x: pad_x as f32,
        pad_y: pad_y as f32,
        orig_w: orig_w as f32,
        orig_h: orig_h as f32,
    };
    Ok((letterbox, tensor))
}

/// Packs an RGB canvas into a normalised `NCHW` tensor: three contiguous channel
/// planes (R, then G, then B), each `width * height` values in `0.0..=1.0`.
fn to_nchw_tensor(canvas: &RgbImage) -> Result<Tensor<f32>, Error> {
    let (width, height) = canvas.dimensions();
    let plane = (width * height) as usize;
    let mut data = vec![0f32; 3 * plane];
    for (x, y, pixel) in canvas.enumerate_pixels() {
        let i = (y * width + x) as usize;
        data[i] = pixel[0] as f32 / 255.0;
        data[plane + i] = pixel[1] as f32 / 255.0;
        data[2 * plane + i] = pixel[2] as f32 / 255.0;
    }
    let shape = [1usize, 3, height as usize, width as usize];
    Ok(Tensor::from_array((shape, data))?)
}
