//! Object detection with an Ultralytics YOLO26 model exported to ONNX.
//!
//! Load a model with [`YoloDetector::new`] and run detection on a JPEG image with
//! [`YoloDetector::detect_jpeg`]. Detections are returned as bounding boxes in the
//! original image's pixel coordinate space.

use std::path::Path;

use ort::session::Session;

mod post_process;
mod pre_process;

/// Input resolution used when the model declares neither static input dimensions
/// nor an `imgsz` hint. 640 is the Ultralytics default.
const DEFAULT_INPUT_SIZE: u32 = 640;

/// A loaded, ready-to-run YOLO26 ONNX detection model.
pub struct YoloDetector {
    session: Session,
    /// Class names indexed by class id, read from the model's `names` metadata.
    class_names: Vec<String>,
    /// Expected input resolution as `(width, height)` in pixels, read from the model.
    input_size: (u32, u32),
}

impl YoloDetector {
    /// Loads a YOLO26 model from an ONNX file.
    ///
    /// On Linux/Windows the CUDA execution provider is requested best-effort and
    /// falls back to CPU when no GPU is present. macOS runs on CPU: Apple's CoreML
    /// provider mis-runs this model's end-to-end head (its gather/top-k ops), so
    /// it is deliberately not used.
    ///
    /// The file must contain a valid, trained YOLO26 detection model exported with
    /// the end-to-end (NMS-free) head.
    pub fn new(onnx_file: impl AsRef<Path>) -> Result<Self, Error> {
        let mut builder = Session::builder()?;
        #[cfg(target_os = "linux")]
        {
            builder = builder.with_execution_providers([ort::ep::CUDA::default().build()])?;
        }
        let session = builder.commit_from_file(onnx_file)?;
        let class_names = read_class_names(&session)?;
        let input_size = read_input_size(&session);
        Ok(YoloDetector {
            session,
            class_names,
            input_size,
        })
    }

    /// Runs detection on a JPEG-encoded image, returning every detection above the
    /// confidence threshold in original-image pixel coordinates.
    pub fn detect_jpeg(&mut self, image: &[u8]) -> Result<DetectionList, Error> {
        let (input_w, input_h) = self.input_size;
        let (letterbox, input) = pre_process::process_jpeg(image, input_w, input_h)?;
        let outputs = self.session.run(ort::inputs![input])?;
        post_process::process_outputs(&outputs, &letterbox, &self.class_names)
    }
}

/// Determines the model's expected input resolution as `(width, height)`.
/// Prefers the input tensor's static spatial dimensions; falls back to the
/// Ultralytics `imgsz` metadata, then to a [`DEFAULT_INPUT_SIZE`] square, for
/// models exported with dynamic input dimensions.
fn read_input_size(session: &Session) -> (u32, u32) {
    input_size_from_shape(session)
        .or_else(|| input_size_from_metadata(session))
        .unwrap_or((DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE))
}

/// Reads `(width, height)` from the first input's `NCHW` shape, when both spatial
/// dimensions are statically known. Dynamic dimensions are reported as `-1`, in
/// which case this returns `None`.
fn input_size_from_shape(session: &Session) -> Option<(u32, u32)> {
    let shape = session.inputs().first()?.dtype().tensor_shape()?;
    if shape.len() != 4 {
        return None;
    }
    let (h, w) = (shape[2], shape[3]);
    (w > 0 && h > 0).then_some((w as u32, h as u32))
}

/// Reads `(width, height)` from the Ultralytics `imgsz` metadata, stored as a
/// `[height, width]` list such as `[640, 640]`.
fn input_size_from_metadata(session: &Session) -> Option<(u32, u32)> {
    let raw = session.metadata().ok()?.custom("imgsz")?;
    let mut dims = raw
        .trim_matches(['[', ']'])
        .split(',')
        .filter_map(|d| d.trim().parse::<u32>().ok());
    let h = dims.next()?;
    let w = dims.next().unwrap_or(h);
    Some((w, h))
}

/// Reads the ordered class-name list from the model's `names` metadata entry.
/// Returns an empty list when the entry is absent, in which case detections fall
/// back to reporting the numeric class id.
fn read_class_names(session: &Session) -> Result<Vec<String>, Error> {
    let Some(raw) = session.metadata()?.custom("names") else {
        return Ok(Vec::new());
    };
    Ok(parse_names(&raw))
}

/// Parses the Ultralytics `names` metadata, stored as a Python-style dict literal
/// such as `{0: 'turtlebot', 1: 'jackal'}`, into a list ordered by class id.
/// Assumes ids are contiguous from 0, as Ultralytics always exports them.
fn parse_names(raw: &str) -> Vec<String> {
    let mut by_id: Vec<(usize, String)> = raw
        .trim_matches(['{', '}'])
        .split(',')
        .filter_map(|entry| {
            let (id, name) = entry.split_once(':')?;
            let id = id.trim().parse::<usize>().ok()?;
            let name = name.trim().trim_matches(['\'', '"']).to_string();
            Some((id, name))
        })
        .collect();
    by_id.sort_by_key(|(id, _)| *id);
    by_id.into_iter().map(|(_, name)| name).collect()
}

/// The detections found in a single image, ordered by descending confidence (as
/// emitted by the model's end-to-end head). Dereferences to a `[Detection]` slice.
#[derive(Debug, Clone)]
pub struct DetectionList(Vec<Detection>);

impl std::ops::Deref for DetectionList {
    type Target = [Detection];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// A single detected object. All box coordinates are in pixels in the original
/// (pre-letterbox) image's coordinate space.
#[derive(Debug, Clone)]
pub struct Detection {
    /// Class name from the model metadata, or the numeric class id as a string if
    /// no name is available.
    pub class: String,
    /// Detection confidence in `0.0..=1.0`.
    pub confidence: f64,
    /// X coordinate of the box centre, in original-image pixels.
    pub x_centre: f64,
    /// Y coordinate of the box centre, in original-image pixels.
    pub y_centre: f64,
    /// Box width in original-image pixels.
    pub width: f64,
    /// Box height in original-image pixels.
    pub height: f64,
}

#[derive(thiserror::Error, Debug)]
#[error("yolo-detection error: {0}")]
pub struct Error(String);

impl<T> From<ort::Error<T>> for Error {
    fn from(e: ort::Error<T>) -> Self {
        Error(e.to_string())
    }
}

impl From<image::ImageError> for Error {
    fn from(e: image::ImageError) -> Self {
        Error(e.to_string())
    }
}
