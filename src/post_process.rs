//! Decoding of the model's end-to-end detection output into [`Detection`]s.
//!
//! YOLO26 is exported with an end-to-end (NMS-free) head, so `output0` already
//! holds the final, de-duplicated detections sorted by descending score. Each row
//! is `[x1, y1, x2, y2, score, class_id]` with box corners in 640x640 model space.

use ort::session::SessionOutputs;

use crate::pre_process::Letterbox;
use crate::{Detection, DetectionList, Error};

/// Minimum score for a detection to be reported. As the head is NMS-free, a single
/// confidence gate is the only filtering required.
const CONF_THRESHOLD: f32 = 0.25;
/// Values per detection row in `output0`: `x1, y1, x2, y2, score, class_id`.
const ROW_LEN: usize = 6;

/// Converts the model's `output0` tensor into detections in original-image pixel
/// coordinates, keeping only rows scoring at or above [`CONF_THRESHOLD`].
pub fn process_outputs(
    outputs: &SessionOutputs,
    letterbox: &Letterbox,
    class_names: &[String],
) -> Result<DetectionList, Error> {
    let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
    validate_output_shape(shape)?;
    let mut detections = Vec::new();
    for row in data.chunks_exact(ROW_LEN) {
        let score = row[4];
        if score < CONF_THRESHOLD {
            continue;
        }
        let (x1, y1) = letterbox.to_original(row[0], row[1]);
        let (x2, y2) = letterbox.to_original(row[2], row[3]);
        let class_id = row[5] as usize;
        let class = class_names
            .get(class_id)
            .cloned()
            .unwrap_or_else(|| class_id.to_string());
        detections.push(Detection {
            class,
            confidence: score as f64,
            x_centre: ((x1 + x2) / 2.0) as f64,
            y_centre: ((y1 + y2) / 2.0) as f64,
            width: (x2 - x1) as f64,
            height: (y2 - y1) as f64,
        });
    }
    Ok(DetectionList(detections))
}

/// Confirms the output has the end-to-end layout: a trailing dimension of
/// [`ROW_LEN`], i.e. `[1, N, 6]` (batched) or `[N, 6]`.
fn validate_output_shape(shape: &[i64]) -> Result<(), Error> {
    if shape.last().copied().unwrap_or(0) as usize != ROW_LEN {
        return Err(Error(format!(
            "unexpected model output shape {shape:?}; expected a trailing dimension of {ROW_LEN} \
             (an end-to-end YOLO26 export)"
        )));
    }
    Ok(())
}
