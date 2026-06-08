//! End-to-end test: load the bundled YOLO26 ONNX model and detect the robot in
//! the bundled test image. Run with `cargo test -- --nocapture` to see the boxes.

use std::fs;

use yolo_detection::YoloDetector;

const MODEL_PATH: &str = "test_data/best.onnx";
const IMAGE_PATH: &str = "test_data/test_img.jpeg";
/// The two classes this model was trained on.
const KNOWN_CLASSES: [&str; 2] = ["turtlebot", "jackal"];

#[test]
fn detects_robot_in_test_image() {
    let mut detector = YoloDetector::new(MODEL_PATH).expect("failed to load model");
    let image = fs::read(IMAGE_PATH).expect("failed to read test image");
    let detections = detector.detect_jpeg(&image).expect("detection failed");
    println!("found {} detection(s):", detections.len());
    for d in detections.iter() {
        println!(
            "  {:>9} {:>5.1}%  centre=({:6.1}, {:6.1})  size={:5.1}x{:<5.1}",
            d.class,
            d.confidence * 100.0,
            d.x_centre,
            d.y_centre,
            d.width,
            d.height,
        );
    }
    assert!(
        !detections.is_empty(),
        "expected at least one detection in the test image"
    );
    for d in detections.iter() {
        assert!(
            KNOWN_CLASSES.contains(&d.class.as_str()),
            "unexpected class `{}`",
            d.class
        );
        assert!(
            (0.0..=1.0).contains(&d.confidence),
            "confidence out of range: {}",
            d.confidence
        );
        assert!(d.width > 0.0 && d.height > 0.0, "degenerate box: {d:?}");
    }
}
