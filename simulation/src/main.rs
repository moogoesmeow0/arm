use std::{
    env,
    path::Path,
    process,
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use burn::{module::Module, tensor::Device};
use ggez::{
    Context as GgezContext, ContextBuilder, GameResult,
    conf::{WindowMode, WindowSetup},
    event::{self, EventHandler},
    glam::Vec2,
    graphics::{self, Color, DrawParam, Mesh, StrokeOptions},
};
use image::DynamicImage;
use minifb::{Window, WindowOptions};
use robot_control::{Camera, RobotOperator, TargetingConfig};
use simulation::{CameraCalibration, SimArm, SimCameraProjector};
use vision::{Detection, DetectionModel, annotate_frame, detect_frame};

const WINDOW_WIDTH: f32 = 960.0;
const WINDOW_HEIGHT: f32 = 900.0;
const CAMERA_WIDTH: u32 = 640;
const CAMERA_HEIGHT: u32 = 480;
const ARM_CENTER_X: f32 = 480.0;
const ARM_CENTER_Z: f32 = 760.0;
const PIXELS_PER_METER: f32 = 500.0;
const DETECTION_INTERVAL: Duration = Duration::from_millis(500);

fn main() {
    if let Err(error) = run() {
        eprintln!("{error:#}");
        process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        print_usage();
        return Ok(());
    }
    if args.is_empty() || args.len() > 7 || (4..=5).contains(&args.len()) {
        print_usage();
        bail!("invalid simulation arguments");
    }

    let checkpoint = &args[0];
    let camera_device = args.get(1).map_or("/dev/video0", String::as_str);
    let bounds = if args.len() >= 6 {
        (
            parse_arg(&args[2], "x-min")?,
            parse_arg(&args[3], "x-max")?,
            parse_arg(&args[4], "z-min")?,
            parse_arg(&args[5], "z-max")?,
        )
    } else {
        (-0.7, 0.7, 0.0, 0.9)
    };
    let confidence_threshold = args
        .get(if args.len() == 3 { 2 } else { 6 })
        .map(|value| parse_arg(value, "confidence threshold"))
        .transpose()?
        .unwrap_or(0.5);

    let calibration = CameraCalibration::new(bounds.0, bounds.1, bounds.2, bounds.3, 0.0)?;
    let device = Device::flex();
    let model = DetectionModel::new(&device)
        .try_load_file(Path::new(checkpoint))
        .with_context(|| format!("failed to load vision checkpoint {checkpoint}"))?;

    let arm = SimArm::new();
    let operator = RobotOperator::new(
        arm.clone(),
        SimCameraProjector::new(calibration),
        TargetingConfig {
            minimum_confidence: confidence_threshold,
            ..TargetingConfig::default()
        },
    )?;
    let camera_state = Arc::new(Mutex::new(CameraState {
        message: format!("Opening camera {camera_device}..."),
        ..CameraState::default()
    }));
    start_camera(camera_device.to_owned(), Arc::clone(&camera_state))?;
    let camera_window = Window::new(
        "Camera stream - opening camera",
        CAMERA_WIDTH as usize,
        CAMERA_HEIGHT as usize,
        WindowOptions::default(),
    )
    .context("failed to create camera stream window")?;

    let app = SimulationApp {
        arm,
        operator,
        model,
        camera_state,
        last_camera_sequence: 0,
        last_detection: Instant::now() - DETECTION_INTERVAL,
        camera_window,
        camera_window_pixels: vec![0; (CAMERA_WIDTH * CAMERA_HEIGHT) as usize],
        camera_window_status: "opening camera".to_owned(),
        camera_started_at: Instant::now(),
        camera_timeout_logged: false,
        latest_detections: Vec::new(),
        camera_image_dimensions: (CAMERA_WIDTH, CAMERA_HEIGHT),
        confidence_threshold,
        status: "Waiting for camera frames".to_owned(),
    };
    let (context, event_loop) = ContextBuilder::new("robot-arm-simulation", "robot-arm")
        .window_setup(WindowSetup::default().title("Robot Arm Vision Simulation"))
        .window_mode(WindowMode::default().dimensions(WINDOW_WIDTH, WINDOW_HEIGHT))
        .build()
        .context("failed to create simulation window")?;
    event::run(context, event_loop, app).context("simulation event loop failed")?;
    Ok(())
}

fn print_usage() {
    eprintln!(
        "usage: simulation <checkpoint> [camera-device] [confidence-threshold]\n\
         or: simulation <checkpoint> <camera-device> \
         <x-min x-max z-min z-max> [confidence-threshold]\n\
         defaults: /dev/video0, x=[-0.7, 0.7]m, z=[0.0, 0.9]m, threshold=0.5"
    );
}

fn parse_arg(value: &str, name: &str) -> Result<f32> {
    let parsed = value
        .parse::<f32>()
        .with_context(|| format!("{name} must be a number"))?;
    if !parsed.is_finite() {
        bail!("{name} must be finite");
    }
    Ok(parsed)
}

#[derive(Default)]
struct CameraState {
    sequence: u64,
    frame: Option<DynamicImage>,
    message: String,
    error: Option<String>,
}

fn start_camera(device: String, state: Arc<Mutex<CameraState>>) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        eprintln!("[camera] starting capture thread for {device}");
        thread::Builder::new()
            .name("webcam-capture".to_owned())
            .spawn(move || {
                if let Err(error) = capture_camera(&device, &state) {
                    let error = format!("{error:#}");
                    eprintln!("[camera] capture failed: {error}");
                    match state.lock() {
                        Ok(mut state) => {
                            state.message = format!("Camera error: {error}");
                            state.error = Some(error);
                        }
                        Err(_) => eprintln!("camera failed ({error}); camera state is poisoned"),
                    }
                }
            })
            .context("failed to start webcam capture thread")?;
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (device, state);
        bail!("webcam capture currently requires Linux V4L2")
    }
}

#[cfg(target_os = "linux")]
fn capture_camera(device: &str, state: &Arc<Mutex<CameraState>>) -> Result<()> {
    eprintln!("[camera] opening {device}");
    let mut camera = rscam::Camera::new(device)
        .with_context(|| format!("failed to open camera device {device}"))?;

    let available_formats = camera
        .formats()
        .map(|format| {
            format
                .map(|format| format.format)
                .context("failed to query camera pixel formats")
        })
        .collect::<Result<Vec<_>>>()?;
    let available_names = available_formats
        .iter()
        .map(|format| String::from_utf8_lossy(format).into_owned())
        .collect::<Vec<_>>();
    eprintln!(
        "[camera] supported pixel formats on {device}: {}",
        available_names.join(", ")
    );
    let format = preferred_supported_format(&available_formats).ok_or_else(|| {
            anyhow::anyhow!(
                "camera {device} does not advertise a supported format (MJPG, JPEG, YUYV, YU12, YV12, RGB3, or BGR3); available: {}",
                available_names.join(", ")
            )
        })?;

    camera
        .start(&rscam::Config {
            interval: (1, 30),
            resolution: (CAMERA_WIDTH, CAMERA_HEIGHT),
            format,
            ..Default::default()
        })
        .with_context(|| {
            format!(
                "failed to start camera device {device} with {} at {}x{}",
                String::from_utf8_lossy(format),
                CAMERA_WIDTH,
                CAMERA_HEIGHT
            )
        })?;

    eprintln!(
        "[camera] streaming {}x{} using {} at 30 FPS",
        CAMERA_WIDTH,
        CAMERA_HEIGHT,
        String::from_utf8_lossy(format)
    );
    let mut logged_first_frame = false;
    loop {
        let frame = camera
            .capture()
            .context("failed to capture a webcam frame")?;
        let image = decode_camera_frame(&frame, format, CAMERA_WIDTH, CAMERA_HEIGHT)?;
        if !logged_first_frame {
            eprintln!(
                "[camera] received first frame from {device}: {}x{}",
                image.width(),
                image.height()
            );
            logged_first_frame = true;
        }
        let mut state = state
            .lock()
            .map_err(|_| anyhow::anyhow!("webcam state was poisoned"))?;
        state.sequence = state.sequence.wrapping_add(1);
        state.frame = Some(image);
        state.message = format!("Live camera: {device}");
        state.error = None;
    }
}

#[cfg(target_os = "linux")]
fn preferred_supported_format(available_formats: &[[u8; 4]]) -> Option<&'static [u8; 4]> {
    [
        b"MJPG", b"JPEG", b"YU12", b"YV12", b"YUYV", b"RGB3", b"BGR3",
    ]
    .into_iter()
    .find(|preferred| available_formats.contains(*preferred))
}

#[cfg(target_os = "linux")]
fn decode_camera_frame(
    frame: &[u8],
    format: &[u8],
    width: u32,
    height: u32,
) -> Result<DynamicImage> {
    match format {
        b"MJPG" | b"JPEG" => {
            image::load_from_memory(frame).context("failed to decode compressed camera frame")
        }
        b"YUYV" => decode_yuyv_frame(frame, width, height),
        b"YU12" => decode_yuv420_frame(frame, width, height, false),
        b"YV12" => decode_yuv420_frame(frame, width, height, true),
        b"RGB3" => decode_packed_rgb_frame(frame, width, height, false),
        b"BGR3" => decode_packed_rgb_frame(frame, width, height, true),
        _ => bail!(
            "camera format {} is advertised but not supported by the preview",
            String::from_utf8_lossy(format)
        ),
    }
}

#[cfg(target_os = "linux")]
fn decode_yuyv_frame(frame: &[u8], width: u32, height: u32) -> Result<DynamicImage> {
    if width % 2 != 0 {
        bail!("YUYV requires an even image width, got {width}");
    }
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(2))
        .context("YUYV frame dimensions overflow")?;
    if frame.len() < expected_len {
        bail!(
            "short YUYV frame: expected at least {expected_len} bytes for {width}x{height}, got {}",
            frame.len()
        );
    }

    let mut rgb = Vec::with_capacity(expected_len / 2 * 3);
    for pair in frame[..expected_len].chunks_exact(4) {
        let [y0, u, y1, v] = [pair[0], pair[1], pair[2], pair[3]];
        rgb.extend_from_slice(&yuv_to_rgb(y0, u, v));
        rgb.extend_from_slice(&yuv_to_rgb(y1, u, v));
    }
    let image = image::RgbImage::from_raw(width, height, rgb)
        .context("failed to construct RGB image from YUYV frame")?;
    Ok(DynamicImage::ImageRgb8(image))
}

#[cfg(target_os = "linux")]
fn decode_packed_rgb_frame(
    frame: &[u8],
    width: u32,
    height: u32,
    bgr: bool,
) -> Result<DynamicImage> {
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .context("RGB frame dimensions overflow")?;
    if frame.len() < expected_len {
        bail!(
            "short RGB frame: expected at least {expected_len} bytes for {width}x{height}, got {}",
            frame.len()
        );
    }

    let mut rgb = frame[..expected_len].to_vec();
    if bgr {
        for pixel in rgb.chunks_exact_mut(3) {
            pixel.swap(0, 2);
        }
    }
    let image = image::RgbImage::from_raw(width, height, rgb)
        .context("failed to construct RGB image from packed camera frame")?;
    Ok(DynamicImage::ImageRgb8(image))
}

#[cfg(target_os = "linux")]
fn decode_yuv420_frame(frame: &[u8], width: u32, height: u32, yv12: bool) -> Result<DynamicImage> {
    if width % 2 != 0 || height % 2 != 0 {
        bail!("YUV420 requires even image dimensions, got {width}x{height}");
    }
    let luma_len = (width as usize)
        .checked_mul(height as usize)
        .context("YUV420 frame dimensions overflow")?;
    let chroma_len = luma_len / 4;
    let expected_len = luma_len
        .checked_add(
            chroma_len
                .checked_mul(2)
                .context("YUV420 frame dimensions overflow")?,
        )
        .context("YUV420 frame dimensions overflow")?;
    if frame.len() < expected_len {
        bail!(
            "short YUV420 frame: expected at least {expected_len} bytes for {width}x{height}, got {}",
            frame.len()
        );
    }

    let y_plane = &frame[..luma_len];
    let first_chroma = &frame[luma_len..luma_len + chroma_len];
    let second_chroma = &frame[luma_len + chroma_len..expected_len];
    let (u_plane, v_plane) = if yv12 {
        (second_chroma, first_chroma)
    } else {
        (first_chroma, second_chroma)
    };

    let mut rgb = Vec::with_capacity(luma_len * 3);
    for row in 0..height as usize {
        for column in 0..width as usize {
            let luma_index = row * width as usize + column;
            let chroma_index = (row / 2) * (width as usize / 2) + column / 2;
            rgb.extend_from_slice(&yuv_to_rgb(
                y_plane[luma_index],
                u_plane[chroma_index],
                v_plane[chroma_index],
            ));
        }
    }
    let image = image::RgbImage::from_raw(width, height, rgb)
        .context("failed to construct RGB image from YUV420 camera frame")?;
    Ok(DynamicImage::ImageRgb8(image))
}

#[cfg(target_os = "linux")]
fn yuv_to_rgb(y: u8, u: u8, v: u8) -> [u8; 3] {
    let y = (i32::from(y) - 16).max(0);
    let u = i32::from(u) - 128;
    let v = i32::from(v) - 128;
    let clamp = |value: i32| value.clamp(0, 255) as u8;
    [
        clamp((298 * y + 409 * v + 128) >> 8),
        clamp((298 * y - 100 * u - 208 * v + 128) >> 8),
        clamp((298 * y + 516 * u + 128) >> 8),
    ]
}

struct SimulationApp {
    arm: SimArm,
    operator: RobotOperator<SimArm, SimCameraProjector>,
    model: DetectionModel,
    camera_state: Arc<Mutex<CameraState>>,
    last_camera_sequence: u64,
    last_detection: Instant,
    camera_window: Window,
    camera_window_pixels: Vec<u32>,
    camera_window_status: String,
    camera_started_at: Instant,
    camera_timeout_logged: bool,
    latest_detections: Vec<Detection>,
    camera_image_dimensions: (u32, u32),
    confidence_threshold: f32,
    status: String,
}

impl SimulationApp {
    fn set_camera_window_status(&mut self, status: &str) {
        if self.camera_window_status != status {
            self.camera_window
                .set_title(&format!("Camera stream - {status}"));
            self.camera_window_status = status.to_owned();
        }
    }
}

impl EventHandler for SimulationApp {
    fn update(&mut self, _context: &mut GgezContext) -> GameResult {
        self.arm
            .advance()
            .map_err(|error| ggez::GameError::CustomError(format!("{error:#}")))?;

        let (next_frame, has_frame, camera_message, camera_error) = {
            let state = self.camera_state.lock().map_err(|error| {
                ggez::GameError::CustomError(format!("webcam state was poisoned: {error}"))
            })?;
            (
                (state.sequence > self.last_camera_sequence)
                    .then(|| (state.sequence, state.frame.clone())),
                state.frame.is_some(),
                state.message.clone(),
                state.error.clone(),
            )
        };

        if let Some((sequence, Some(frame))) = next_frame {
            self.last_camera_sequence = sequence;
            self.camera_image_dimensions = (frame.width(), frame.height());

            if self.last_detection.elapsed() >= DETECTION_INTERVAL {
                self.last_detection = Instant::now();
                match detect_frame(&self.model, &frame, self.confidence_threshold) {
                    Ok(detections) => {
                        self.latest_detections = detections;
                        match self.operator.point_above_bowl_from_detections(
                            Camera::Base,
                            self.camera_image_dimensions,
                            &self.latest_detections,
                        ) {
                            Ok(target) => {
                                let point = target.translation.vector;
                                self.status = format!(
                                    "Bowl target: x={:.2} y={:.2} z={:.2}m | detections: {}",
                                    point.x,
                                    point.y,
                                    point.z,
                                    self.latest_detections.len()
                                );
                            }
                            Err(error) => {
                                self.status = format!("No localized bowl target: {error:#}");
                            }
                        }
                    }
                    Err(error) => {
                        self.latest_detections.clear();
                        self.status = format!("Detection error: {error:#}");
                    }
                }
            }
            let annotated = annotate_frame(&frame, &self.latest_detections);
            self.camera_window_pixels = to_minifb_pixels(&annotated);
        }

        if let Some(error) = camera_error {
            self.status = format!("Camera error: {error}");
            self.set_camera_window_status(&format!("ERROR: {error}"));
        } else if !has_frame {
            self.status.clone_from(&camera_message);
            let waiting_too_long = self.camera_started_at.elapsed() >= Duration::from_secs(5);
            if waiting_too_long {
                self.set_camera_window_status("no frames received");
                if !self.camera_timeout_logged {
                    eprintln!(
                        "[camera] no frames received after 5 seconds; check the device, permissions, and supported MJPEG mode"
                    );
                    self.camera_timeout_logged = true;
                }
            }
        } else {
            self.set_camera_window_status(&format!(
                "live - {}x{}",
                self.camera_image_dimensions.0, self.camera_image_dimensions.1
            ));
        }
        if self.camera_window.is_open() {
            self.camera_window
                .update_with_buffer(
                    &self.camera_window_pixels,
                    CAMERA_WIDTH as usize,
                    CAMERA_HEIGHT as usize,
                )
                .map_err(|error| {
                    ggez::GameError::CustomError(format!("camera preview update failed: {error}"))
                })?;
        }
        Ok(())
    }

    fn draw(&mut self, context: &mut GgezContext) -> GameResult {
        let mut canvas = graphics::Canvas::from_frame(context, Color::WHITE);
        let status = graphics::Text::new(self.status.clone());
        canvas.draw(&status, DrawParam::new().dest(Vec2::new(8.0, 8.0)));

        let geometry = self
            .arm
            .geometry()
            .map_err(|error| ggez::GameError::CustomError(format!("{error:#}")))?;
        let points: Vec<_> = geometry
            .joints_xz
            .iter()
            .map(|(x, z)| {
                Vec2::new(
                    x * PIXELS_PER_METER + ARM_CENTER_X,
                    -z * PIXELS_PER_METER + ARM_CENTER_Z,
                )
            })
            .collect();
        let arm = Mesh::new_polyline(
            context,
            graphics::DrawMode::Stroke(StrokeOptions::default().with_line_width(8.0)),
            &points,
            Color::GREEN,
        )?;
        canvas.draw(&arm, DrawParam::new());

        for (index, point) in points.iter().enumerate() {
            let depth = geometry.joint_depths[index];
            let depth_ratio = ((depth / 0.5 + 1.0) * 0.5).clamp(0.0, 1.0);
            let joint = Mesh::new_circle(
                context,
                graphics::DrawMode::fill(),
                *point,
                5.0 + depth_ratio * 7.0,
                0.01,
                Color::BLUE,
            )?;
            canvas.draw(&joint, DrawParam::new());
        }

        let target = geometry.target.translation.vector;
        let marker = Mesh::new_circle(
            context,
            graphics::DrawMode::fill(),
            Vec2::new(
                target.x * PIXELS_PER_METER + ARM_CENTER_X,
                -target.z * PIXELS_PER_METER + ARM_CENTER_Z,
            ),
            12.0,
            0.01,
            Color::RED,
        )?;
        canvas.draw(&marker, DrawParam::new());
        canvas.finish(context)
    }
}

fn to_minifb_pixels(frame: &DynamicImage) -> Vec<u32> {
    frame
        .to_rgb8()
        .pixels()
        .map(|pixel| ((pixel[0] as u32) << 16) | ((pixel[1] as u32) << 8) | pixel[2] as u32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_preview_packs_pixels_in_rgb_order() {
        let frame = DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            1,
            1,
            image::Rgb([0x12, 0x34, 0x56]),
        ));
        assert_eq!(to_minifb_pixels(&frame), vec![0x0012_3456]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn decodes_yuyv_luma_and_chroma() {
        let frame = decode_yuyv_frame(&[16, 128, 235, 128], 2, 1).unwrap();
        let rgb = frame.to_rgb8();
        assert_eq!(rgb.get_pixel(0, 0).0, [0, 0, 0]);
        assert_eq!(rgb.get_pixel(1, 0).0, [255, 255, 255]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn decodes_yu12_and_yv12_chroma_plane_order() {
        let luma = [81, 81, 81, 81];
        let yu12 = [luma.as_slice(), &[90], &[240]].concat();
        let yv12 = [luma.as_slice(), &[240], &[90]].concat();
        for (frame, format) in [(&yu12, b"YU12".as_slice()), (&yv12, b"YV12".as_slice())] {
            let image = decode_camera_frame(frame, format, 2, 2).unwrap();
            assert_eq!(image.to_rgb8().get_pixel(0, 0).0, [255, 0, 0]);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn decodes_bgr_channels_into_rgb_order() {
        let image = decode_packed_rgb_frame(&[0x56, 0x34, 0x12], 1, 1, true).unwrap();
        assert_eq!(image.to_rgb8().get_pixel(0, 0).0, [0x12, 0x34, 0x56]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn selects_yuv420_when_camera_does_not_advertise_compressed_formats() {
        assert_eq!(preferred_supported_format(&[*b"YU12"]), Some(b"YU12"));
    }
}
