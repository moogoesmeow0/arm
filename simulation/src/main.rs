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
use robot_control::{Camera, RobotOperator, TargetingConfig};
use simulation::{CameraCalibration, SimArm, SimCameraProjector};
use vision::{DetectionModel, annotate_frame, detect_frame};

const WINDOW_WIDTH: f32 = 1600.0;
const WINDOW_HEIGHT: f32 = 900.0;
const CAMERA_WIDTH: u32 = 640;
const CAMERA_HEIGHT: u32 = 480;
const CAMERA_PANEL_WIDTH: f32 = 640.0;
const CAMERA_PANEL_HEIGHT: f32 = 480.0;
const ARM_CENTER_X: f32 = 1120.0;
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

    let app = SimulationApp {
        arm,
        operator,
        model,
        camera_state,
        last_camera_sequence: 0,
        last_detection: Instant::now() - DETECTION_INTERVAL,
        camera_image: None,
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
}

fn start_camera(device: String, state: Arc<Mutex<CameraState>>) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        thread::Builder::new()
            .name("webcam-capture".to_owned())
            .spawn(move || {
                if let Err(error) = capture_camera(&device, &state) {
                    match state.lock() {
                        Ok(mut state) => state.message = format!("Camera error: {error:#}"),
                        Err(_) => eprintln!("camera failed ({error:#}); camera state is poisoned"),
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
    let mut camera = rscam::Camera::new(device)
        .with_context(|| format!("failed to open camera device {device}"))?;
    camera
        .start(&rscam::Config {
            interval: (1, 30),
            resolution: (CAMERA_WIDTH, CAMERA_HEIGHT),
            format: b"MJPG",
            ..Default::default()
        })
        .with_context(|| format!("failed to start camera device {device}"))?;

    loop {
        let frame = camera
            .capture()
            .context("failed to capture a webcam frame")?;
        let image =
            image::load_from_memory(&frame).context("failed to decode webcam MJPEG frame")?;
        let mut state = state
            .lock()
            .map_err(|_| anyhow::anyhow!("webcam state was poisoned"))?;
        state.sequence = state.sequence.wrapping_add(1);
        state.frame = Some(image);
        state.message = format!("Live camera: {device}");
    }
}

struct SimulationApp {
    arm: SimArm,
    operator: RobotOperator<SimArm, SimCameraProjector>,
    model: DetectionModel,
    camera_state: Arc<Mutex<CameraState>>,
    last_camera_sequence: u64,
    last_detection: Instant,
    camera_image: Option<graphics::Image>,
    camera_image_dimensions: (u32, u32),
    confidence_threshold: f32,
    status: String,
}

impl EventHandler for SimulationApp {
    fn update(&mut self, context: &mut GgezContext) -> GameResult {
        self.arm
            .advance()
            .map_err(|error| ggez::GameError::CustomError(format!("{error:#}")))?;

        if self.last_detection.elapsed() >= DETECTION_INTERVAL {
            let next_frame = {
                let state = self.camera_state.lock().map_err(|error| {
                    ggez::GameError::CustomError(format!("webcam state was poisoned: {error}"))
                })?;
                (state.sequence > self.last_camera_sequence)
                    .then(|| (state.sequence, state.frame.clone(), state.message.clone()))
            };

            if let Some((sequence, Some(frame), message)) = next_frame {
                self.last_camera_sequence = sequence;
                self.last_detection = Instant::now();
                self.status = message;
                self.camera_image_dimensions = (frame.width(), frame.height());
                let detections = match detect_frame(&self.model, &frame, self.confidence_threshold)
                {
                    Ok(detections) => detections,
                    Err(error) => {
                        self.status = format!("Detection error: {error:#}");
                        return Ok(());
                    }
                };
                match self.operator.point_above_bowl_from_detections(
                    Camera::Base,
                    self.camera_image_dimensions,
                    &detections,
                ) {
                    Ok(target) => {
                        let point = target.translation.vector;
                        self.status = format!(
                            "Bowl target: x={:.2} y={:.2} z={:.2}m | detections: {}",
                            point.x,
                            point.y,
                            point.z,
                            detections.len()
                        );
                    }
                    Err(error) => {
                        self.status = format!("No localized bowl target: {error:#}");
                    }
                }

                let annotated = annotate_frame(&frame, &detections).to_rgba8();
                self.camera_image = Some(graphics::Image::from_pixels(
                    context,
                    annotated.as_raw(),
                    graphics::ImageFormat::Rgba8UnormSrgb,
                    annotated.width(),
                    annotated.height(),
                ));
            }
        }

        if let Ok(state) = self.camera_state.lock()
            && state.frame.is_none()
            && !state.message.is_empty()
        {
            self.status.clone_from(&state.message);
        }
        Ok(())
    }

    fn draw(&mut self, context: &mut GgezContext) -> GameResult {
        let mut canvas = graphics::Canvas::from_frame(context, Color::WHITE);
        if let Some(camera_image) = &self.camera_image {
            let scale = Vec2::new(
                CAMERA_PANEL_WIDTH / self.camera_image_dimensions.0 as f32,
                CAMERA_PANEL_HEIGHT / self.camera_image_dimensions.1 as f32,
            );
            canvas.draw(camera_image, DrawParam::new().scale(scale));
        }
        let status = graphics::Text::new(self.status.clone());
        canvas.draw(&status, DrawParam::new().dest(Vec2::new(8.0, 492.0)));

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
