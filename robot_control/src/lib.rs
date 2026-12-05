use anyhow::{Context, Result, bail};
use image::{DynamicImage, GenericImageView};
use nalgebra::{Isometry3, Point3, Translation3, UnitQuaternion, Vector3};
use vision::{Detection, DetectionModel, ItemClass, detect_frame};

/// Identifies the camera producing an image. The base camera is static; the
/// end-effector camera moves with the arm.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Camera {
    Base,
    EndEffector,
}

/// A hardware adapter must enforce its own workspace, joint, velocity,
/// collision, and emergency-stop limits before moving the physical arm.
pub trait ArmControl {
    /// Returns live end-effector pose in the arm base frame.
    fn current_tool_pose_in_base(&self) -> Result<Isometry3<f32>>;

    fn move_to(&mut self, target_in_base: &Isometry3<f32>) -> Result<()>;
}

/// Converts a pixel-space detection into the bowl's surface-center position
/// in the arm base frame, in meters. Implementations need camera calibration
/// and depth (or an equivalent localization source).
pub trait TargetProjector {
    fn bowl_position_in_base(
        &self,
        camera: Camera,
        image_dimensions: (u32, u32),
        detection: &Detection,
        tool_pose_in_base: &Isometry3<f32>,
    ) -> Result<Option<Point3<f32>>>;
}

#[derive(Clone, Copy, Debug)]
pub struct TargetingConfig {
    /// Minimum confidence required for a bowl detection, in [0, 1].
    pub minimum_confidence: f32,
    /// Vertical clearance above the bowl surface, in meters.
    pub clearance_m: f32,
}

impl Default for TargetingConfig {
    fn default() -> Self {
        Self {
            minimum_confidence: 0.5,
            clearance_m: 0.15,
        }
    }
}

/// Turns vision detections into a downward-facing target above a bowl.
///
/// Use the base camera for initial localization and the end-effector camera
/// for a subsequent close-up correction. Each camera must be calibrated by
/// the `TargetProjector`; image-space boxes alone do not provide depth.
pub struct RobotOperator<A, P> {
    arm: A,
    projector: P,
    config: TargetingConfig,
}

impl<A, P> RobotOperator<A, P>
where
    A: ArmControl,
    P: TargetProjector,
{
    pub fn new(arm: A, projector: P, config: TargetingConfig) -> Result<Self> {
        if !config.minimum_confidence.is_finite()
            || !(0.0..=1.0).contains(&config.minimum_confidence)
        {
            bail!("minimum_confidence must be between 0 and 1");
        }
        if !config.clearance_m.is_finite() || config.clearance_m <= 0.0 {
            bail!("clearance_m must be a positive finite value");
        }
        Ok(Self {
            arm,
            projector,
            config,
        })
    }

    /// Computes a target pose using detections already produced by `vision`.
    /// The returned pose is in the arm base frame, with its tool axis pointing
    /// down (-Z); the base frame is assumed to have +Z pointing up.
    pub fn target_above_bowl(
        &self,
        camera: Camera,
        image_dimensions: (u32, u32),
        detections: &[Detection],
    ) -> Result<Isometry3<f32>> {
        if image_dimensions.0 == 0 || image_dimensions.1 == 0 {
            bail!("image dimensions must be non-zero");
        }

        let mut bowl_detections: Vec<_> = detections
            .iter()
            .filter(|detection| {
                detection.class == ItemClass::Bowl
                    && detection.confidence.is_finite()
                    && detection.confidence >= self.config.minimum_confidence
            })
            .collect();
        bowl_detections
            .sort_unstable_by(|first, second| second.confidence.total_cmp(&first.confidence));
        if bowl_detections.is_empty() {
            bail!("no bowl detection meets the confidence threshold");
        }

        let tool_pose_in_base = self
            .arm
            .current_tool_pose_in_base()
            .context("failed to read the current end-effector pose")?;
        let mut position = None;
        for detection in bowl_detections {
            if let Some(projected) = self.projector.bowl_position_in_base(
                camera,
                image_dimensions,
                detection,
                &tool_pose_in_base,
            )? {
                position = Some(projected);
                break;
            }
        }
        let mut position =
            position.context("no bowl detection could be localized in the arm base frame")?;
        if !position
            .coords
            .iter()
            .all(|coordinate| coordinate.is_finite())
        {
            bail!("projector returned a non-finite bowl position");
        }
        position.z += self.config.clearance_m;

        let tool_points_down =
            UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f32::consts::PI);
        Ok(Isometry3::from_parts(
            Translation3::from(position),
            tool_points_down,
        ))
    }

    /// Plans and commands a target from detections already produced by
    /// `vision`. No movement is issued if detection or localization fails.
    pub fn point_above_bowl_from_detections(
        &mut self,
        camera: Camera,
        image_dimensions: (u32, u32),
        detections: &[Detection],
    ) -> Result<Isometry3<f32>> {
        let target = self.target_above_bowl(camera, image_dimensions, detections)?;
        self.arm
            .move_to(&target)
            .context("arm adapter rejected the bowl target")?;
        Ok(target)
    }

    /// Runs the vision detector on one camera frame, then moves above its
    /// highest-confidence localized bowl. Call with `Camera::Base` for initial
    /// targeting and `Camera::EndEffector` to refine from the wrist view.
    pub fn detect_and_point_above_bowl(
        &mut self,
        camera: Camera,
        model: &DetectionModel,
        frame: &DynamicImage,
    ) -> Result<Isometry3<f32>> {
        let detections = detect_frame(model, frame, self.config.minimum_confidence)
            .context("bowl detection failed")?;
        self.point_above_bowl_from_detections(camera, frame.dimensions(), &detections)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Isometry3;

    #[derive(Default)]
    struct MockArm {
        target: Option<Isometry3<f32>>,
    }

    impl ArmControl for MockArm {
        fn current_tool_pose_in_base(&self) -> Result<Isometry3<f32>> {
            Ok(Isometry3::identity())
        }

        fn move_to(&mut self, target_in_base: &Isometry3<f32>) -> Result<()> {
            self.target = Some(*target_in_base);
            Ok(())
        }
    }

    struct MockProjector {
        position: Option<Point3<f32>>,
    }

    impl TargetProjector for MockProjector {
        fn bowl_position_in_base(
            &self,
            _camera: Camera,
            _image_dimensions: (u32, u32),
            _detection: &Detection,
            _tool_pose_in_base: &Isometry3<f32>,
        ) -> Result<Option<Point3<f32>>> {
            Ok(self.position)
        }
    }

    fn detection(class: ItemClass, confidence: f32) -> Detection {
        Detection {
            class,
            confidence,
            bounding_box: vision::BoundingBox {
                x_min: 10.0,
                y_min: 10.0,
                x_max: 20.0,
                y_max: 20.0,
            },
        }
    }

    fn operator(position: Option<Point3<f32>>) -> RobotOperator<MockArm, MockProjector> {
        RobotOperator::new(
            MockArm::default(),
            MockProjector { position },
            TargetingConfig {
                minimum_confidence: 0.6,
                clearance_m: 0.2,
            },
        )
        .unwrap()
    }

    #[test]
    fn points_down_at_the_clearance_above_the_highest_confidence_bowl() {
        let mut robot = operator(Some(Point3::new(0.4, -0.2, 0.1)));
        let detections = [
            detection(ItemClass::Bowl, 0.7),
            detection(ItemClass::Cup, 0.99),
            detection(ItemClass::Bowl, 0.9),
        ];

        let target = robot
            .point_above_bowl_from_detections(Camera::Base, (640, 480), &detections)
            .unwrap();

        assert_eq!(target.translation.vector, Vector3::new(0.4, -0.2, 0.3));
        assert!((target.rotation * Vector3::z()).dot(&(-Vector3::z())) > 0.999);
        assert!(robot.arm.target.is_some());
    }

    #[test]
    fn does_not_move_when_bowl_is_not_detected_or_localized() {
        let mut robot = operator(None);
        let no_bowl = [detection(ItemClass::Cup, 0.99)];

        assert!(
            robot
                .point_above_bowl_from_detections(Camera::EndEffector, (640, 480), &no_bowl)
                .is_err()
        );
        let unlocalized_bowl = [detection(ItemClass::Bowl, 0.99)];
        assert!(
            robot
                .point_above_bowl_from_detections(
                    Camera::EndEffector,
                    (640, 480),
                    &unlocalized_bowl
                )
                .is_err()
        );
        assert!(robot.arm.target.is_none());
    }

    #[test]
    fn rejects_invalid_clearance() {
        let result = RobotOperator::new(
            MockArm::default(),
            MockProjector { position: None },
            TargetingConfig {
                minimum_confidence: 0.5,
                clearance_m: 0.0,
            },
        );
        assert!(result.is_err());
    }
}
