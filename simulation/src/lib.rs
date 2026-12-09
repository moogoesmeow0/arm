use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow, bail};
use nalgebra::{Isometry3, Point3, Rotation3, Translation3, UnitQuaternion};
use robot_control::{ArmControl, Camera, TargetProjector};
use vision::Detection;

use inverse_kinematics::{JOINT_COUNT, forward, inverse_kinematics};

const ARM_PARAMETERS: [(f32, f32, f32, f32); JOINT_COUNT] = [
    (0.0, std::f32::consts::FRAC_PI_2, 0.09, 0.0),
    (0.425, 0.0, 0.0, 0.0),
    (0.4, 0.0, 0.0, 0.0),
    (0.0, std::f32::consts::FRAC_PI_2, 0.11, 0.0),
    (0.0, -std::f32::consts::FRAC_PI_2, 0.09, 0.0),
    (0.0, 0.0, 0.08, 0.0),
];

#[derive(Clone)]
pub struct SimArm {
    state: Arc<Mutex<SimArmState>>,
}

struct SimArmState {
    joints: [f32; JOINT_COUNT],
    target: Isometry3<f32>,
}

#[derive(Clone, Debug)]
pub struct SimGeometry {
    /// Joint locations in the simulator's X/Z drawing plane.
    pub joints_xz: [(f32, f32); JOINT_COUNT + 1],
    /// Y-depth values, used to vary joint rendering size.
    pub joint_depths: [f32; JOINT_COUNT + 1],
    pub target: Isometry3<f32>,
}

impl Default for SimArm {
    fn default() -> Self {
        Self::new()
    }
}

impl SimArm {
    pub fn new() -> Self {
        let joints = [0.0; JOINT_COUNT];
        let target = transform_to_pose(forward(&joints, &ARM_PARAMETERS)[JOINT_COUNT]);
        Self {
            state: Arc::new(Mutex::new(SimArmState { joints, target })),
        }
    }

    /// Advance the simulated joints one frame toward the latest commanded pose.
    pub fn advance(&self) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow!("simulated arm state was poisoned"))?;
        state.joints = inverse_kinematics(&state.joints, &ARM_PARAMETERS, state.target, 50);
        Ok(())
    }

    pub fn geometry(&self) -> Result<SimGeometry> {
        let state = self
            .state
            .lock()
            .map_err(|_| anyhow!("simulated arm state was poisoned"))?;
        let transforms = forward(&state.joints, &ARM_PARAMETERS);
        let mut joints_xz = [(0.0, 0.0); JOINT_COUNT + 1];
        let mut joint_depths = [0.0; JOINT_COUNT + 1];
        for (index, transform) in transforms.iter().enumerate() {
            joints_xz[index] = (transform[(0, 3)], transform[(2, 3)]);
            joint_depths[index] = transform[(1, 3)];
        }
        Ok(SimGeometry {
            joints_xz,
            joint_depths,
            target: state.target,
        })
    }
}

impl ArmControl for SimArm {
    fn current_tool_pose_in_base(&self) -> Result<Isometry3<f32>> {
        let state = self
            .state
            .lock()
            .map_err(|_| anyhow!("simulated arm state was poisoned"))?;
        Ok(transform_to_pose(
            forward(&state.joints, &ARM_PARAMETERS)[JOINT_COUNT],
        ))
    }

    fn move_to(&mut self, target_in_base: &Isometry3<f32>) -> Result<()> {
        if !target_in_base
            .translation
            .vector
            .iter()
            .chain(target_in_base.rotation.coords.iter())
            .all(|value| value.is_finite())
        {
            bail!("simulated arm target contains a non-finite value");
        }
        self.state
            .lock()
            .map_err(|_| anyhow!("simulated arm state was poisoned"))?
            .target = *target_in_base;
        Ok(())
    }
}

pub fn transform_to_pose(transform: nalgebra::Matrix4<f32>) -> Isometry3<f32> {
    let rotation =
        Rotation3::from_matrix_unchecked(transform.fixed_view::<3, 3>(0, 0).into_owned());
    Isometry3::from_parts(
        Translation3::new(transform[(0, 3)], transform[(1, 3)], transform[(2, 3)]),
        UnitQuaternion::from_rotation_matrix(&rotation),
    )
}

/// Axis-aligned mapping from a fixed base-camera image to the simulator's X/Z
/// arm plane. It assumes the bowl's depth is known and fixed.
#[derive(Clone, Copy, Debug)]
pub struct CameraCalibration {
    pub x_min_m: f32,
    pub x_max_m: f32,
    pub z_min_m: f32,
    pub z_max_m: f32,
    pub base_y_m: f32,
}

impl CameraCalibration {
    pub fn new(
        x_min_m: f32,
        x_max_m: f32,
        z_min_m: f32,
        z_max_m: f32,
        base_y_m: f32,
    ) -> Result<Self> {
        if ![x_min_m, x_max_m, z_min_m, z_max_m, base_y_m]
            .iter()
            .all(|value| value.is_finite())
            || x_min_m >= x_max_m
            || z_min_m >= z_max_m
        {
            bail!("camera workspace bounds must be finite and increasing");
        }
        Ok(Self {
            x_min_m,
            x_max_m,
            z_min_m,
            z_max_m,
            base_y_m,
        })
    }
}

pub struct SimCameraProjector {
    calibration: CameraCalibration,
}

impl SimCameraProjector {
    pub fn new(calibration: CameraCalibration) -> Self {
        Self { calibration }
    }
}

impl TargetProjector for SimCameraProjector {
    fn bowl_position_in_base(
        &self,
        camera: Camera,
        image_dimensions: (u32, u32),
        detection: &Detection,
        _tool_pose_in_base: &Isometry3<f32>,
    ) -> Result<Option<Point3<f32>>> {
        if camera != Camera::Base {
            bail!("the end-effector camera is disabled in this simulator");
        }
        let (width, height) = image_dimensions;
        if width == 0 || height == 0 {
            bail!("camera image dimensions must be non-zero");
        }
        let bounds = detection.bounding_box;
        let center_x = (bounds.x_min + bounds.x_max) * 0.5;
        let center_y = (bounds.y_min + bounds.y_max) * 0.5;
        if !center_x.is_finite() || !center_y.is_finite() {
            bail!("bowl detection contains non-finite image coordinates");
        }

        let image_x = center_x.clamp(0.0, width as f32) / width as f32;
        let image_y = center_y.clamp(0.0, height as f32) / height as f32;
        let x = self.calibration.x_min_m
            + image_x * (self.calibration.x_max_m - self.calibration.x_min_m);
        let z = self.calibration.z_max_m
            - image_y * (self.calibration.z_max_m - self.calibration.z_min_m);
        Ok(Some(Point3::new(x, self.calibration.base_y_m, z)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_control::{RobotOperator, TargetingConfig};

    #[test]
    fn base_camera_maps_detection_center_to_calibrated_arm_plane() {
        let projector =
            SimCameraProjector::new(CameraCalibration::new(-1.0, 1.0, 0.0, 2.0, 0.25).unwrap());
        let detection = Detection {
            class: vision::ItemClass::Bowl,
            confidence: 0.9,
            bounding_box: vision::BoundingBox {
                x_min: 40.0,
                y_min: 20.0,
                x_max: 60.0,
                y_max: 40.0,
            },
        };

        let position = projector
            .bowl_position_in_base(Camera::Base, (100, 100), &detection, &Isometry3::identity())
            .unwrap()
            .unwrap();

        assert_eq!(position, Point3::new(0.0, 0.25, 1.4));
    }

    #[test]
    fn end_effector_camera_is_explicitly_disabled() {
        let projector =
            SimCameraProjector::new(CameraCalibration::new(-1.0, 1.0, 0.0, 2.0, 0.25).unwrap());
        let detection = Detection {
            class: vision::ItemClass::Bowl,
            confidence: 0.9,
            bounding_box: vision::BoundingBox::default(),
        };

        assert!(
            projector
                .bowl_position_in_base(
                    Camera::EndEffector,
                    (100, 100),
                    &detection,
                    &Isometry3::identity(),
                )
                .is_err()
        );
    }

    #[test]
    fn simulated_arm_implements_arm_control_and_rejects_non_finite_targets() {
        let mut arm = SimArm::new();
        let current = arm.current_tool_pose_in_base().unwrap();
        arm.move_to(&current).unwrap();
        assert!(
            arm.move_to(&Isometry3::translation(f32::NAN, 0.0, 0.0))
                .is_err()
        );
    }

    #[test]
    fn operator_detection_target_is_forwarded_to_simulated_arm() {
        let arm = SimArm::new();
        let mut operator = RobotOperator::new(
            arm.clone(),
            SimCameraProjector::new(CameraCalibration::new(-1.0, 1.0, 0.0, 2.0, 0.0).unwrap()),
            TargetingConfig {
                minimum_confidence: 0.5,
                clearance_m: 0.15,
            },
        )
        .unwrap();
        let detection = Detection {
            class: vision::ItemClass::Bowl,
            confidence: 0.9,
            bounding_box: vision::BoundingBox {
                x_min: 40.0,
                y_min: 40.0,
                x_max: 60.0,
                y_max: 60.0,
            },
        };

        let target = operator
            .point_above_bowl_from_detections(Camera::Base, (100, 100), &[detection])
            .unwrap();

        assert_eq!(arm.geometry().unwrap().target, target);
        assert!((target.translation.vector.z - 1.15).abs() < f32::EPSILON);
    }
}
