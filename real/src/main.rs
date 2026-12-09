#![allow(unused)]

use std::f32::consts::PI;

use anyhow::{Error, Result, anyhow, bail};
use inverse_kinematics::{JOINT_COUNT, forward, inverse_kinematics};
use nalgebra::Isometry3;
use robot_control::ArmControl;
use simulation::transform_to_pose;

use crate::low::ServoBus;

mod low;

const ARM_PARAMETERS: [(f32, f32, f32, f32); JOINT_COUNT] = [
    (0.0, std::f32::consts::FRAC_PI_2, 0.09, 0.0),
    (0.425, 0.0, 0.0, 0.0),
    (0.4, 0.0, 0.0, 0.0),
    (0.0, std::f32::consts::FRAC_PI_2, 0.11, 0.0),
    (0.0, -std::f32::consts::FRAC_PI_2, 0.09, 0.0),
    (0.0, 0.0, 0.08, 0.0),
];

pub struct RealArm {
    servos: ServoBus,
    target: Isometry3<f32>,
    state: [f32; JOINT_COUNT],
    target_changed: bool,
    timer: u32,
}

pub fn rads_to_steps(angle: f32) -> u16 {
    return ((angle / (2.0 * PI)) * 1024.0) as u16;
}

pub fn steps_to_rads(steps: u16) -> f32 {
    return (steps as f32 / 1024.0) * (2.0 * PI);
}

impl RealArm {
    fn new() -> Result<RealArm> {
        let mut servos = ServoBus::new()?;
        for i in 0..JOINT_COUNT {
            servos.set_torque(i as u8, true);
        }
        Ok(RealArm {
            servos,
            target: Isometry3::default(),
            state: [0.0; JOINT_COUNT],
            target_changed: false,
            timer: 0,
        })
    }

    fn tick(&mut self) -> Result<()> {
        if self.target_changed {
            let thetas = inverse_kinematics(&self.state, &ARM_PARAMETERS, self.target, 50);
            for i in 0..JOINT_COUNT {
                self.servos
                    .set_position(i as u8, rads_to_steps(thetas[i]), 1);
            }
        }

        for i in 0..JOINT_COUNT {
            self.state[i] = steps_to_rads(self.servos.get_position(i as u8)?);
            if self.timer >= 20 {
                let (position, speed, load, voltage, temp, current) =
                    self.servos.read_all(i as u8)?;
                println!("motor id {i}");
                println!("position: {position}");
                println!("speed: {speed}");
                println!("load: {load}");
                println!("voltage: {voltage}");
                println!("temp: {temp}");
                println!("current: {current}");

                self.timer = 0;
            } else {
                self.timer += 1;
            }
        }
        self.target_changed = false;

        Ok(())
    }
}

impl ArmControl for RealArm {
    fn current_tool_pose_in_base(&self) -> anyhow::Result<nalgebra::Isometry3<f32>> {
        Ok(transform_to_pose(
            forward(&self.state, &ARM_PARAMETERS)[JOINT_COUNT],
        ))
    }

    fn move_to(&mut self, target_in_base: &nalgebra::Isometry3<f32>) -> Result<()> {
        if !target_in_base
            .translation
            .vector
            .iter()
            .chain(target_in_base.rotation.coords.iter())
            .all(|value| value.is_finite())
        {
            bail!("simulated arm target contains a non-finite value");
        }
        self.target = *target_in_base;
        self.target_changed = true;

        Ok(())
    }
}

fn main() -> Result<()> {
    let mut arm = RealArm::new()?;
    loop {
        arm.tick()?;
    }
    println!("Hello, world!");
}
