use std::time::Duration;

use ggez::{
    Context, ContextBuilder, GameResult,
    conf::{WindowMode, WindowSetup},
    event::{self, EventHandler},
    glam::{Vec2, Vec2Swizzles},
    graphics::{self, Color, DrawParam, Mesh, Quad, Rect, StrokeOptions},
    mint::Point2,
};
use inverse_kinematics::{JOINT_COUNT, inverse_kinematics};
use nalgebra::{Isometry3, Vector3};

const SCREEN_WIDTH: f32 = 2560.0;
const SCREEN_HEIGHT: f32 = 1440.0;
const SCREEN_CENTER: (f32, f32) = (SCREEN_WIDTH / 2.0, SCREEN_HEIGHT / 2.0);
const DESIRED_FPS: u32 = 1;

fn main() {
    println!("Hello, world!");
    let (mut ctx, event_loop) = ContextBuilder::new("scientists conceal the bye", "hi")
        .window_setup(WindowSetup::default().title("scientists conceal the bye"))
        .window_mode(WindowMode::default().dimensions(SCREEN_WIDTH, SCREEN_HEIGHT))
        .build()
        .expect("aieee, could not create ggez context!");

    #[rustfmt::skip]
    let parameters = [
            (0.0, std::f32::consts::FRAC_PI_2, 0.089159, 0.0),
            (-0.425, 0.0, 0.0, 0.0),
            (-0.39225, 0.0, 0.0, 0.0),
            (0.0, std::f32::consts::FRAC_PI_2, 0.10915, 0.0),
            (0.0, -std::f32::consts::FRAC_PI_2, 0.09465, 0.0),
            (0.0, 0.0, 0.0823, 0.0), // (0.0, 0.0, 0.0, 0.0),
        ];

    let sim = Sim::new(&mut ctx, parameters);

    let target = Isometry3::new(
        Vector3::new(1.0, 1.0, 1.0),
        Vector3::y() * 0.4 * std::f32::consts::PI,
    );

    let x = inverse_kinematics(&[0.0; JOINT_COUNT], &parameters, target, 500);
    println!("{:#?}", x);

    event::run(ctx, event_loop, sim).unwrap();
}

struct Sim {
    arm_pos: [f32; JOINT_COUNT],
    params: [(f32, f32, f32, f32); JOINT_COUNT],
    target: Vec2,
}

impl Sim {
    pub fn new(_ctx: &mut Context, params: [(f32, f32, f32, f32); JOINT_COUNT]) -> Self {
        Self {
            arm_pos: [0.0; JOINT_COUNT],
            params,
            target: Vec2::new(0.0, 0.0),
        }
    }

    fn joint_positions(&self) -> [Vec2; JOINT_COUNT + 1] {
        let mut last_pos: Vec2 = Vec2::new(0.0, 0.0);
        let mut output: [Vec2; JOINT_COUNT + 1] = [Vec2::default(); JOINT_COUNT + 1];
        output[0] = last_pos;
        for i in 0..JOINT_COUNT {
            let angle = self.arm_pos[i];
            let length = self.params[i].0;
            let pos = Vec2::new(angle.cos() * length, angle.sin() * length);
            output[i + 1] = last_pos + pos;
            last_pos = last_pos + pos;
        }
        output
    }
}

impl EventHandler for Sim {
    fn update(&mut self, ctx: &mut Context) -> GameResult {
        while ctx.time.check_update_time(DESIRED_FPS) {
            let target = Isometry3::new(
                Vector3::new(self.target.x, self.target.y, 0.0),
                Vector3::y() * 0.4 * std::f32::consts::PI,
            );
            self.arm_pos = inverse_kinematics(&self.arm_pos, &self.params, target, 500);
        }
        Ok(())
    }

    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        let mut canvas = graphics::Canvas::from_frame(ctx, Color::WHITE);

        let points: [Vec2; JOINT_COUNT + 1] = self
            .joint_positions()
            .map(|a| 1000.0 * a + Vec2::from(SCREEN_CENTER));
        if ctx.time.ticks() == 100 {
            dbg!(points);
        }

        let line = Mesh::new_polyline(
            ctx,
            graphics::DrawMode::Stroke(StrokeOptions::default().with_line_width(8.0)),
            &points,
            Color::GREEN,
        )
        .unwrap();
        canvas.draw(&line, DrawParam::new());

        let rect = Rect::new(300.0, 300.0, 30.0, 30.0);
        canvas.draw(&Quad, DrawParam::new().dest_rect(rect).color(Color::RED));

        canvas.finish(ctx)
    }
}
