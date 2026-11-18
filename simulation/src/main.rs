use ggez::{
    Context, ContextBuilder, GameResult,
    conf::{WindowMode, WindowSetup},
    event::{self, EventHandler},
    glam::Vec2,
    graphics::{self, Color, DrawParam, Mesh, StrokeOptions},
};
use inverse_kinematics::{JOINT_COUNT, forward, inverse_kinematics};
use nalgebra::{Isometry3, Vector3};

const SCREEN_WIDTH: f32 = 2560.0;
const SCREEN_HEIGHT: f32 = 1440.0;
const SCREEN_CENTER: (f32, f32) = (SCREEN_WIDTH / 2.0, SCREEN_HEIGHT / 2.0);
const DESIRED_FPS: u32 = 60;
const PIXELS_PER_METER: f32 = 1000.0;
const ROTATION_SPEED: f32 = 0.01 * std::f32::consts::PI;

fn main() {
    println!("Hello, world!");
    let (mut ctx, event_loop) = ContextBuilder::new("scientists conceal the bye", "hi")
        .window_setup(WindowSetup::default().title("scientists conceal the bye"))
        .window_mode(WindowMode::default().dimensions(SCREEN_WIDTH, SCREEN_HEIGHT))
        .build()
        .expect("aieee, could not create ggez context!");

    #[rustfmt::skip]
    let parameters = [
            (0.0, std::f32::consts::FRAC_PI_2, 0.09, 0.0),
            (0.425, 0.0, 0.0, 0.0),
            (0.4, 0.0, 0.0, 0.0),
            (0.0, std::f32::consts::FRAC_PI_2, 0.11, 0.0),
            (0.0, -std::f32::consts::FRAC_PI_2, 0.09, 0.0),
            (0.0, 0.0, 0.08, 0.0), // (0.0, 0.0, 0.0, 0.0),
        ];

    let sim = Sim::new(&mut ctx, parameters);

    event::run(ctx, event_loop, sim).unwrap();
}

struct Sim {
    arm_pos: [f32; JOINT_COUNT],
    params: [(f32, f32, f32, f32); JOINT_COUNT],
    target: Vec2,
    target_rotation: f32,
}

impl Sim {
    pub fn new(_ctx: &mut Context, params: [(f32, f32, f32, f32); JOINT_COUNT]) -> Self {
        Self {
            arm_pos: [0.0; JOINT_COUNT],
            params,
            target: Vec2::new(0.5, 0.5),
            target_rotation: 0.0,
        }
    }

    fn joint_positions(&self) -> [Vec2; JOINT_COUNT + 1] {
        let mut output: [Vec2; JOINT_COUNT + 1] = [Vec2::default(); JOINT_COUNT + 1];
        let transforms = forward(&self.arm_pos, &self.params);

        for (i, transform) in transforms.iter().enumerate() {
            output[i] = Vec2::new(transform[(0, 3)], transform[(2, 3)]);
        }
        output
    }

    fn joint_depths(&self) -> [f32; JOINT_COUNT + 1] {
        let mut output = [0.0; JOINT_COUNT + 1];
        let transforms = forward(&self.arm_pos, &self.params);

        for (i, transform) in transforms.iter().enumerate() {
            output[i] = transform[(1, 3)];
        }
        output
    }

    fn target_transform(&self) -> Isometry3<f32> {
        Isometry3::new(
            Vector3::new(self.target.x, 0.0, self.target.y),
            Vector3::y() * self.target_rotation,
        )
    }
}

impl EventHandler for Sim {
    fn update(&mut self, ctx: &mut Context) -> GameResult {
        while ctx.time.check_update_time(DESIRED_FPS) {
            self.arm_pos =
                inverse_kinematics(&self.arm_pos, &self.params, self.target_transform(), 50);
        }
        Ok(())
    }

    fn mouse_wheel_event(
        &mut self,
        _ctx: &mut Context,
        _x: f32,
        y: f32,
    ) -> Result<(), ggez::GameError> {
        self.target_rotation += y * ROTATION_SPEED;

        Ok(())
    }

    fn mouse_motion_event(
        &mut self,
        _ctx: &mut Context,
        x: f32,
        y: f32,
        _dx: f32,
        _dy: f32,
    ) -> GameResult {
        self.target.x = (x - SCREEN_CENTER.0) / PIXELS_PER_METER;
        self.target.y = -(y - SCREEN_CENTER.1) / PIXELS_PER_METER;
        Ok(())
    }

    fn draw(&mut self, ctx: &mut Context) -> GameResult {
        let mut canvas = graphics::Canvas::from_frame(ctx, Color::WHITE);

        let points: [Vec2; JOINT_COUNT + 1] = self.joint_positions().map(|point| {
            Vec2::new(
                point.x * PIXELS_PER_METER + SCREEN_CENTER.0,
                -point.y * PIXELS_PER_METER + SCREEN_CENTER.1,
            )
        });

        let line = Mesh::new_polyline(
            ctx,
            graphics::DrawMode::Stroke(StrokeOptions::default().with_line_width(8.0)),
            &points,
            Color::GREEN,
        )?;
        canvas.draw(&line, DrawParam::new());

        let depths = self.joint_depths();
        for (point, depth) in points.iter().zip(depths) {
            let depth_ratio = ((depth / 0.5 + 1.0) * 0.5).clamp(0.0, 1.0);
            let joint = Mesh::new_circle(
                ctx,
                graphics::DrawMode::fill(),
                *point,
                5.0 + depth_ratio * 7.0,
                0.01,
                Color::BLUE,
            )?;
            canvas.draw(&joint, DrawParam::new());
        }

        let target = Vec2::new(
            self.target.x * PIXELS_PER_METER + SCREEN_CENTER.0,
            -self.target.y * PIXELS_PER_METER + SCREEN_CENTER.1,
        );
        let target_marker = Mesh::new_circle(
            ctx,
            graphics::DrawMode::fill(),
            target,
            12.0,
            0.01,
            Color::RED,
        )?;
        canvas.draw(&target_marker, DrawParam::new());

        canvas.finish(ctx)
    }
}
