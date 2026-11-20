use nalgebra::{DMatrix, DVector, Isometry3, Matrix4, Rotation3, UnitQuaternion, Vector3, Vector6};

pub const JOINT_COUNT: usize = 6;

pub fn forward(
    thetas: &[f32],
    dh_table: &[(f32, f32, f32, f32); JOINT_COUNT],
) -> Vec<Matrix4<f32>> {
    let n = thetas.len();
    let mut transforms: Vec<Matrix4<f32>> = Vec::with_capacity(n + 1);
    let mut current = Matrix4::identity();
    transforms.push(current);

    for (i, &theta) in thetas.iter().enumerate() {
        let (a, alpha, d, theta_offset) = dh_table[i];
        let t_i = dh_transform(a, alpha, d, theta + theta_offset);
        current = current * t_i;
        transforms.push(current);
    }

    transforms
}

pub fn compute_jacobian(
    thetas: &[f32],
    dh_table: &[(f32, f32, f32, f32); JOINT_COUNT],
) -> DMatrix<f32> {
    let n = thetas.len();
    let transforms = forward(thetas, dh_table);

    let p_ee = transforms
        .last()
        .unwrap()
        .fixed_view::<3, 1>(0, 3)
        .into_owned();
    let mut jacobian = DMatrix::zeros(6, n);

    for i in 0..n {
        let t_prev = transforms[i];

        let z_prev: Vector3<f32> = t_prev.fixed_view::<3, 1>(0, 2).into_owned();
        let p_prev: Vector3<f32> = t_prev.fixed_view::<3, 1>(0, 3).into_owned();

        let j_linear = z_prev.cross(&(p_ee - p_prev));
        let j_angular = z_prev;

        jacobian
            .column_mut(i)
            .fixed_view_mut::<3, 1>(0, 0)
            .copy_from(&j_linear);
        jacobian
            .column_mut(i)
            .fixed_view_mut::<3, 1>(3, 0)
            .copy_from(&j_angular);
    }

    jacobian
}

pub fn dh_transform(a: f32, alpha: f32, d: f32, theta: f32) -> Matrix4<f32> {
    Matrix4::from_axis_angle(&Vector3::z_axis(), theta)
        * Matrix4::new_translation(&Vector3::new(0.0, 0.0, d))
        * Matrix4::new_translation(&Vector3::new(a, 0.0, 0.0))
        * Matrix4::from_axis_angle(&Vector3::x_axis(), alpha)
}

pub fn inverse_kinematics(
    current_thetas: &[f32; JOINT_COUNT],
    dh_table: &[(f32, f32, f32, f32); JOINT_COUNT],
    target: Isometry3<f32>,
    max_iters: usize,
) -> [f32; JOINT_COUNT] {
    let mut thetas = *current_thetas;
    let alpha = 0.5;

    for _ in 0..max_iters {
        let transforms = forward(&thetas, dh_table);
        let ee_transform = transforms.last().unwrap();
        let error: Vector6<f32> = compute_6d_error(&ee_transform, &target);

        let pos_err = error.fixed_rows::<3>(0).norm();
        let rot_err = error.fixed_rows::<3>(3).norm();

        if pos_err < 1.0e-4 && rot_err < 1.0e-3 {
            break;
        }

        let jacobian = compute_jacobian(&thetas, dh_table);
        let p_inverse = dls_pseudo_inverse(&jacobian, 0.05);
        let delta_thetas = p_inverse * error;

        for i in 0..JOINT_COUNT {
            thetas[i] += alpha * delta_thetas[i];
        }
    }

    return thetas;
}

pub fn inverse_kinematics_null_space(
    current_thetas: &[f32; JOINT_COUNT],
    dh_table: &[(f32, f32, f32, f32); JOINT_COUNT],
    min_limits: &[f32; JOINT_COUNT],
    max_limits: &[f32; JOINT_COUNT],
    target: Isometry3<f32>,
    max_iters: usize,
) -> [f32; JOINT_COUNT] {
    let mut thetas = *current_thetas;
    let alpha = 0.5;
    let k_secondary = 0.1; // null space avoidance weight

    for _ in 0..max_iters {
        let transforms = forward(&thetas, dh_table);
        let error: Vector6<f32> = compute_6d_error(&transforms.last().unwrap(), &target);

        let pos_err = error.fixed_rows::<3>(0).norm();
        let rot_err = error.fixed_rows::<3>(3).norm();

        if pos_err < 1.0e-4 && rot_err < 1.0e-3 {
            break;
        }

        let jacobian = compute_jacobian(&thetas, dh_table);
        let p_inverse = dls_pseudo_inverse(&jacobian, 0.05); // n x 6 matrxi

        let delta_primary = &p_inverse * error;

        let identity = DMatrix::identity(JOINT_COUNT, JOINT_COUNT);
        let null_space = identity - (&p_inverse * &jacobian);

        let grad_limits = joint_limit_cost_gradient(&thetas, min_limits, max_limits);
        let delta_secondary = null_space * (k_secondary * grad_limits);

        let delta_thetas = delta_primary + delta_secondary;

        for i in 0..JOINT_COUNT {
            thetas[i] += alpha * delta_thetas[i];
        }
    }

    return thetas;
}

fn joint_limit_cost_gradient(
    thetas: &[f32; JOINT_COUNT],
    min_limits: &[f32; JOINT_COUNT],
    max_limits: &[f32; JOINT_COUNT],
) -> DVector<f32> {
    let mut grad: DVector<f32> = DVector::zeros(JOINT_COUNT);

    for i in 0..JOINT_COUNT {
        let min = min_limits[i];
        let max = max_limits[i];
        let center = (min + max) / 2.0;
        let range = max - min;

        grad[i] = -2.0 * (thetas[i] - center) / (range * range);
    }

    grad
}

pub fn compute_6d_error(current_t: &Matrix4<f32>, target: &Isometry3<f32>) -> Vector6<f32> {
    let pos_cur: Vector3<f32> = current_t.fixed_view::<3, 1>(0, 3).into_owned();
    let rot_mat = current_t.fixed_view::<3, 3>(0, 0).into_owned();
    let rot_cur = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(rot_mat));

    let pos_err = target.translation.vector - pos_cur;

    let unscaled_rot_err = target.rotation * rot_cur.inverse();
    let rot_err = unscaled_rot_err.scaled_axis();

    Vector6::new(
        pos_err.x, pos_err.y, pos_err.z, rot_err.x, rot_err.y, rot_err.z,
    )
}

pub fn dls_pseudo_inverse(jacobian: &DMatrix<f32>, lambda: f32) -> DMatrix<f32> {
    let (rows, _cols) = jacobian.shape();

    let identity = DMatrix::<f32>::identity(rows, rows);

    let j_jt = jacobian * jacobian.transpose();
    let damped = j_jt + identity * (lambda * lambda);

    let damped_inv = damped.try_inverse().expect("damped inverse");

    jacobian.transpose() * damped_inv
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toast() {
        println!("Hello, world!");

        #[rustfmt::skip]
        let parameters = [
            (0.0, std::f32::consts::FRAC_PI_2, 0.089159, 0.0),
            (-0.425, 0.0, 0.0, 0.0),
            (-0.39225, 0.0, 0.0, 0.0),
            (0.0, std::f32::consts::FRAC_PI_2, 0.10915, 0.0),
            (0.0, -std::f32::consts::FRAC_PI_2, 0.09465, 0.0),
            (0.0, 0.0, 0.0823, 0.0), // (0.0, 0.0, 0.0, 0.0),
        ];
        let target = Isometry3::new(
            Vector3::new(1.0, 1.0, 1.0),
            Vector3::y() * 0.4 * std::f32::consts::PI,
        );

        let x = inverse_kinematics(&[0.0; JOINT_COUNT], &parameters, target, 500);
        println!("{:#?}", x);
    }
}
