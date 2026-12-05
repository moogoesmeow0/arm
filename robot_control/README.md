# Robot control

`robot_control` connects the `vision` crate to a hardware-specific arm adapter.
It selects the highest-confidence bowl detection above a configurable
threshold, localizes the bowl in the arm base frame, adds a vertical clearance,
and requests a pose with the tool pointing down.

The base camera can be used for initial targeting. After the arm moves, capture
a new end-effector camera frame and call the same API with
`Camera::EndEffector` to refine the target. `TargetProjector` must convert
image-space detections into metric base-frame positions using camera
calibration, depth, and the current arm pose; a 2D box by itself cannot provide
3D position.

Implement `ArmControl` for the robot driver. It must report the live tool pose
and enforce workspace/joint limits, safe velocity, collision checks, and
emergency-stop behavior in `move_to`. This crate does not include camera
capture, calibration, path planning, or a hardware driver, and is not by itself
suitable for controlling a physical feeding robot.
