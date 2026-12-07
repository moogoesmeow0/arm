# Robot arm simulation

The simulation crate now provides `SimArm`, an `ArmControl` implementation
backed by the existing inverse-kinematics model, and a webcam-driven GUI. The
simulator and annotated camera feed open in separate windows. The
end-effector camera is disabled; the Linux base-camera feed is processed by
`vision`, and bowl targets are sent through `RobotOperator` to the simulated
arm.

```sh
cargo run -p simulation -- vision-yolox-tiny.bpk
```

By default the app reads `/dev/video0` at 640x480 and maps the full image to
X=[-0.7, 0.7]m, Z=[0.0, 0.9]m at base Y=0. It selects a supported MJPEG/JPEG,
YUYV, YU12/YV12, or RGB3/BGR3 mode. Override the device and the axis-aligned
workspace mapping for your camera setup:

```sh
cargo run -p simulation -- vision-yolox-tiny.bpk /dev/video1 -0.5 0.5 0.1 0.8 0.6
```

The four numbers are X-min, X-max, Z-min, and Z-max in meters; the final
optional number is the detection confidence threshold. The camera must view the
arm's X/Z plane, and the bowl must be at the configured fixed Y depth. This
simple affine mapping does not estimate depth or perform camera calibration.
The simulator only models the arm in a simplified scene; it is not a hardware
controller and does not model collisions or real robot safety limits. Webcam
capture currently uses Linux V4L2.
Camera startup/capture diagnostics are written to stderr, and the camera
window title reports whether it is opening, waiting for frames, live, or in
error. Launch from a terminal to see those diagnostics.

To change only the threshold, pass it after the camera device:

```sh
cargo run -p simulation -- vision-yolox-tiny.bpk /dev/video1 0.6
```
