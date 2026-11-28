use burn::{
    module::Module,
    nn::{
        Linear, LinearConfig, PaddingConfig2d, Relu, Sigmoid,
        conv::{Conv2d, Conv2dConfig},
        pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig, MaxPool2d, MaxPool2dConfig},
    },
    tensor::Tensor,
    train::{InferenceStep, RegressionOutput, TrainOutput, TrainStep},
};

use crate::batcher::DetectionBatch;

pub const IMAGE_SIZE: usize = 128;
pub const OUTPUT_SIZE: usize = 20;

#[derive(Module, Debug)]
pub struct DetectionModel {
    conv1: Conv2d,
    conv2: Conv2d,
    conv3: Conv2d,
    pool: MaxPool2d,
    adaptive_pool: AdaptiveAvgPool2d,
    relu: Relu,
    sigmoid: Sigmoid,
    head: Linear,
}

impl DetectionModel {
    pub fn new(device: &burn::tensor::Device) -> Self {
        Self {
            conv1: Conv2dConfig::new([3, 16], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            conv2: Conv2dConfig::new([16, 32], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            conv3: Conv2dConfig::new([32, 64], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            pool: MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init(),
            adaptive_pool: AdaptiveAvgPool2dConfig::new([4, 4]).init(),
            relu: Relu::new(),
            sigmoid: Sigmoid::new(),
            head: LinearConfig::new(64 * 4 * 4, OUTPUT_SIZE).init(device),
        }
    }

    pub fn forward(&self, images: Tensor<4>) -> Tensor<2> {
        let features = self.relu.forward(self.conv1.forward(images));
        let features = self.pool.forward(features);
        let features = self.relu.forward(self.conv2.forward(features));
        let features = self.pool.forward(features);
        let features = self.relu.forward(self.conv3.forward(features));
        let features = self.pool.forward(features);
        let features = self.adaptive_pool.forward(features);

        self.sigmoid
            .forward(self.head.forward(features.flatten(1, 3)))
    }
}

impl TrainStep for DetectionModel {
    type Input = DetectionBatch;
    type Output = RegressionOutput;

    fn step(&self, item: Self::Input) -> TrainOutput<Self::Output> {
        let prediction = self.forward(item.images);
        let loss = (prediction.clone() - item.targets.clone())
            .powi_scalar(2)
            .mean();
        let output = RegressionOutput::new(loss.clone(), prediction, item.targets);

        TrainOutput::new(self, loss.backward(), output)
    }
}

impl InferenceStep for DetectionModel {
    type Input = DetectionBatch;
    type Output = RegressionOutput;

    fn step(&self, item: Self::Input) -> Self::Output {
        let prediction = self.forward(item.images);
        let loss = (prediction.clone() - item.targets.clone())
            .powi_scalar(2)
            .mean();

        RegressionOutput::new(loss, prediction, item.targets)
    }
}
