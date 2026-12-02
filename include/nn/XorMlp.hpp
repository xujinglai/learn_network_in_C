#pragma once

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace nn {

struct TrainConfig {
    std::size_t epochs = 20000;
    double learning_rate = 0.5;
};

struct TrainingHistory {
    std::vector<double> loss_history;
};

class XorMlp {
public:
    explicit XorMlp(Eigen::Index hidden_size = 4, std::uint32_t seed = 42);

    // inputs is 2 x N with one sample per column. The result contains N
    // probabilities, one sigmoid output for each input column.
    Eigen::RowVectorXd predict(const Eigen::Matrix2Xd& inputs) const;

    // Returns the MSE before this update.
    double train_step(const Eigen::Matrix2Xd& inputs,
                      const Eigen::RowVectorXd& targets,
                      double learning_rate);

    // Returns one pre-update MSE value for every completed epoch.
    TrainingHistory train(const Eigen::Matrix2Xd& inputs,
                          const Eigen::RowVectorXd& targets,
                          const TrainConfig& config);

private:
    Eigen::MatrixXd hidden_weights_;
    Eigen::VectorXd hidden_biases_;
    Eigen::RowVectorXd output_weights_;
    double output_bias_;
};

}  // namespace nn
