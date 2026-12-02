#include "nn/XorMlp.hpp"

#include <cmath>
#include <random>

namespace {

double sigmoid_value(double value) {
    return 1.0 / (1.0 + std::exp(-value));
}

template <typename Derived>
typename Derived::PlainObject sigmoid(
    const Eigen::MatrixBase<Derived>& values) {
    return values.derived().unaryExpr(
        [](double value) { return sigmoid_value(value); });
}

}  // namespace

namespace nn {

XorMlp::XorMlp(Eigen::Index hidden_size, std::uint32_t seed)
    : hidden_weights_(hidden_size, 2),
      hidden_biases_(Eigen::VectorXd::Zero(hidden_size)),
      output_weights_(Eigen::RowVectorXd::Zero(hidden_size)),
      output_bias_(0.0) {
    std::mt19937 generator(seed);

    const double hidden_limit =
        std::sqrt(6.0 / static_cast<double>(hidden_size + 2));
    const double output_limit =
        std::sqrt(6.0 / static_cast<double>(hidden_size + 1));
    std::uniform_real_distribution<double> hidden_distribution(
        -hidden_limit, hidden_limit);
    std::uniform_real_distribution<double> output_distribution(
        -output_limit, output_limit);

    for (Eigen::Index row = 0; row < hidden_weights_.rows(); ++row) {
        for (Eigen::Index column = 0; column < hidden_weights_.cols();
             ++column) {
            hidden_weights_(row, column) = hidden_distribution(generator);
        }
    }
    for (Eigen::Index column = 0; column < output_weights_.cols();
         ++column) {
        output_weights_(column) = output_distribution(generator);
    }
}

Eigen::RowVectorXd XorMlp::predict(
    const Eigen::Matrix2Xd& inputs) const {
    Eigen::MatrixXd hidden_pre_activation = hidden_weights_ * inputs;
    hidden_pre_activation.colwise() += hidden_biases_;
    const Eigen::MatrixXd hidden_activations =
        sigmoid(hidden_pre_activation);

    Eigen::RowVectorXd output_pre_activation =
        output_weights_ * hidden_activations;
    output_pre_activation.array() += output_bias_;
    return sigmoid(output_pre_activation);
}

double XorMlp::train_step(const Eigen::Matrix2Xd& inputs,
                          const Eigen::RowVectorXd& targets,
                          double learning_rate) {
    const Eigen::Index sample_count = inputs.cols();

    Eigen::MatrixXd hidden_pre_activation = hidden_weights_ * inputs;
    hidden_pre_activation.colwise() += hidden_biases_;
    const Eigen::MatrixXd hidden_activations =
        sigmoid(hidden_pre_activation);

    Eigen::RowVectorXd output_pre_activation =
        output_weights_ * hidden_activations;
    output_pre_activation.array() += output_bias_;
    const Eigen::RowVectorXd output_activations =
        sigmoid(output_pre_activation);

    const double loss =
        (output_activations - targets).squaredNorm() /
        static_cast<double>(sample_count);

    const double gradient_scale =
        2.0 / static_cast<double>(sample_count);
    // dMSE/dZ2 = (2/N) * (A2-Y) * A2 * (1-A2)
    const Eigen::RowVectorXd output_gradient =
        gradient_scale * (output_activations.array() - targets.array()) *
        output_activations.array() *
        (1.0 - output_activations.array());

    const Eigen::RowVectorXd output_weight_gradient =
        output_gradient * hidden_activations.transpose();
    const double output_bias_gradient = output_gradient.sum();

    // dMSE/dZ1 = W2^T * dMSE/dZ2 * A1 * (1-A1)
    Eigen::MatrixXd hidden_gradient =
        output_weights_.transpose() * output_gradient;
    hidden_gradient.array() *= hidden_activations.array() *
                               (1.0 - hidden_activations.array());

    const Eigen::MatrixXd hidden_weight_gradient =
        hidden_gradient * inputs.transpose();
    const Eigen::VectorXd hidden_bias_gradient =
        hidden_gradient.rowwise().sum();

    hidden_weights_ -= learning_rate * hidden_weight_gradient;
    hidden_biases_ -= learning_rate * hidden_bias_gradient;
    output_weights_ -= learning_rate * output_weight_gradient;
    output_bias_ -= learning_rate * output_bias_gradient;

    return loss;
}

TrainingHistory XorMlp::train(const Eigen::Matrix2Xd& inputs,
                              const Eigen::RowVectorXd& targets,
                              const TrainConfig& config) {
    TrainingHistory history;
    history.loss_history.reserve(config.epochs);
    for (std::size_t epoch = 0; epoch < config.epochs; ++epoch) {
        history.loss_history.push_back(
            train_step(inputs, targets, config.learning_rate));
    }
    return history;
}

}  // namespace nn
