#include "nn/XorMlp.hpp"

#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>

namespace {

constexpr std::size_t kEpochs = 20000;
constexpr double kLearningRate = 1e-2;
constexpr Eigen::Index kHiddenSize = 4;
constexpr std::uint32_t kSeed = 42;

}  // namespace

int main(void) {
    Eigen::Matrix2Xd inputs({
        {0.0, 0.0, 1.0, 1.0},
        {0.0, 1.0, 0.0, 1.0},
    });
    Eigen::RowVectorXd targets({{0.0, 1.0, 1.0, 0.0}});

    nn::XorMlp network(kHiddenSize, kSeed);

    std::cout << "Training XOR"
              << " (hidden=" << kHiddenSize
              << ", epochs=" << kEpochs
              << ", learning_rate=" << kLearningRate
              << ", seed=" << kSeed << ")\n";

    const nn::TrainingHistory history = network.train(inputs, targets, {kEpochs, kLearningRate});

    std::cout << std::fixed << std::setprecision(6);
    for (std::size_t index = 999;
         index < history.loss_history.size(); index += 1000) {
        std::cout << "epoch " << std::setw(6) << index + 1
                  << "  loss " << history.loss_history[index] << '\n';
    }

    const Eigen::RowVectorXd predictions = network.predict(inputs);
    const double final_mse =
        (predictions - targets).squaredNorm() /
        static_cast<double>(inputs.cols());

    std::cout << "\ninputs -> target / prediction\n";
    bool all_correct = true;
    for (Eigen::Index index = 0; index < inputs.cols(); ++index) {
        std::cout << "  " << inputs(0, index) << ' '
                  << inputs(1, index) << " -> "
                  << targets(index) << " / "
                  << std::setw(8) << predictions(index) << '\n';

        const bool predicted_one = predictions(index) >= 0.5;
        const bool target_one = targets(index) >= 0.5;
        all_correct = all_correct && predicted_one == target_one;
    }

    std::cout << "final_mse: " << final_mse << '\n'
              << "classification: "
              << (all_correct ? "PASS" : "FAIL") << '\n';

    return all_correct ? 0 : 1;
}
