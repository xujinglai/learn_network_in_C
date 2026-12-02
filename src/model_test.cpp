#include "nn/nn_Module.hpp"

#include <cstddef>
#include <iostream>

int main(void) {
    // 预训练的权重和偏置，直接复制过来
    const Eigen::Matrix<float, 4, 2> W1{
        {4.72992f, 4.38666f},
        {0.282196f, -0.441768f},
        {1.37956f, -2.20151f},
        {6.11283f, 6.35047f},
    };
    const Eigen::Matrix<float, 4, 1> b1{
        {-6.99314f},
        {0.379741f},
        {-1.27333f},
        {-2.7047f},
    };
    const Eigen::Matrix<float, 1, 4> W2{
        {-9.80832f, -1.33956f, 1.41972f, 9.38781f},
    };
    const Eigen::Matrix<float, 1, 1> b2{
        {-3.9747f},
    };

    DataLoader data_loader{
        {
            Eigen::Vector2f(0.0f, 0.0f),
            Eigen::Vector2f(0.0f, 1.0f),
            Eigen::Vector2f(1.0f, 0.0f),
            Eigen::Vector2f(1.0f, 1.0f),
        },
        {
            Eigen::Matrix<float, 1, 1>(0.0f),
            Eigen::Matrix<float, 1, 1>(1.0f),
            Eigen::Matrix<float, 1, 1>(1.0f),
            Eigen::Matrix<float, 1, 1>(0.0f),
        },
    };

    nn_Module net(W1, b1, W2, b2);

    for (std::size_t i = 0; i < data_loader.inputs.size(); ++i) {
        const auto output = net.forward(data_loader.inputs[i]);
        std::cout << data_loader.inputs[i](0, 0) << " XOR "
                  << data_loader.inputs[i](1, 0) << " -> "
                  << output(0, 0) << '\n';
    }
}



