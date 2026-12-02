#include "nn/nn_Module.hpp"
#include <cstddef>
#include <iostream>


int main(void) {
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

    nn_Module net;

    for (std::size_t epoch = 0; epoch < 200000; ++epoch) {
        float epoch_loss = 0.0f;

        for (std::size_t i = 0; i < data_loader.inputs.size(); ++i) {
            const auto output = net.forward(data_loader.inputs[i]);
            epoch_loss += net.loss_fn(output, data_loader.targets[i]);
            net.backward();
        }

        epoch_loss /= static_cast<float>(data_loader.inputs.size());

        if ((epoch + 1) % 10000 == 0) {
            std::cout << "epoch " << epoch + 1
                      << " loss " << epoch_loss << '\n';
        }
    }
    void show_result(const DataLoader& data_loader, nn_Module& net);
    show_result(data_loader, net);
}

void show_result(const DataLoader& data_loader, nn_Module& net) {
    cout << endl << endl ;
    cout << "----------------------Final results after training:----------------------" << endl;
    for (std::size_t i = 0; i < data_loader.inputs.size(); ++i) {
        const auto output = net.forward(data_loader.inputs[i]);
        std::cout << data_loader.inputs[i](0, 0) << " XOR "
                  << data_loader.inputs[i](1, 0) << " -> "
                  << output(0, 0) << '\n';
    }

    std::cout << "\nW1 (4x2):\n" << net.get_W1()
              << "\n\nb1 (4x1):\n" << net.get_b1()
              << "\n\nW2 (1x4):\n" << net.get_W2()
              << "\n\nb2 (1x1):\n" << net.get_b2() << '\n';
}
