#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <vector>
using namespace std;

struct DataLoader {
    vector<Eigen::Matrix<float, 2, 1>> inputs;
    vector<Eigen::Matrix<float, 1, 1>> targets;
};

class nn_Module {
public:
    nn_Module(){
        W1.setRandom();
        b1.setRandom();
        W2.setRandom();
        b2.setRandom();
    }

    nn_Module(const Eigen::Matrix<float, 4, 2>& W1,
              const Eigen::Matrix<float, 4, 1>& b1,
              const Eigen::Matrix<float, 1, 4>& W2,
              const Eigen::Matrix<float, 1, 1>& b2)
        : W1(W1), b1(b1), W2(W2), b2(b2) {}

    Eigen::VectorXf sigmoid(const Eigen::VectorXf& z) {
        return (1.0f / (1.0f + (-z.array()).exp())).matrix();
    }

    Eigen::Matrix<float, 1, 1> forward(const Eigen::Matrix<float, 2, 1>& input) {
        X = input;
        H = sigmoid(W1 * X + b1);
        Y_hat = sigmoid(W2 * H + b2);
        return Y_hat;
    }

    float loss_fn(Eigen::Matrix<float, 1, 1> Y_hat, Eigen::Matrix<float, 1, 1> Y){
        loss = (Y_hat - Y).squaredNorm();
        this->Y = Y;
        return loss;
    }

    void backward(){
        // 网络的梯度
        Eigen::Matrix<float, 4, 2> d_W1;
        Eigen::Matrix<float, 4, 1> d_b1;
        Eigen::Matrix<float, 1, 4> d_W2;
        Eigen::Matrix<float, 1, 1> d_b2;

        // 计算输出层的梯度
        Eigen::Matrix<float, 1, 1> delta_2; // L 对 Z2的导数
        Eigen::Matrix<float, 4, 1> delta_1; // L 对 Z1的导数
        // delta2 = (2/N) * (Y_hat-Y) ⊙ Y_hat ⊙ (1-Y_hat)
        delta_2 = (2 / 1.0f * (Y_hat - Y).array() * Y_hat.array() * (1 - Y_hat.array())).matrix();
        // delta1 = (W2^T * delta2) ⊙ H ⊙ (1-H)
        delta_1 = ((W2.transpose() * delta_2).array() * H.array() * (1.0f - H.array())).matrix();

        d_W1 = delta_1 * X.transpose();
        d_b1 = delta_1 * Eigen::Matrix<float, 1, 1>::Ones();
        d_W2 = delta_2 * H.transpose();
        d_b2 = delta_2 * Eigen::Matrix<float, 1, 1>::Ones();

        // 每个样本立即更新一次参数
        W1 -= lr * d_W1;
        b1 -= lr * d_b1;
        W2 -= lr * d_W2;
        b2 -= lr * d_b2;
    }

    const Eigen::Matrix<float, 4, 2>& get_W1() const { return W1; }
    const Eigen::Matrix<float, 4, 1>& get_b1() const { return b1; }
    const Eigen::Matrix<float, 1, 4>& get_W2() const { return W2; }
    const Eigen::Matrix<float, 1, 1>& get_b2() const { return b2; }



private:
    // learning rate
    float lr = 0.01f;

    // 网络状态
    Eigen::Matrix<float, 2, 1> X;       // 输入
    Eigen::Matrix<float, 4, 1> H;       // 隐藏层
    Eigen::Matrix<float, 1, 1> Y_hat;   // 输出层
    Eigen::Matrix<float, 1, 1> Y;       // 目标输出
    float loss = 0.0f;

    // 网络的权重与偏置
    Eigen::Matrix<float, 4, 2> W1;
    Eigen::Matrix<float, 4, 1> b1;
    Eigen::Matrix<float, 1, 4> W2;
    Eigen::Matrix<float, 1, 1> b2;

};  
