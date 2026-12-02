# C++ / Eigen XOR Neural Network

一个用于学习神经网络基础的教学型实现：使用 C++17、Eigen 和手写反向传播，
训练固定拓扑的 `2-H-1` 全连接网络学习 XOR。

## 构建

需要 CMake 3.16+、支持 C++17 的编译器，以及 Eigen 3.4+。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

## 运行

```bash
./build/src/xor_train
```

程序固定使用 4 个隐藏单元、学习率 `0.5`、20,000 轮训练和随机种子 `42`。

程序退出码：

- `0`：四个 XOR 分类结果全部正确
- `1`：训练完成，但分类结果未全部正确

## 网络结构

网络按列处理样本：

```text
Z1 = W1 X + b1
A1 = sigmoid(Z1)
Z2 = W2 A1 + b2
A2 = sigmoid(Z2)
```

训练使用全批量均方误差和普通梯度下降：

```text
MSE = mean((A2 - Y)^2)
```

权重采用 Xavier/Glorot 均匀初始化，偏置初始化为零。`nn_core` 静态库包含网络
实现，`xor_train` 只负责 XOR 数据和结果展示。
