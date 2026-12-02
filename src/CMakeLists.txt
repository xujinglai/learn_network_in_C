add_library(nn_core INTERFACE)
target_include_directories(nn_core INTERFACE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(nn_core INTERFACE Eigen3::Eigen)

add_executable(xor_train train.cpp)
target_link_libraries(xor_train PRIVATE nn_core)

add_executable(model_test model_test.cpp)
target_link_libraries(model_test PRIVATE nn_core)

# 编译器配置
target_compile_features(nn_core INTERFACE cxx_std_17)
set_target_properties(xor_train model_test PROPERTIES CXX_EXTENSIONS OFF)

