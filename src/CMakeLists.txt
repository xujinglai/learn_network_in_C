add_library(core STATIC Mat.c)                                          # 将Mat.c编译成静态库，并添加到名为core的库中
target_include_directories(core PUBLIC ${PROJECT_SOURCE_DIR}/inc)       # 添加头文件的搜索路径

add_executable(learn_network_in_C main.c)                               # 添加main.c的可执行文件
target_link_libraries(learn_network_in_C PRIVATE core)                  # 链接Mat.c
