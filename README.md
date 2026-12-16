# Jankbot7
Big bot with big tings


# Toolchain for cross compilation
cmake -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/toolchain-arm.cmake ..
cmake --build .


# Transfer to JB7 example
scp ./tests/test_mru dev@192.168.1.21:/home/dev/simen/mru_test/
scp ./tests/subscriber dev@192.168.1.21:/home/dev/simen/node_test/
scp ./tests/publisher dev@192.168.1.21:/home/dev/simen/node_test/