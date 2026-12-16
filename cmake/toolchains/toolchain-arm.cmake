# SEE https://cmake.org/cmake/help/book/mastering-cmake/chapter/Cross%20Compiling%20With%20CMake.html for details

# Target system information
set(CMAKE_SYSTEM_NAME Linux) # We're targeting a Linux system
set(CMAKE_SYSTEM_PROCESSOR arm) # Target CPU architecture

# (Optional) Where the target root filesystem is, if you have one (or if not found by cmake automatically)
set(CMAKE_FIND_ROOT_PATH /usr/arm-linux-gnueabihf)

# Specify the cross compiler
set(CMAKE_C_COMPILER arm-linux-gnueabihf-gcc) # Need to be installed
set(CMAKE_CXX_COMPILER arm-linux-gnueabihf-g++) # Need to be installed


# Adjust the default search paths so CMake looks in the target sysroot first
# This is useful if you have ARM libraries/headers in a sysroot.
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)