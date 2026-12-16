add_library(util STATIC
    src/Networking.cpp
)

# Make include folder publicly available
target_include_directories(util PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)