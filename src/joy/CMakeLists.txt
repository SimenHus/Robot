add_library(joy STATIC
    src/Joystick.cpp
)


target_link_libraries(joy PRIVATE nlohmann_json::nlohmann_json)

# Make include folder publicly available
target_include_directories(joy PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)