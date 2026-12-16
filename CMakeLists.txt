# Define minimum CMAKE version and set current project version
cmake_minimum_required(VERSION 3.20)
project(JankBot VERSION 2.0)

# Set C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)


include(FetchContent)

if(NOT EXISTS "${PROJECT_SOURCE_DIR}/external/asio")
    FetchContent_Populate(
        asio
        GIT_REPOSITORY https://github.com/chriskohlhoff/asio.git
        GIT_TAG asio-1-38-2
        SOURCE_DIR ${PROJECT_SOURCE_DIR}/external/asio
    )
endif()

if(NOT EXISTS "${PROJECT_SOURCE_DIR}/external/crow")
    FetchContent_Populate(
        crow
        GIT_REPOSITORY https://github.com/CrowCpp/Crow.git
        GIT_TAG v1.3.4
        SOURCE_DIR ${PROJECT_SOURCE_DIR}/external/crow
    )
endif()

if(NOT EXISTS "${PROJECT_SOURCE_DIR}/external/json")
    FetchContent_Populate(
        json
        URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
        SOURCE_DIR ${PROJECT_SOURCE_DIR}/external/json
    )
endif()
    

# Set imported modules variables
set(CROW_USE_BOOST OFF)
set(ASIO_INCLUDE_DIR ${CMAKE_SOURCE_DIR}/external/asio/include)

# Add subdirectories. Needed to include libraries
add_subdirectory(src/nmea)
add_subdirectory(src/util)
add_subdirectory(src/web)
add_subdirectory(src/joy)
add_subdirectory(src/movement)
add_subdirectory(executables)

# Add external directories
add_subdirectory(external/crow)
add_subdirectory(external/json)

# # Generate executable named RobotWars and link main.cpp and Application.cpp
# add_executable(JankBot src/main.cpp src/core/Application.cpp)
add_executable(JankBot src/main.cpp)

# Include downloaded headers
# target_include_directories(JankBot PRIVATE ${ASIO_INCLUDE_DIR})


# # Link libraries to RobotWars
target_link_options(JankBot PRIVATE -static-libstdc++ -static-libgcc -static)
target_link_libraries(JankBot PRIVATE movement nmea util web joy Crow::Crow nlohmann_json::nlohmann_json)

# Copy all assets to the build folder for easier development
file(COPY ${CMAKE_SOURCE_DIR}/assets DESTINATION ${CMAKE_BINARY_DIR})
file(COPY ${CMAKE_SOURCE_DIR}/static DESTINATION ${CMAKE_BINARY_DIR})