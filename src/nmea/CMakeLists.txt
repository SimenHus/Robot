add_library(nmea STATIC
    src/NMEAParser.cpp
    src/NMEAMessages.cpp
)

# target_link_libraries(mru PRIVATE util)

# Make include folder publicly available
target_include_directories(nmea PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)