#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <memory>
#include <iostream>

#include "NMEAMessages.h"

namespace NMEA  {

inline const char checksumFlag_ = '*';

std::vector<std::string> splitMessage(const std::string &msg, size_t start);

template <typename T>
extern T processBuffer(const std::string &buf) {
    size_t startOfMessage = buf.find("$");
    std::vector<std::string> msg = NMEA::splitMessage(buf, startOfMessage);

    T result;
    result.unpackMessage(msg);

    return result;
}


bool isNMEAMessage(const std::string &buf);


};