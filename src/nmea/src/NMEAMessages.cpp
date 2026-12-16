#include "NMEAMessages.h"

using namespace NMEA;


void GGA::unpackMessage(const std::vector<std::string> &msg) {

};

void ZDA::unpackMessage(const std::vector<std::string> &msg) {

};

void IMU::unpackMessage(const std::vector<std::string> &msg) {
    token = static_cast<size_t>(std::stoull(msg[2]));
    roll = std::stod(msg[3]) * 180 / 3.14;
    pitch = std::stod(msg[4]) * 180 / 3.14;
    heave = std::stod(msg[5]);
    angRateX = std::stod(msg[6]);
    angRateY = std::stod(msg[7]);
    angRateZ = std::stod(msg[8]);
    accRateX = std::stod(msg[9]);
    accRateY = std::stod(msg[10]);
    accRateZ = std::stod(msg[11]);
};