#pragma once
#include <string>
#include <optional>
#include <map>
#include <functional>
#include <memory>

namespace NMEA {

    struct GGA {
        std::string utcTime;
        double lat;
        char latDir;
        double lon;
        char lonDir;
        uint8_t fix;
        size_t satsInUse;
        double HDOP;
        double height;
        char heightUnit;
        double geodeSep;
        char geodeSepUnit;
        std::optional<size_t> dgnssAge;
        std::optional<size_t> refStationID;

        void unpackMessage(const std::vector<std::string> &msg);
    };


    struct ZDA {
        std::string utcTime;
        size_t day;
        size_t month;
        size_t year;
        size_t offsetHours;
        size_t offsetMinutes;

        void unpackMessage(const std::vector<std::string> &msg);
    };

    struct IMU {
        std::string utcTime;
        size_t token;
        double roll;
        double pitch;
        double heave;
        double angRateX;
        double angRateY;
        double angRateZ;
        double accRateX;
        double accRateY;
        double accRateZ;

        void unpackMessage(const std::vector<std::string> &msg);
    };

};