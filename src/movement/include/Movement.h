#pragma once

#include <format>
#include <string>


namespace Movement {

struct Command {
    double timestamp;
    float leftMotor; // -1 to 1
    float rightMotor; // -1 to 1
    int stopSignal; // Stop the vehicle command
    int actionSignal; // Action command for some arbitrary action
    std::string type = "cmd";
};

std::string serializeCommand(const Command &cmd);

};