#pragma once
#include <string>
#include <nlohmann/json.hpp>
#include <vector>

#include "JoystickMapping.h"

using nlohmann::json;
namespace Joystick {


struct JoystickMessage {
    double timestamp;
    std::string name;
    std::vector<float> axes;
    std::vector<int> buttons;
};


struct Command {
    float forwardMovement;
    float rotationalMovement;
    bool stopSignal;
    bool actionSignal;
};


void to_json(json &j, const JoystickMessage &joy);
void from_json(const json &j, JoystickMessage &joy);
bool deserializeMessage(const std::string &msg, JoystickMessage &joy);


Command readJoystick(const JoystickMessage &joy, const JoystickControls &controls);
float readAxis(const JoystickMessage &joy, const AxisBinding &binding, const AxisSettings &setting);
bool readButton(const JoystickMessage &joy, const ButtonBinding &binding);


};