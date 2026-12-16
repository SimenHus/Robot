#include "Joystick.h"


using nlohmann::json;


// JSON functions according to https://json.nlohmann.me/features/arbitrary_types/
void Joystick::to_json(json &j, const Joystick::JoystickMessage &joy) {
    j = json {
        {"timestamp", joy.timestamp},
        {"name", joy.name},
        {"axes", joy.axes},
        {"buttons", joy.buttons}
    };
}


void Joystick::from_json(const json &j, Joystick::JoystickMessage &joy) {
    j.at("timestamp").get_to(joy.timestamp);
    j.at("name").get_to(joy.name);
    j.at("axes").get_to(joy.axes);
    j.at("buttons").get_to(joy.buttons);
}

    
bool Joystick::deserializeMessage(const std::string &msg, Joystick::JoystickMessage &joy) {
    json data = json::parse(msg);

    // Not valid joystick message
    if (!data.contains("name")) {
        return false;
    }

    joy = data;
    return true;
}


float Joystick::readAxis(const Joystick::JoystickMessage &joy, const Joystick::AxisBinding &binding, const Joystick::AxisSettings &settings) {
    if (binding.index >= joy.axes.size()) {
        return 0.0f; // Binding out of bounds, not a good sign
    }

    float value = joy.axes[binding.index] * binding.scale; // Scale value

    if (settings.invert) {
        value = -value; // Invert value if enabled in settings
    }

    value = std::clamp(value, -1.0f, 1.0f); // Clamp value to -1 1

    const float magnitude = std::abs(value);
    if (magnitude <= settings.deadZone) {
        return 0.0f; // Return 0 if value is withing deadzone
    }

    // Scale the region outside the deadzone to 0-1 instead, and keep the sign
    value = std::copysign((magnitude - settings.deadZone) / (1.0f - settings.deadZone), value);

    return std::clamp(value, -1.0f, 1.0f);
}


bool Joystick::readButton(const Joystick::JoystickMessage &joy, const Joystick::ButtonBinding &binding) {
    return binding.index < joy.buttons.size() && joy.buttons[binding.index] != 0; // Index is in vector and index is true
}

Joystick::Command Joystick::readJoystick(const Joystick::JoystickMessage &joy, const Joystick::JoystickControls &controls) {
    return {
        Joystick::readAxis(joy, controls.forwardMovement, controls.axisSettings),
        Joystick::readAxis(joy, controls.rotationalMovement, controls.axisSettings),
        Joystick::readButton(joy, controls.stop),
        Joystick::readButton(joy, controls.action)
    };
}
