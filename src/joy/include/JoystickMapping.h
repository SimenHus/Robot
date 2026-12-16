#pragma once


namespace Joystick {

struct AxisBinding {
    size_t index;
    float scale = 1.0;
};

struct ButtonBinding {
    size_t index;
};

struct AxisSettings {
    float deadZone = 0.15;
    float scale = 1.0;
    bool invert = false;
};


struct JoystickControls {
    AxisBinding forwardMovement;
    AxisBinding rotationalMovement;
    ButtonBinding stop;
    ButtonBinding action;

    AxisSettings axisSettings;
};


// PS4 mapping
// static const std::string axes[8] = {"LStickLR", "LStickUD", "LTrigger", "RStickLR",
//                                     "RStickUD", "RTrigger", "DPadLR", "DPadUD"};
// static const std::string buttons[13] = {"Cross", "Circle", "Triangle", "Square", "LBumper", "RBumper",
//                                         "LTrigger", "RTrigger", "Share", "Options", "PSButton",
//                                         "LStickButton", "RStickButton"};
constexpr JoystickControls PS4 {
    {1, 1.0f}, // Left stick up down
    {0, 1.0f}, // Left stick right left
    {3}, // Square
    {0}, // Cross
    {0.15f, 1.0f, false} // Deadzone, scale, inverted
};


constexpr JoystickControls WebInterface {
    {1, 1.0f},
    {0, 1.0f},
    {0},
    {1},
    {0.1f, 1.0f, false}
};



};
