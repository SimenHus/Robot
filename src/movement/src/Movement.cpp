#include "Movement.h"


std::string Movement::serializeCommand(const Movement::Command &cmd) {
    return std::format(R"({{
        "timestamp": "{}",
        "left_motor": "{}",
        "right_motor": "{}",
        "stop_signal": "{}",
        "action_signal": "{}",
        "type": "{}"
        }})",
        cmd.timestamp, cmd.leftMotor, cmd.rightMotor, cmd.stopSignal, cmd.actionSignal, cmd.type
    );
}