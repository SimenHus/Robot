#include <thread>
#include <vector>
#include <atomic>


#include "WebServer.h"
#include "NMEA.h"
#include "ThreadSafeQueue.h"
#include "Networking.h"
#include "Joystick.h"
#include "Movement.h"

// HANDLE CTRL+C from terminal
std::atomic<bool> running = true;
// WINDOWS
#ifdef _WIN32
#include <windows.h>



///////////////////////
// SETUP
///////////////////////

BOOL WINAPI CtrlHandler(DWORD fdwCtrlType) {
    std::cout << "STOPPING PROGRAM" << std::endl;
    switch (fdwCtrlType) {
        case CTRL_C_EVENT:
            running = false;
            return TRUE; // Signal handled
        default:
            return FALSE;
    }
}

void SetupSignalHandler() {
    if (!SetConsoleCtrlHandler(WindowsCtrlHandler, TRUE)) {
        std::cerr << "Error: Could not set Windows console control handler.\n";
    }
}

void sleepFunc(int sleepMs) {
    Sleep(sleepMs);
}

// LINUX
#else
#include <csignal>
#include <cstring>
#include <unistd.h>

void LinuxSignalHandler(int signum) {
    running = false;
}

void SetupSignalHandler() {
    struct sigaction action;
    std::memset(&action, 0, sizeof(action));
    action.sa_handler = LinuxSignalHandler;
    
    // Restart interrupted system calls instead of failing them
    action.sa_flags = SA_RESTART; 

    // Block other signals while handling this one
    sigemptyset(&action.sa_mask); 

    if (sigaction(SIGINT, &action, nullptr) < 0) {
        std::cerr << "Error: Could not set Linux sigaction handler.\n";
    }
}

void sleepFunc(int sleepMs) {
    usleep(sleepMs * 1000);
}
#endif


///////////////////////
// THREAD WORKERS
///////////////////////

void sensorWorker(ThreadSafeQueue<std::vector<char>> &q, ThreadSafeQueue<NMEA::IMU> &outgoingQ) {
    while (running) {
        std::vector<char> data;
        bool newMessage = q.waitAndPop(data);
        if (!newMessage) {
            continue;
        }
        std::string str(data.begin(), data.end());
        bool isNMEA = NMEA::isNMEAMessage(str);
        
        if (isNMEA) {
            NMEA::IMU nmea = NMEA::processBuffer<NMEA::IMU>(str);
            outgoingQ.insert(nmea);
        }
    }

}


void publishWorker(ThreadSafeQueue<NMEA::IMU> &q, WebServer &server) {
    while (running) {
        NMEA::IMU data;
        bool newMessage = q.waitAndPop(data);

        if (!newMessage) {
            continue;
        }

        crow::json::wvalue msg;
        msg["type"] = "sensor.readings";

        crow::json::wvalue dataJson;
        dataJson["roll"] = data.roll;
        dataJson["pitch"] = data.pitch;
        dataJson["heave"] = data.heave;

        msg["data"] = std::move(dataJson);

        server.broadcast(msg.dump());
    }
}

void joystickWorker(ThreadSafeQueue<std::vector<char>> &q, Networking::UDPStream &stream) {
    // const Joystick::JoystickControls *joystick = &Joystick::PS4; // Select controller mapping to use
    const Joystick::JoystickControls *joystick = &Joystick::WebInterface;
    while (running) {
        std::vector<char> data;
        
        bool newMessage = q.waitAndPop(data);
        if (!newMessage) {
            continue; // Not a message
        }
        
        Joystick::JoystickMessage joyMessage;
        std::string str(data.begin(), data.end());
        bool isJoyMessage = Joystick::deserializeMessage(str, joyMessage);
        if (!isJoyMessage) {
            continue; // Not a valid joystick message
        }

        Joystick::Command joyCmd = Joystick::readJoystick(joyMessage, *joystick);
        float leftMotor = joyCmd.forwardMovement - joyCmd.rotationalMovement;
        float rightMotor = joyCmd.forwardMovement + joyCmd.rotationalMovement;

        float magnitude = std::max({1.0f, std::abs(leftMotor), std::abs(rightMotor)});
        if (magnitude > 1.0f) { // Reduce motors to max 1.0 output, but allow smaller than 1.0. Preserve ratio
            leftMotor  /= magnitude;
            rightMotor /= magnitude;
        }

        Movement::Command cmd{0.0d, leftMotor, rightMotor, joyCmd.stopSignal ? 1 : 0, joyCmd.actionSignal ? 1 : 0};
        std::cout << "Joystick message converted: " << str.c_str() << std::endl;
        std::cout << "Converted to command message: " << Movement::serializeCommand(cmd) << std::endl;
        stream.broadcast(Movement::serializeCommand(cmd));
    }
}

void webinterfaceJoystickCallback(ThreadSafeQueue<std::vector<char>> &q, const std::string &msg) {
    std::vector<char> charMsg(msg.begin(), msg.end());
    q.insert(charMsg);
}

///////////////////////
// MAIN
///////////////////////

int main() {
    SetupSignalHandler();
    WebServer webInterface;

    ThreadSafeQueue<std::vector<char>> incomingQueue;
    ThreadSafeQueue<std::vector<char>> joystickQueue; joystickQueue.setSingleItemQueue();
    ThreadSafeQueue<NMEA::IMU> outgoingQueue;


    Networking::UDPStream joystickStream(joystickQueue); joystickStream.setPort("8081");
    Networking::UDPStream sensorStream(incomingQueue); sensorStream.setPort("7551");

    joystickStream.registerClient("192.168.1.5", "8080"); // Client to send motor commands

    std::thread serverThread([&webInterface]() {webInterface.start();});
    std::thread sensorListenThread([&sensorStream]() {sensorStream.start();});
    std::thread joystickListenThread([&joystickStream]() {joystickStream.start();});

    std::thread sensorWorkerThread([&]() {sensorWorker(incomingQueue, outgoingQueue);});
    std::thread publishWorkerThread([&]() {publishWorker(outgoingQueue, webInterface);});
    std::thread joystickWorkerThread([&]() {joystickWorker(joystickQueue, joystickStream);});


    webInterface.registerCallback("control.input", [&joystickQueue](const std::string &msg) {webinterfaceJoystickCallback(joystickQueue, msg);});


    std::cout << "Threads launched, awaiting end" << std::endl;
    
    while (running) {
        sleepFunc(100);
    }
    std::cout << "Stopping threads" << std::endl;

    webInterface.stop(); // Signal web interface to stop gracefully
    sensorStream.stop(); // Signal sensor listener to stop gracefully
    joystickStream.stop(); // Signal joystick listener to stop gracefully

    incomingQueue.stop(); // Signal any waiting loops to stop
    outgoingQueue.stop(); // Signal any waiting loops to stop
    joystickQueue.stop();

    std::cout << "Joining threads" << std::endl;

    serverThread.join(); std::cout << "Server joined" << std::endl;
    sensorListenThread.join(); std::cout << "Sensor listener joined" << std::endl;
    joystickListenThread.join(); std::cout << "Joystick listener joined" << std::endl;

    sensorWorkerThread.join(); std::cout << "Sensor worker joined" << std::endl;
    publishWorkerThread.join(); std::cout << "Publish worker joined" << std::endl;
    joystickWorkerThread.join(); std::cout << "Joystick worker joined" << std::endl;


    std::cout << "Workers joined" << std::endl;

    return 0;
}