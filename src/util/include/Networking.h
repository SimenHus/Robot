#pragma once

#ifdef _WIN32
    #define _WIN32_WINNT 0x0601 // Target Windows 7 or higher
    #include <winsock2.h>
    #include <ws2tcpip.h>
    #pragma comment(lib, "Ws2_32.lib") // Links the Winsock library in MSVC
#else
    #include <sys/socket.h>
    #include <arpa/inet.h>
    #include <unistd.h>
#endif

#include <vector>
#include <atomic>
#include <thread>
#include <chrono>
#include <string>
#include <termios.h>
#include <errno.h>
#include <iostream>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

#include "ThreadSafeQueue.h"

// Classes and functions to simplify networking, typically UDP streams and sending to queue
namespace Networking {


// Class to handle UDP streams. Reads port and passes buffer into queue
class UDPStream {
private:
    int PROTOCOL_ = AF_INET;
    int IP_ = INADDR_ANY;
    std::string PORT_ = "8080";
    std::vector<sockaddr_in> clients;

    std::atomic<bool> running = false;
    ThreadSafeQueue<std::vector<char>> *queue_;

    int socket_;
    sockaddr_in address_{};

    /*
        Handles incoming udp stream
    */
    void handleStream();

public:
    /*
        Default constructor.
        Store running variable and queue to output stream data
    */
    UDPStream(ThreadSafeQueue<std::vector<char>> &q) : queue_(&q) {};

    // void setIP();
    // void setProtocol();
    void setPort(const std::string port) {PORT_ = port;};

    void broadcast(const std::string &msg);
    void registerClient(const std::string &ip, const std::string &port);

    /*
        Socket server listening to UDP messages
    */
    void start();


    /*
        Shutdown procedure
    */
    void stop();

};




class SerialStream {
private:
    int fd;

public:
    SerialStream(){}
    bool openPort(const char *portname);
    bool configurePort(const int baudrate);

    bool readFromPort(char *buffer, size_t size);
    bool writeToPort(const char *buffer, size_t size);
    void closePort();
};


};