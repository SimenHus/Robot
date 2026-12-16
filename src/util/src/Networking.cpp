#include "Networking.h"

using namespace Networking;

void UDPStream::handleStream() {

    sockaddr_in clientAddr{};
    socklen_t clientAddrLen = sizeof(clientAddr);

    std::vector<char> buffer(1024); // UDP Stream byte buffer
    while (running) {

        // Receive UDP message up to MAX BYTES size
        int n = recvfrom(socket_, buffer.data(), buffer.size(), 0,
                        (struct sockaddr *) &clientAddr, &clientAddrLen);

        if (n <= 0) {
            // No message was received
            perror("recvfrom failed");
            continue;
        }
        std::vector<char> message(buffer.begin(), buffer.begin() + n);
        queue_->insert(message);
    }

    // close(socket_);

}


void UDPStream::broadcast(const std::string &msg) {
    for (auto &client : clients) {
        sendto(socket_, msg.c_str(), msg.size(), 0, (sockaddr*)&client, sizeof(client));
    }
}

void UDPStream::registerClient(const std::string &ip, const std::string &port) {
    struct sockaddr_in addr;

    // Fill server address info
    addr.sin_family = PROTOCOL_;
    addr.sin_port = htons(std::stoi(port));
    addr.sin_addr.s_addr = inet_addr(ip.c_str());

    clients.push_back(addr);
}


void UDPStream::start() {
    #ifdef _WIN32
        WSADATA wsaData;
        if (WSAStartup(MAKEWORD(2, 2), &wsaData) != 0) {
            // Handle initialization error
            return;
        }
    #endif

    socket_ = socket(PROTOCOL_, SOCK_DGRAM, 0); // Initialize  socket
    if (socket_ < 0) {
        perror("Socket creation failed");
    }

    address_.sin_family = PROTOCOL_; // IPv4
    address_.sin_port = htons(std::stoi(PORT_)); // Convert port to network byte order
    address_.sin_addr.s_addr = htonl(IP_); // Listen on all ips
    if (bind(socket_, (struct sockaddr*) &address_, sizeof(address_)) < 0) {
        perror("Socket bind failed");
    }

    running = true;
    handleStream();
}


void UDPStream::stop() {
    running = false;
    shutdown(socket_, SHUT_RD);
    #ifdef _WIN32
        WSACleanup();
    #endif
}





bool SerialStream::openPort(const char *portname) {

    fd = open(portname, O_RDWR | O_NOCTTY | O_SYNC); // Attempt opening
    if (fd < 0) { // Opening failed, print error and return unsuccessful
        std::cerr << "Error opening " << portname << ": " << strerror(errno) << std::endl;
        return false;
    }

    return true;
}

bool SerialStream::configurePort(const int baudrate) {
    struct termios tty;

    if (tcgetattr(fd, &tty) != 0) { // Failed to get attributes
        std::cerr << "Error from tcgetattr: " << strerror(errno) << std::endl;
        closePort(); // Close port
        return false;
    }

    cfsetospeed(&tty, baudrate);
    cfsetispeed(&tty, baudrate);

    tty.c_cflag = (tty.c_cflag & ~CSIZE) | CS8; // 8-bit characters
    tty.c_iflag &= ~IGNBRK; // disable break processing
    tty.c_lflag = 0; // no signaling chars, no echo, no canonical processing
    tty.c_oflag = 0; // no remapping, no delays
    tty.c_cc[VMIN] = 0; // read doesn't block
    tty.c_cc[VTIME] = 5; // 0.5 seconds read timeout
    tty.c_iflag &= ~(IXON | IXOFF | IXANY); // shut off xon/xoff ctrl
    tty.c_cflag |= (CLOCAL | CREAD); // ignore modem controls, enable reading
    tty.c_cflag &= ~(PARENB | PARODD); // shut off parity
    tty.c_cflag &= ~CSTOPB;
    tty.c_cflag &= ~CRTSCTS;

    if (tcsetattr(fd, TCSANOW, &tty) != 0) { // Attempt to set attributes
        std::cerr << "Error from tcsetattr: " << strerror(errno) << std::endl;
        closePort(); // Close port
        return false;
    }

    return true; // Successfully configured port
}


bool SerialStream::readFromPort(char *buffer, size_t size) {
    if (read(fd, buffer, size) < 0) {
        std::cerr << "Error reading from serial port: " << strerror(errno) << std::endl;
        return false;
    }
    return true;
}

bool SerialStream::writeToPort(const char *buffer, size_t size) {
    if (write(fd, buffer, size) < 0) {
        std::cerr << "Error writing to serial port: " << strerror(errno) << std::endl;
        return false;
    }
    return true;
}

void SerialStream::closePort() {
    close(fd);
}