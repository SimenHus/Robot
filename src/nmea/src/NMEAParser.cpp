#include "NMEAParser.h"


using namespace NMEA;


bool NMEA::isNMEAMessage(const std::string &buf) {
    size_t nmeaIdentifier = buf.find("$");
    return nmeaIdentifier != buf.npos;
}


std::vector<std::string> NMEA::splitMessage(const std::string &msg, size_t start = 0) {
    std::vector<std::string> result;

    size_t lastCommaIndex = start;
    size_t endOfMessage = msg.find("\r");

    while (lastCommaIndex < endOfMessage) {
        size_t nextCommaIndex = msg.find(",", lastCommaIndex);

        // Check if there are no more commas, and if so engage end of message
        if (nextCommaIndex == msg.npos) {

            // Check if checksumflag exists in the message and filter out as last entry in vector
            size_t checksumFlag = msg.find(checksumFlag_, lastCommaIndex);
            if (checksumFlag == msg.npos) {
                result.push_back(msg.substr(lastCommaIndex, endOfMessage - lastCommaIndex)); // No checksum, insert last parts in vector
            }
            else {
                result.push_back(msg.substr(lastCommaIndex, checksumFlag - lastCommaIndex)); // Insert last part of vector
                result.push_back(msg.substr(checksumFlag, endOfMessage - checksumFlag)); // Insert checksum last
            }
            
            break;
        }

        result.push_back(msg.substr(lastCommaIndex, nextCommaIndex - lastCommaIndex));

        lastCommaIndex = nextCommaIndex + 1;
    }

    return result;
}