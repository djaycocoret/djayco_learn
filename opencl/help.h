#ifndef HELP_H_
#define HELP_H_

#include <string>
#include <fstream>
#include <sstream>

namespace djayco_helper {
    inline std::string loadKernelSource(const std::string& filename) {
        std::ifstream file(filename);
        if (!file.is_open()) {
            throw std::runtime_error("Failed to open kernel file: " + filename);
        }
        std::stringstream buffer;
        buffer << file.rdbuf();
        return buffer.str();
    }
}

#endif
