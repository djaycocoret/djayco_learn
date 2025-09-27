#ifndef RANDOM_H_
#define RANDOM_H_

#include <random>

inline double randomDouble(double min, double max) {
    static std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<double> dist(min, max);
    return dist(rng);
}

#endif
