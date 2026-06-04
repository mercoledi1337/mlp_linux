#ifndef MLP_H
#define MLP_H

#include <vector>
#include "Layer.h"

class MLP {
public:
    std::vector<Layer> layers;
    float lr;

    MLP(const std::vector<int>& topology, float learningRate);

    std::vector<float> forward(const std::vector<float>& input);
    void backward(const std::vector<float>& target);
    void train(const std::vector<std::vector<float>>& X,
               const std::vector<std::vector<float>>& Y,
               int epochs);
    // Add to public methods:
    void save(const std::string& filename) const;
    void load(const std::string& filename);
};

#endif