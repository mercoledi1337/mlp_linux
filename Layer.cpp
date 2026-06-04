#include "Layer.h"
#include <random>
#include <cmath>
#include <opencv2/opencv.hpp>

Layer::Layer(int inputs, int neurons) {
    weights.resize(neurons, std::vector<float>(inputs));
    biases.resize(neurons);
    z.resize(neurons);
    output.resize(neurons);
    deltas.resize(neurons);

    std::random_device rd;
    std::mt19937 gen(rd());

    float limit = std::sqrt(6.0f / (inputs + neurons));
    std::uniform_real_distribution dis(-limit, limit);

    for (int i = 0; i < neurons; i++) {
        biases[i] = dis(gen);
        for (int j = 0; j < inputs; j++) {
            weights[i][j] = dis(gen);
        }
    }
}

void Layer::save(cv::FileStorage& fs, int layerIdx) const {
    fs << "Layer_" + std::to_string(layerIdx) << "{";

    std::vector<float> flatWeights;
    for (const auto& row : weights) {
        flatWeights.insert(flatWeights.end(), row.begin(), row.end());
    }

    fs << "neurons" << static_cast<int>(weights.size());
    fs << "inputs" << static_cast<int>(weights[0].size());
    fs << "weights" << flatWeights;
    fs << "biases" << biases;
    fs << "}";
}

void Layer::load(const cv::FileNode& node) {
    int neurons, inputs;
    node["neurons"] >> neurons;
    node["inputs"] >> inputs;

    weights.assign(neurons, std::vector<float>(inputs));
    biases.resize(neurons);
    z.resize(neurons);
    output.resize(neurons);
    deltas.resize(neurons);

    std::vector<float> flatWeights;
    node["weights"] >> flatWeights;

    int idx = 0;
    for (int i = 0; i < neurons; i++) {
        for (int j = 0; j < inputs; j++) {
            weights[i][j] = flatWeights[idx++];
        }
    }

    node["biases"] >> biases;
}
void Layer::forward(const std::vector<float>& input) {
    lastInput = input;
    for (int i = 0; i < weights.size(); i++) {
        float sum = biases[i];
        for (int j = 0; j < input.size(); j++) {
            sum += input[j] * weights[i][j];
        }
        z[i] = sum;
    }
}