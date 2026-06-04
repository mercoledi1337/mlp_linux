#include "MLP.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <numeric>
#include <opencv2/opencv.hpp>

static float relu(float x) {
    return x > 0.0f ? x : 0.0f;
}

static float reluDeriv(float y) {
    return y > 0.0f ? 1.0f : 0.0f;
}

static std::vector<float> softmax(const std::vector<float>& z) {
    std::vector<float> out(z.size());

    float maxVal = *std::max_element(z.begin(), z.end());
    float sum = 0.0f;

    for (float v : z)
        sum += std::exp(v - maxVal);

    for (size_t i = 0; i < z.size(); i++)
        out[i] = std::exp(z[i] - maxVal) / sum;

    return out;
}
MLP::MLP(const std::vector<int>& topology, float learningRate)
    : lr(learningRate)
{
    for (size_t i = 1; i < topology.size(); i++) {
        layers.emplace_back(topology[i - 1], topology[i]);
    }
}


void MLP::save(const std::string& filename) const {
    cv::FileStorage fs(filename, cv::FileStorage::WRITE);
    if (!fs.isOpened()) {
        std::cerr << "Failed to open " << filename << " for writing.\n";
        return;
    }

    fs << "learningRate" << lr;
    fs << "numLayers" << static_cast<int>(layers.size());

    // Save each layer sequentially
    for (size_t i = 0; i < layers.size(); i++) {
        layers[i].save(fs, static_cast<int>(i));
    }

    fs.release();
    std::cout << "Network successfully saved to " << filename << "\n";
}

void MLP::load(const std::string& filename) {
    cv::FileStorage fs(filename, cv::FileStorage::READ);
    if (!fs.isOpened()) {
        std::cerr << "Failed to open " << filename << " for reading.\n";
        return;
    }

    fs["learningRate"] >> lr;
    int numLayers;
    fs["numLayers"] >> numLayers;

    layers.clear();

    for (int i = 0; i < numLayers; i++) {
        cv::FileNode layerNode = fs["Layer_" + std::to_string(i)];

        // Trick to call a constructor placeholder, then populate it via load
        Layer dummyLayer(1, 1);
        dummyLayer.load(layerNode);

        layers.push_back(dummyLayer);
    }

    fs.release();
    std::cout << "Network successfully loaded from " << filename << "\n";
}
std::vector<float> MLP::forward(const std::vector<float>& input) {
    std::vector<float> current = input;

    for (size_t i = 0; i < layers.size(); i++) {
        layers[i].forward(current);

        if (i < layers.size() - 1) {
            for (int j = 0; j < layers[i].z.size(); j++) {
                layers[i].output[j] = relu(layers[i].z[j]);
            }
        }

        current = layers[i].output;
    }

    // Now apply softmax purely to the un-activated z of the output layer
    Layer& out = layers.back();
    out.output = softmax(out.z);

    return out.output;
}
void MLP::backward(const std::vector<float>& target) {
    Layer& out = layers.back();

    for (size_t i = 0; i < out.output.size(); i++) {
        out.deltas[i] = out.output[i] - target[i];
    }

    for (int i = static_cast<int>(layers.size()) - 2; i >= 0; i--) {
        Layer& cur = layers[i];
        Layer& next = layers[i + 1];

        for (size_t j = 0; j < cur.output.size(); j++) {

            float err = 0.0f;

            for (size_t k = 0; k < next.output.size(); k++) {
                err += next.deltas[k] * next.weights[k][j];
            }

            cur.deltas[j] = err * reluDeriv(cur.output[j]);
        }
    }

    for (auto& layer : layers) {
        for (size_t i = 0; i < layer.weights.size(); i++) {
            for (size_t j = 0; j < layer.weights[i].size(); j++) {
                // Changed to -=
                layer.weights[i][j] -= lr * layer.deltas[i] * layer.lastInput[j];
            }
            // Changed to -=
            layer.biases[i] -= lr * layer.deltas[i];
        }
    }
}
void MLP::train(const std::vector<std::vector<float>>& X,
                const std::vector<std::vector<float>>& Y,
                int epochs)
{
    std::vector<int> idx(X.size());
    std::iota(idx.begin(), idx.end(), 0);

    std::random_device rd;
    std::mt19937 gen(rd());

    for (int e = 0; e < epochs; e++) {

        std::shuffle(idx.begin(), idx.end(), gen);

        float loss = 0.0f;

        for (int i : idx) {
            auto out = forward(X[i]);
            backward(Y[i]);

            for (size_t j = 0; j < out.size(); j++) {
                if (Y[i][j] == 1.0f)
                    loss += -std::log(out[j] + 1e-8f);
            }
        }

        if (e % 10 == 0) {
            std::cout << "Epoch " << e
                      << " loss: " << loss / X.size()
                      << "\n";
        }
    }
}