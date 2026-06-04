#ifndef LAYER_H
#define LAYER_H
#include <opencv2/opencv.hpp>
#include <vector>

class Layer {
public:
    std::vector<std::vector<float>> weights;
    std::vector<float> biases;

    std::vector<float> z;
    std::vector<float> output;
    std::vector<float> lastInput;
    std::vector<float> deltas;

    Layer(int inputs, int neurons);

    void forward(const std::vector<float>& input);
    void save(cv::FileStorage& fs, int layerIdx) const;
    void load(const cv::FileNode& node);
};
#endif