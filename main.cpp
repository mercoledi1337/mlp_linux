#include <filesystem>
#include <iostream>
#include <string>
#include <opencv2/opencv.hpp>

#include "MLP.h"

struct TrainingData {
    std::vector<std::vector<float>> inputs;
    std::vector<std::vector<float>> targets;
};

TrainingData loadPhotos(const std::string& folderPath, int numClasses) {
    TrainingData td;

    for (int i = 0; i < numClasses; ++i) {
        std::string classPath = folderPath + "/" + std::to_string(i);
        std::cout << "Reading: " << classPath << std::endl;

        if (!std::filesystem::exists(classPath)) {
            std::cerr << "Warning: Class path " << classPath << " does not exist.\n";
            continue;
        }

        for (const auto& entry : std::filesystem::directory_iterator(classPath)) {

            if (entry.path().extension() != ".jpg" &&
                entry.path().extension() != ".png")
                continue;

            cv::Mat img = cv::imread(entry.path().string(), cv::IMREAD_GRAYSCALE);
            if (img.empty()) continue;

            cv::resize(img, img, cv::Size(64, 64));

            std::vector<float> input;
            input.reserve(4096);

            for (int r = 0; r < 64; r++)
                for (int c = 0; c < 64; c++)
                    input.push_back(img.at<uchar>(r, c) / 255.0f);

            std::vector target(numClasses, 0.0f);
            target[i] = 1.0f;

            td.inputs.push_back(input);
            td.targets.push_back(target);
        }
    }

    return td;
}

int main(const int argc, char* argv[]) {
    std::cout << "=========================================\n";
    std::cout << "    MLP Neural Network Tool Console     \n";
    std::cout << "=========================================\n";
    std::cout << "1. Learn\n";
    std::cout << "2. Recognition\n";

    std::string choice;
    std::getline(std::cin, choice);
    std::cout << "-----------------------------------------\n";

    if (choice == "1") {
        std::cout << "[INFO] Selected: Learning Mode\n";

        std::string trainingPath = "../../data";
        if (argc > 1) {
            trainingPath = argv[1];
        }

        std::cout << "Loading training dataset from: " << trainingPath << "\n";
        auto data = loadPhotos(trainingPath, 3);

        if (data.inputs.empty()) {
            std::cerr << "Error: No training data found at " << trainingPath << "\n";
            return 1;
        }

        MLP net({4096, 128, 64, 3}, 0.001f);

        std::cout << "Training model for 1000 epochs...\n";
        net.train(data.inputs, data.targets, 500);

        net.save("trained_mlp.xml");
        std::cout << "[SUCCESS] Model weights saved to 'trained_mlp.xml'\n";

    } else if (choice == "2") {
        std::cout << "[INFO] Selected: Recognition Mode\n";

        if (!std::filesystem::exists("trained_mlp.xml")) {
            std::cerr << "Error: Missing 'trained_mlp.xml'. Run Learning mode (1) first!\n";
            return 1;
        }

        MLP net({1, 1}, 0.0f);
        net.load("trained_mlp.xml");

        std::filesystem::path targetFolder = "test_images";
        if (argc > 1) {
            targetFolder = argv[1];
        }

        if (!std::filesystem::exists(targetFolder) || !std::filesystem::is_directory(targetFolder)) {
            std::cerr << "Error: Target folder '" << targetFolder << "' missing.\n";
            return 1;
        }

        std::cout << "Scanning directory: " << targetFolder.string() << "\n";

        int imageCount = 0;
        for (const auto& entry : std::filesystem::directory_iterator(targetFolder)) {
            std::string ext = entry.path().extension().string();

            if (ext != ".jpg" && ext != ".jpeg" && ext != ".png") {
                continue;
            }

            imageCount++;
            std::cout << "\nEvaluating image: " << entry.path().filename().string() << "\n";

            cv::Mat test = cv::imread(entry.path().string(), cv::IMREAD_GRAYSCALE);
            if (test.empty()) {
                std::cout << "Failed to read image file. Skipping...\n";
                continue;
            }

            cv::resize(test, test, cv::Size(64, 64));

            std::vector<float> input;
            input.reserve(4096);

            for (int r = 0; r < 64; r++) {
                for (int c = 0; c < 64; c++) {
                    input.push_back(test.at<uchar>(r, c) / 255.0f);
                }
            }

            auto out = net.forward(input);

            std::cout << " -> Class 0 (Pilea): " << out[0] * 100.0f << "%\n";
            std::cout << " -> Class 1 (Hoya): " << out[1] * 100.0f << "%\n";
            std::cout << " -> Class 2 (Scheflera): " << out[2] * 100.0f << "%\n";
        }

        if (imageCount == 0) {
            std::cout << "No valid images found inside '" << targetFolder.string() << "'\n";
        }

    } else {
        std::cout << "[ERROR] Invalid choice. Exiting program.\n";
        return 1;
    }
    return 0;
}