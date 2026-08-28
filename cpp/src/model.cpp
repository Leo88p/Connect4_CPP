#include "model.h"
#include <torch/torch.h>
#include <cmath>
#include <random>
#include <algorithm>
#include <execution>

namespace AlphaZero {

    ResidualBlockImpl::ResidualBlockImpl(int in_channels) {
        conv1 = torch::nn::Sequential(
            torch::nn::Conv2d(torch::nn::Conv2dOptions(in_channels, in_channels, 3).padding(1)),
            torch::nn::BatchNorm2d(in_channels),
            torch::nn::LeakyReLU()
        );

        conv2 = torch::nn::Sequential(
            torch::nn::Conv2d(torch::nn::Conv2dOptions(in_channels, in_channels, 3).padding(1)),
            torch::nn::BatchNorm2d(in_channels)
        );

        register_module("conv1", conv1);
        register_module("conv2", conv2);
    }

    torch::Tensor ResidualBlockImpl::forward(torch::Tensor x) {
        torch::Tensor identity = x;
        x = conv1->forward(x);
        x = conv2->forward(x);
        x = x + identity;
        return torch::leaky_relu(x);
    }

    AlphaZeroNetImpl::AlphaZeroNetImpl(int num_blocks, int num_filters, int game_cols, int game_rows, int num_actions) {
        // Input shape: (2, 6, 7)
        conv_in = torch::nn::Sequential(
            torch::nn::Conv2d(torch::nn::Conv2dOptions(4, num_filters, 3).padding(1)),
            torch::nn::BatchNorm2d(num_filters),
            torch::nn::LeakyReLU()
        );

        // Initialize residual blocks
        for (int i = 0; i < num_blocks; i++) {
            residual_blocks->push_back(ResidualBlock(num_filters));
        } 

        // Value head
        conv_val = torch::nn::Sequential(
            torch::nn::Conv2d(torch::nn::Conv2dOptions(num_filters, 64, 1)),
            torch::nn::BatchNorm2d(64),
            torch::nn::LeakyReLU(),
            torch::nn::Flatten()
        );

        // Policy head
        conv_policy = torch::nn::Sequential(
            torch::nn::Conv2d(torch::nn::Conv2dOptions(num_filters, 2, 1)),
            torch::nn::BatchNorm2d(2),
            torch::nn::LeakyReLU(),
            torch::nn::Flatten()
        );

        // Register all modules first
        register_module("conv_in", conv_in);
        register_module("residual_blocks", residual_blocks);
        register_module("conv_val", conv_val);
        register_module("conv_policy", conv_policy);

        // Create dummy input to determine sizes
        torch::Tensor dummy = torch::zeros({ 1, num_filters, game_rows, game_cols });
        int val_size = 0;
        int policy_size = 0;
        {
            torch::NoGradGuard no_grad;
            val_size = conv_val->forward(dummy).size(1);
            policy_size = conv_policy->forward(dummy).size(1);
        }

        val_linear1 = torch::nn::Linear(val_size, 256);
        val_bn1 = torch::nn::BatchNorm1d(256);
        val_linear2 = torch::nn::Linear(256, 64);
        val_linear3 = torch::nn::Linear(64, 1);
        policy_linear = torch::nn::Linear(policy_size, num_actions);

        register_module("val_linear1", val_linear1);
        register_module("val_bn1", val_bn1);
        register_module("val_linear2", val_linear2);
        register_module("val_linear3", val_linear3);
        register_module("policy_linear", policy_linear);
    }

    std::pair<torch::Tensor, torch::Tensor> AlphaZeroNetImpl::forward(torch::Tensor x) {
        x = conv_in->forward(x);
        
        for (size_t i = 0; i < residual_blocks->size(); ++i) {
            auto block = (*residual_blocks)[i]->as<ResidualBlockImpl>();
            x = block->forward(x);
        } 

        // Value head
        torch::Tensor val = conv_val->forward(x);
        val = val_linear1->forward(val);
        val = val_bn1->forward(val);
        val = torch::leaky_relu(val);
        val = torch::leaky_relu(val_linear2->forward(val));
        val = torch::tanh(val_linear3->forward(val));

        // Policy head
        torch::Tensor pol = conv_policy->forward(x);
        pol = policy_linear->forward(pol);

        return { pol, val };
    }

} // namespace Connect4