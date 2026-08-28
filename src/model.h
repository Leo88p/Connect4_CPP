#pragma once
#include <torch/torch.h>
#include <vector>
#include <array>
#include <deque>
#include <optional>
#include <unordered_map>
#include "player.h"

namespace AlphaZero {

    class ResidualBlockImpl : public torch::nn::Module {
    public:
        ResidualBlockImpl(int in_channels);

        torch::Tensor forward(torch::Tensor x);
        torch::nn::Sequential conv1 = nullptr;
        torch::nn::Sequential conv2 = nullptr;
    };

    TORCH_MODULE(ResidualBlock);

    class AlphaZeroNetImpl : public torch::nn::Module {
    public:
        AlphaZeroNetImpl(int num_blocks, int num_filters, int game_cols, int game_rows, int num_actions);

        std::pair<torch::Tensor, torch::Tensor> forward(torch::Tensor x);

    private:
        torch::nn::Sequential conv_in = nullptr;
        torch::nn::ModuleList residual_blocks;

        torch::nn::Sequential conv_val = nullptr;
        torch::nn::BatchNorm1d val_bn1 = nullptr;
        torch::nn::Linear val_linear1 = nullptr;
        torch::nn::Linear val_linear2 = nullptr;
        torch::nn::Linear val_linear3 = nullptr;

        torch::nn::Sequential conv_policy = nullptr;
        torch::nn::Linear policy_linear = nullptr;
    };

    TORCH_MODULE(AlphaZeroNet);
    // Function to convert game states to batch tensor

    template<typename GameState>
    void state_lists_to_batches(torch::Tensor& cpu_buffer,
        const std::vector<GameState>& states,
        const std::vector<Player>& who_moves) { // Kept for signature compatibility, but ignored

        TORCH_CHECK(cpu_buffer.device().is_cpu(), "fill_batch_buffer requires a CPU tensor");
        TORCH_CHECK(cpu_buffer.is_contiguous(), "Buffer must be contiguous");

        float* ptr = cpu_buffer.data_ptr<float>();
        const int channel_stride = GameState::GAME_ROWS * GameState::GAME_COLS; // 6 * 7 = 42
        const int sample_stride = 4 * channel_stride;

        for (size_t idx = 0; idx < states.size(); ++idx) {
            const auto& state = states[idx];

            // MAGIC OF PASCAL PONS' BITBOARD:
            // current_position is ALWAYS the pieces of the player whose turn it is.
            // mask ^ current_position is ALWAYS the opponent's pieces.
            // We completely ignore 'who_moves' because the bitboard already knows!
            uint64_t our_pieces = state.current_position;
            uint64_t their_pieces = state.mask ^ state.current_position;
            uint64_t last_move = state.lastMove;

            float* our_plane = ptr + idx * sample_stride + 0 * channel_stride;
            float* their_plane = ptr + idx * sample_stride + 1 * channel_stride;
            float* constant_plane = ptr + idx * sample_stride + 2 * channel_stride;
            float* last_plane = ptr + idx * sample_stride + 3 * channel_stride;

            // Zero out planes (CPU-safe and fast)
            std::memset(our_plane, 0, channel_stride * sizeof(float));
            std::memset(their_plane, 0, channel_stride * sizeof(float));
            std::memset(constant_plane, 0, channel_stride * sizeof(float));
            std::memset(last_plane, 0, channel_stride * sizeof(float));

            // Unpack bits to the 6x7 grid.
            // Pascal Pons' layout is column-major with a 1-bit guard per column (stride = 7).
            // Therefore: bit_position = col * 7 + row (where row 0 is the BOTTOM of the board).
            for (int col = 0; col < GameState::GAME_COLS; ++col) {
                for (int row = 0; row < GameState::GAME_ROWS; ++row) {
                    int pos = col * GameState::GAME_COLS + row;

                    // Neural networks typically expect row 0 to be the TOP of the board.
                    // We flip the row index to match standard image-like [2, 6, 7] tensor layouts.
                    int tensor_row = (GameState::GAME_ROWS - 1) - row;
                    int tensor_idx = tensor_row * GameState::GAME_COLS + col;

                    if (our_pieces & (1ULL << pos)) {
                        our_plane[tensor_idx] = 1.0f;
                    }
                    if (their_pieces & (1ULL << pos)) {
                        their_plane[tensor_idx] = 1.0f;
                    }
                    if (last_move & (1ULL << pos)) {
                        last_plane[tensor_idx] = 1.0f;
                    }
                    constant_plane[tensor_idx] = 1.0f;
                }
            }
        }
    }

} // namespace Connect4