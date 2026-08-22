#include "mcts_solver.h"

namespace Connect4 {
    std::tuple<float, GameState, Player, std::pmr::vector<GameState>, std::pmr::vector<int>>
        MCTSSolver::find_leaf(const GameState& root_state, Player player,
            std::pmr::vector<std::pair<uint64_t, int>>* virtual_loss_path,
            std::pmr::polymorphic_allocator<void> alloc) {

        std::pmr::vector<GameState> states(alloc);
        std::pmr::vector<int> actions(alloc);
        GameState cur_state = root_state;
        Player cur_player = player;
        float value = std::numeric_limits<float>::quiet_NaN();

        while (!is_leaf(cur_state)) {
            states.push_back(cur_state);
            uint64_t cur_key = cur_state.key();

            const auto& node = tree_.at(cur_key);

            float total_sqrt = std::sqrt(static_cast<float>(std::accumulate(
                node.visit_count.begin(), node.visit_count.end(), 0)) + 1.0f);

            std::array<float, GAME_COLS> score;
            const auto& probs = node.probs;
            const auto& counts = node.visit_count;
            auto valid_mask = get_valid_mask(cur_state);
            auto solvedValues = solver_.analyze_depth(cur_state, solver_depth_);
            if (cur_state.key() == root_state.key() && use_noise) {
                for (int i = 0; i < GAME_COLS; ++i) {
                    score[i] = node.value_avg(i) + c_puct_ * ((1 - dirichlet_epsilon) * probs[i] + dirichlet_epsilon * dirichlet_noise[i]) *
                        total_sqrt / (1.0f + static_cast<float>(counts[i]));
                }
            }
            else {
                for (int i = 0; i < GAME_COLS; ++i) {
                    if (solvedValues[i] != GameSolver::Solver::UNKNOWN_MOVE) score[i] = solvedValues[i];
                    else
                    score[i] = node.value_avg(i) + c_puct_ * probs[i] *
                        total_sqrt / (1.0f + static_cast<float>(counts[i]));
                }
            }

            int best_action = -1;
            float best_score = -std::numeric_limits<float>::infinity();

            for (int i = 0; i < GAME_COLS; ++i) {
                if (!valid_mask[i]) score[i] = -std::numeric_limits<float>::infinity();
                if (score[i] > best_score) {
                    best_score = score[i];
                    best_action = i;
                }
            }

            if (best_action == -1) {
                throw std::runtime_error("No valid moves found in MCTS");
            }

            actions.push_back(best_action);

            if (virtual_loss_path != nullptr) {
                auto& mutable_node = tree_[cur_key];
                mutable_node.value[best_action] -= virtual_loss_;
                mutable_node.visit_count[best_action]++;
                virtual_loss_path->emplace_back(cur_key, best_action);
            }

            if (cur_state.isWinningMove(best_action)) {
                value = -1.0f;
                cur_state.playCol(best_action);
                return { value, cur_state, cur_player, std::move(states), std::move(actions) };
            }

            cur_state.playCol(best_action);
            cur_player = static_cast<Player>(1 - static_cast<int>(cur_player));

            if (cur_state.possible() == 0) {
                value = 0.0f;
                return { value, cur_state, cur_player, std::move(states), std::move(actions) };
            }
        }

        return { std::numeric_limits<float>::quiet_NaN(), cur_state, cur_player,
                 std::move(states), std::move(actions) };
    }
}