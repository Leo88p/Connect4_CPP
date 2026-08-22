#pragma once
#include "mcts.h"
#include "solver/Solver.hpp"

namespace Connect4 {

	class MCTSSolver : public MCTS {
	public:
		explicit MCTSSolver(float c_puct = 1.0f, float dirichlet_alpha = 1.0f,
			float dirichlet_epsilon = 0.25f, float virtual_loss = 2.0f, int solver_depth = 5, std::string bookPath = "")
			:MCTS(c_puct, dirichlet_alpha, dirichlet_epsilon, virtual_loss), solver_depth_(solver_depth) {
			solver_.loadBook(bookPath);
		};
		std::tuple<float, GameState, Player, std::pmr::vector<GameState>, std::pmr::vector<int>>
			find_leaf(const GameState& root_state, Player player,
				std::pmr::vector<std::pair<uint64_t, int>>* virtual_loss_path,
				std::pmr::polymorphic_allocator<void> alloc) override;

	private:
		GameSolver::Solver solver_;
		int solver_depth_;
	};
}