import argparse
import concurrent.futures
import os
import csv
import sys
import numpy as np
from tqdm import tqdm
sys.path.append(r"..\..\cpp\out\build\x64-Release\bin")
import alphaZero_core


def main():
    parser = argparse.ArgumentParser(description="Evaluate Connect4 models against themselves on 49 openings")
    parser.add_argument("--folder", default = r"..\..\cpp\out\build\x64-Release\bin\main\saves\connect4_exp_01", help="Path to folder containing model checkpoints")
    parser.add_argument("--start", type=int, required=True, help="Starting checkpoint index (inclusive)")
    parser.add_argument("--end", type=int, required=True, help="Ending checkpoint index (inclusive)")
    parser.add_argument("--device", default="cuda", help="Device (cpu/cuda)")
    parser.add_argument("--searches", type=int, default=8, help="MCTS searches per move")
    parser.add_argument("--batch_size", type=int, default=8, help="MCTS batch size")
    args = parser.parse_args()

    # Generate exactly 49 openings (7 possible 1st moves * 7 possible 2nd moves)
    openings = []
    for m1 in range(7):
        state1, won1 = alphaZero_core.make_move(alphaZero_core.GameState(), m1)
        for m2 in range(7):
            state2, won2 = alphaZero_core.make_move(state1, m2)
            openings.append(state2)

    print(f"Generated {len(openings)} openings (2 moves deep).")

    results = []

    for idx in range(args.start, args.end + 1, 1):
        model_name = f"checkpoint_{idx:05d}.pt"
        model_path = os.path.join(args.folder, model_name)

        if not os.path.exists(model_path):
            print(f"Model {model_name} not found in {args.folder}, skipping.")
            continue

        print(f"\n--- Evaluating {model_name} ---")
        net = alphaZero_core.Net(model_path, 3, 64, args.device)
        shared_worker = alphaZero_core.NeuralWorker(net, args.device, 12 * args.batch_size)

        stats = {
            "total_moves": 0,
            "ideals": 0,
            "inaccuracies": 0,
            "mistakes": 0,
            "blunders": 0,
            "p0_wins": 0,
            "p1_wins": 0,
            "draws": 0
        }

        # Inner progress bar for the 49 games
        game_iterator = tqdm(openings, desc=f"Evaluating {model_name}", unit="game", leave=False)

        def play_single_game(start_state):
            # Thread-local solver avoids race conditions in C++ book/cache
            local_solver = alphaZero_core.Solver("../7x6.book")

            mcts0 = alphaZero_core.MCTS(1, 1)
            mcts1 = alphaZero_core.MCTS(1, 1)

            # Inject shared worker
            mcts0.set_neural_worker(shared_worker)
            mcts1.set_neural_worker(shared_worker)
            mcts_stores = [mcts0, mcts1]

            state = start_state
            current_player = 0
            game_over = False

            # Local stats to avoid expensive locking during the game
            local_stats = {k: 0 for k in ["total_moves", "ideals", "inaccuracies", "mistakes",
                                          "blunders", "p0_wins", "p1_wins", "draws"]}

            while not game_over:
                valid_moves = alphaZero_core.possible_moves(state)
                if len(valid_moves) == 0:
                    local_stats["draws"] += 1
                    break

                current_mcts = mcts_stores[current_player]
                current_mcts.search_batch(
                    count=args.searches, batch_size=args.batch_size,
                    state=state, player=current_player, net=net, device=args.device
                )

                probs, _ = current_mcts.get_policy_value(state, tau=0.0)
                valid_probs = [probs[m] for m in valid_moves]
                action = valid_moves[int(np.argmax(valid_probs))]

                solver_values = local_solver.analyze(state)
                best_val = max(solver_values)
                chosen_val = solver_values[action]

                local_stats["total_moves"] += 1

                # Classification Logic (identical to yours)
                if chosen_val == best_val:
                    local_stats["ideals"] += 1
                else:
                    if best_val > 0 and chosen_val < 0:
                        local_stats["blunders"] += 1
                    elif (best_val > 0 and chosen_val == 0) or (best_val == 0 and chosen_val < 0):
                        local_stats["mistakes"] += 1
                    elif (best_val > 0 and chosen_val > 0 and chosen_val < best_val) or (
                            best_val < 0 and chosen_val < best_val):
                        local_stats["inaccuracies"] += 1

                state, won = alphaZero_core.make_move(state, action)

                if won:
                    local_stats[f"p{current_player}_wins"] += 1
                    break
                else:
                    current_player = 1 - current_player

            return local_stats

        # 3. Parallel Execution
        stats = {k: 0 for k in
                 ["total_moves", "ideals", "inaccuracies", "mistakes", "blunders", "p0_wins", "p1_wins", "draws"]}

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
            futures = [executor.submit(play_single_game, start_state) for start_state in openings]

            # Track progress as futures complete
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures),
                               desc=f"Evaluating {model_name}", unit="game", leave=False):
                game_stats = future.result()
                for k, v in game_stats.items():
                    stats[k] += v

        # Calculate percentages safely
        total = stats["total_moves"]
        pct_ideal = (stats["ideals"] / total * 100) if total > 0 else 0
        pct_inacc = (stats["inaccuracies"] / total * 100) if total > 0 else 0
        pct_mist = (stats["mistakes"] / total * 100) if total > 0 else 0
        pct_blun = (stats["blunders"] / total * 100) if total > 0 else 0

        print(f"Total Moves Evaluated: {total}")
        print(f"Ideals:       {stats['ideals']:4d} ({pct_ideal:5.2f}%)")
        print(f"Inaccuracies: {stats['inaccuracies']:4d} ({pct_inacc:5.2f}%)")
        print(f"Mistakes:     {stats['mistakes']:4d} ({pct_mist:5.2f}%)")
        print(f"Blunders:     {stats['blunders']:4d} ({pct_blun:5.2f}%)")
        print(f"Games: P0 Wins: {stats['p0_wins']}, P1 Wins: {stats['p1_wins']}, Draws: {stats['draws']}")

        results.append({
            "index": idx,
            "model_name": model_name,
            "total_moves": total,
            "ideals": stats["ideals"],
            "inaccuracies": stats["inaccuracies"],
            "mistakes": stats["mistakes"],
            "blunders": stats["blunders"],
            "p0_wins": stats["p0_wins"],
            "p1_wins": stats["p1_wins"],
            "draws": stats["draws"]
        })

    # Write to CSV
    csv_path = os.path.join(args.folder, "evaluation_results.csv")
    fieldnames = ["index", "model_name", "total_moves", "ideals", "inaccuracies", "mistakes", "blunders", "p0_wins",
                  "p1_wins", "draws"]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        if results:
            writer.writerows(results)

    print(f"\n✅ Evaluation complete. Results saved to: {csv_path}")


if __name__ == "__main__":
    main()