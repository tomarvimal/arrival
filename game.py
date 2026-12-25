"""Play one round.  python game.py [--fake] [--seed 3] [--no-memory]"""
import argparse
import json
import random

import agents
from images import make_all_images
from memory import get_memory


def play_round(all_paths, rng, fake=False, memory=None):
    candidate_paths = rng.sample(all_paths, 5)     # already in random order
    target_index = rng.randrange(5)
    target_path = candidate_paths[target_index]

    if fake:                                       # random players, no API
        message = "".join(rng.sample(agents.SYMBOLS, 2))
        picked_index = rng.randrange(5)
    else:
        message = agents.speaker(target_path, memory=memory)
        picked_index = agents.listener(message, candidate_paths, memory=memory)

    correct = picked_index == target_index
    picked_stem = candidate_paths[picked_index].stem

    # Record this round in memory (learning happens here)
    if memory is not None:
        memory.record_round(target_path.stem, message, correct, picked=picked_stem)

    return {"target": target_path.stem, "message": message,
            "picked": candidate_paths[picked_index].stem,
            "candidates": [path.stem for path in candidate_paths],
            "correct": correct, "fake": fake}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-memory", action="store_true",
                        help="Disable memory system (no learning)")
    args = parser.parse_args()

    # Load shared memory (unless disabled)
    memory = None if args.no_memory else get_memory()

    result = play_round(make_all_images(), random.Random(args.seed),
                        fake=args.fake, memory=memory)
    print(json.dumps(result, indent=2, ensure_ascii=False))

    with open("rounds.jsonl", "a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(result, ensure_ascii=False) + "\n")

    # Save memory after round
    if memory is not None:
        memory.save()
        print(f"Memory updated: {memory.rounds_processed} rounds processed")