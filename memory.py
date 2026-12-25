"""Shared memory system for agents to learn symbol-feature associations."""
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

MEMORY_PATH = Path("memory.json")


class AgentMemory:
    """Tracks symbol-feature associations from communication rounds.

    Agents use this shared memory to build a vocabulary of which symbols
    tend to represent which colours and shapes. Also tracks mistakes
    to help agents avoid repeating errors.
    """

    def __init__(self, path=MEMORY_PATH, max_associations=20, min_confidence=0.5):
        self.path = Path(path)
        self.max_associations = max_associations
        self.min_confidence = min_confidence

        # {symbol: {feature: [correct_count, total_count]}}
        self.associations = defaultdict(lambda: defaultdict(lambda: [0, 0]))

        # Track mistakes: {symbol: {wrong_feature: count}}
        # Records what was wrongly picked when this symbol was in the message
        self.mistakes = defaultdict(lambda: defaultdict(int))

        # Track confusions: {(target_feature, picked_feature): count}
        # Records when target was X but listener picked Y
        self.confusions = defaultdict(int)

        self.rounds_processed = 0

        self.load()

    def load(self):
        """Load memory from disk if it exists."""
        if not self.path.exists():
            return

        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            # Convert nested dicts back to defaultdicts
            for symbol, features in data.get("associations", {}).items():
                for feature, counts in features.items():
                    self.associations[symbol][feature] = counts

            # Load mistakes
            for symbol, wrong_picks in data.get("mistakes", {}).items():
                for feature, count in wrong_picks.items():
                    self.mistakes[symbol][feature] = count

            # Load confusions
            for key, count in data.get("confusions", {}).items():
                # Key is stored as "target|picked"
                self.confusions[tuple(key.split("|"))] = count

            self.rounds_processed = data.get("rounds_processed", 0)
        except (json.JSONDecodeError, KeyError):
            # Corrupted file, start fresh
            pass

    def save(self):
        """Persist memory to disk."""
        # Convert confusion keys to strings for JSON
        confusions_json = {f"{k[0]}|{k[1]}": v for k, v in self.confusions.items()}

        data = {
            "version": 2,
            "associations": {s: dict(f) for s, f in self.associations.items()},
            "mistakes": {s: dict(f) for s, f in self.mistakes.items()},
            "confusions": confusions_json,
            "rounds_processed": self.rounds_processed,
            "last_updated": datetime.now().isoformat()
        }
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                             encoding="utf-8")

    def record_round(self, target, message, correct, picked=None):
        """Update associations based on round outcome.

        Args:
            target: Target name like "red_star"
            message: Symbol string sent by speaker
            correct: Whether listener picked correctly
            picked: What was actually picked (for learning from mistakes)
        """
        target_colour, target_shape = target.split("_")
        symbols = set(message)  # Unique symbols used

        # Each symbol associates with BOTH color and shape
        for symbol in symbols:
            self.associations[symbol][target_colour][1] += 1
            self.associations[symbol][target_shape][1] += 1
            if correct:
                self.associations[symbol][target_colour][0] += 1
                self.associations[symbol][target_shape][0] += 1

        # Record mistakes when wrong
        if not correct and picked:
            picked_colour, picked_shape = picked.split("_")

            for symbol in symbols:
                if picked_colour != target_colour:
                    self.mistakes[symbol][picked_colour] += 1
                if picked_shape != target_shape:
                    self.mistakes[symbol][picked_shape] += 1

            # Record confusion patterns
            if picked_colour != target_colour:
                self.confusions[(target_colour, picked_colour)] += 1
            if picked_shape != target_shape:
                self.confusions[(target_shape, picked_shape)] += 1

        self.rounds_processed += 1
        self._prune()

    def _prune(self):
        """Remove low-confidence associations to stay bounded."""
        # Collect all associations with their confidence
        all_assocs = []
        for symbol, features in self.associations.items():
            for feature, (correct, total) in features.items():
                if total > 0:
                    confidence = correct / total
                    all_assocs.append((symbol, feature, confidence, total))

        # Sort by confidence (descending), then by total count
        all_assocs.sort(key=lambda x: (x[2], x[3]), reverse=True)

        # Keep only top associations per symbol (max 4 features each)
        kept = set()
        symbol_counts = defaultdict(int)
        for symbol, feature, conf, _ in all_assocs:
            if symbol_counts[symbol] < 4 and conf >= self.min_confidence:
                kept.add((symbol, feature))
                symbol_counts[symbol] += 1

        # Remove associations not in kept set
        for symbol in list(self.associations.keys()):
            for feature in list(self.associations[symbol].keys()):
                if (symbol, feature) not in kept:
                    # Keep the data but it won't be shown in prompts
                    pass  # We keep all data, pruning only affects what's shown

    def get_confidence(self, symbol, feature):
        """Get confidence score for a symbol-feature association."""
        counts = self.associations.get(symbol, {}).get(feature, [0, 0])
        if counts[1] == 0:
            return 0.0
        return counts[0] / counts[1]

    def get_top_associations(self, limit=None):
        """Get top associations sorted by confidence.

        Returns list of (symbol, feature, confidence, total_count) tuples.
        """
        limit = limit or self.max_associations
        all_assocs = []

        for symbol, features in self.associations.items():
            for feature, (correct, total) in features.items():
                if total >= 2:  # Need at least 2 samples
                    confidence = correct / total
                    if confidence >= self.min_confidence:
                        all_assocs.append((symbol, feature, confidence, total))

        # Sort by confidence descending, then by sample size
        all_assocs.sort(key=lambda x: (x[2], x[3]), reverse=True)
        return all_assocs[:limit]

    def get_speaker_context(self, colour, shape):
        """Build directive context for the speaker.

        Tells the speaker exactly which symbols to use based on what worked.
        """
        if not self.associations:
            return ""

        # Find best symbol for this colour
        best_colour_symbol = None
        best_colour_conf = 0
        for symbol, features in self.associations.items():
            if colour in features:
                correct, total = features[colour]
                if total >= 2:
                    conf = correct / total
                    if conf > best_colour_conf:
                        best_colour_conf = conf
                        best_colour_symbol = symbol

        # Find best symbol for this shape
        best_shape_symbol = None
        best_shape_conf = 0
        for symbol, features in self.associations.items():
            if shape in features:
                correct, total = features[shape]
                if total >= 2:
                    conf = correct / total
                    if conf > best_shape_conf:
                        best_shape_conf = conf
                        best_shape_symbol = symbol

        lines = []
        if best_colour_symbol and best_colour_conf >= self.min_confidence:
            lines.append(f"IMPORTANT: Use {best_colour_symbol} for {colour.upper()} (worked {best_colour_conf:.0%})")
        if best_shape_symbol and best_shape_conf >= self.min_confidence:
            lines.append(f"IMPORTANT: Use {best_shape_symbol} for {shape.upper()} (worked {best_shape_conf:.0%})")

        if not lines:
            return ""

        lines.append("")
        return "\n".join(lines)

    def get_listener_context(self, message):
        """Build directive context for listener.

        Tells the listener what each symbol likely means based on history.
        """
        if not self.associations:
            return ""

        symbols = list(message)
        lines = []

        # For each symbol, find its most likely meaning
        for i, symbol in enumerate(symbols[:2]):
            if symbol in self.associations:
                # Get best feature for this symbol
                best_feature = None
                best_conf = 0
                for feature, (correct, total) in self.associations[symbol].items():
                    if total >= 2:
                        conf = correct / total
                        if conf > best_conf:
                            best_conf = conf
                            best_feature = feature

                if best_feature and best_conf >= self.min_confidence:
                    role = "COLOR" if i == 0 else "SHAPE"
                    lines.append(f"{symbol} = {best_feature.upper()} ({role}, {best_conf:.0%} accurate)")

        if not lines:
            return ""

        return "SYMBOL MEANINGS:\n" + "\n".join(lines) + "\n"

    def get_vocabulary_summary(self):
        """Get a compact summary of all learned associations and mistakes.

        Returns a dict suitable for display in the UI.
        """
        summary = {
            "rounds_processed": self.rounds_processed,
            "total_associations": 0,
            "total_mistakes": 0,
            "symbol_to_features": {},
            "feature_to_symbols": defaultdict(list),
            "common_mistakes": [],
            "confusions": []
        }

        for symbol, features in self.associations.items():
            symbol_mappings = []
            for feature, (correct, total) in features.items():
                if total >= 2:
                    conf = correct / total
                    if conf >= self.min_confidence:
                        symbol_mappings.append({
                            "feature": feature,
                            "confidence": conf,
                            "samples": total
                        })
                        summary["feature_to_symbols"][feature].append({
                            "symbol": symbol,
                            "confidence": conf
                        })

            if symbol_mappings:
                symbol_mappings.sort(key=lambda x: x["confidence"], reverse=True)
                summary["symbol_to_features"][symbol] = symbol_mappings
                summary["total_associations"] += len(symbol_mappings)

        # Sort feature_to_symbols by confidence
        for feature in summary["feature_to_symbols"]:
            summary["feature_to_symbols"][feature].sort(
                key=lambda x: x["confidence"], reverse=True
            )

        # Collect common mistakes
        for symbol, wrong_picks in self.mistakes.items():
            for feature, count in wrong_picks.items():
                if count >= 2:
                    summary["common_mistakes"].append({
                        "symbol": symbol,
                        "wrong_feature": feature,
                        "count": count
                    })
                    summary["total_mistakes"] += 1

        summary["common_mistakes"].sort(key=lambda x: x["count"], reverse=True)

        # Collect confusions
        for (target, picked), count in self.confusions.items():
            if count >= 2:
                summary["confusions"].append({
                    "target": target,
                    "picked": picked,
                    "count": count
                })

        summary["confusions"].sort(key=lambda x: x["count"], reverse=True)

        return summary

    def reset(self):
        """Clear all learned associations and mistakes."""
        self.associations = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        self.mistakes = defaultdict(lambda: defaultdict(int))
        self.confusions = defaultdict(int)
        self.rounds_processed = 0
        if self.path.exists():
            self.path.unlink()


# Singleton instance for shared memory
_memory_instance = None


def get_memory():
    """Get the shared memory instance."""
    global _memory_instance
    if _memory_instance is None:
        _memory_instance = AgentMemory()
    return _memory_instance


def reset_memory():
    """Reset the shared memory instance."""
    global _memory_instance
    if _memory_instance:
        _memory_instance.reset()
    _memory_instance = AgentMemory()
    return _memory_instance
