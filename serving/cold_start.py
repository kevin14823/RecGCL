"""Popularity ranking for requests without training history."""

from collections import Counter


def popular_items(history, item_ids):
    """Rank observed items by distinct training users, then by internal item row."""
    counts = Counter()
    for user_items in history[1:]:  # Row zero is the reserved user.
        counts.update(set(user_items))
    counts.pop(0, None)
    ranked = sorted(counts, key=lambda row: (-counts[row], row))
    return [(item_ids[row], counts[row]) for row in ranked]
