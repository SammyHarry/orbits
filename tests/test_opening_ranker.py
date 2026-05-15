import unittest

from orbit_wars_bot.opening import OpeningColumn
from orbit_wars_bot.opening_ranker import (
    LinearOpeningRanker,
    OpeningRankingExample,
    evaluate_opening_ranker,
    opening_column_features,
    train_opening_ranker,
)


class OpeningRankerTests(unittest.TestCase):
    def test_features_capture_ship_pressure_shape(self):
        column = _column(ships=10, target_ships=19, capture_sized=False)

        features = opening_column_features(column)

        self.assertEqual(features["bias"], 1.0)
        self.assertEqual(features["capture_sized"], 0.0)
        self.assertAlmostEqual(features["partial_pressure"], 0.5)
        self.assertAlmostEqual(features["under_capture"], 0.1)

    def test_ranker_round_trips_json(self):
        ranker = LinearOpeningRanker(weights={"production": 2.0, "distance": -1.0})

        loaded = LinearOpeningRanker.from_json(ranker.to_json())

        self.assertEqual(loaded.weights["production"], 2.0)
        self.assertEqual(loaded.weights["distance"], -1.0)

    def test_perceptron_learns_to_rank_accepted_column(self):
        accepted = _column(source_id=1, target_id=1, production=5, distance=10.0)
        rejected = _column(source_id=1, target_id=2, production=2, distance=80.0)
        example = OpeningRankingExample(columns=[rejected, accepted], accepted_indices={1})

        ranker = train_opening_ranker([example], epochs=8, learning_rate=0.5)
        metrics = evaluate_opening_ranker([example], ranker)

        self.assertEqual(metrics.examples, 1)
        self.assertEqual(metrics.top1, 1)
        self.assertEqual(ranker.ranked([rejected, accepted])[0], accepted)


def _column(
    *,
    source_id: int = 1,
    target_id: int = 1,
    production: int = 4,
    ships: int = 10,
    target_ships: int = 9,
    distance: float = 20.0,
    capture_sized: bool = True,
) -> OpeningColumn:
    return OpeningColumn(
        source_id=source_id,
        target_id=target_id,
        ships=ships,
        angle=0.0,
        score=production * 10.0 / max(1.0, distance),
        target_owner=-1,
        target_ships=target_ships,
        target_production=production,
        distance=distance,
        travel_turns=distance / 2.0,
        capture_sized=capture_sized,
    )


if __name__ == "__main__":
    unittest.main()
