# quick checks that the landing spot picker behaves the way it should
import numpy as np
from src.landing import landing_spot


def test_nowhere_safe_means_no_landing():
    spot, radius = landing_spot(np.zeros((50, 80), bool))
    assert spot is None and radius == 0


def test_picks_the_middle_of_an_open_field():
    safe = np.ones((51, 51), bool)
    spot, radius = landing_spot(safe)
    assert spot == (25, 25)          # center of the photo
    assert radius == 26              # distance to the photo edge


def test_stays_away_from_hazards():
    safe = np.ones((60, 120), bool)
    safe[:, :60] = False             # left half is a roof, say
    (x, y), _ = landing_spot(safe)
    assert x > 60                    # lands on the right, safe side


def test_photo_edge_counts_as_unsafe():
    safe = np.zeros((40, 40), bool)
    safe[0:10, 0:10] = True          # small safe patch tucked in the corner
    safe[15:35, 15:35] = True        # bigger safe patch in the middle
    (x, y), _ = landing_spot(safe)
    assert 15 <= x < 35 and 15 <= y < 35
