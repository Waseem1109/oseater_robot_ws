import numpy as np

from oseater_perception.core import (PersonTracker, crop_and_remove_ground, locate_from_mask,
                                     person_candidates, safety_zone)

H = 0.376


def column(cx, cy, width, height, n=600):
    rng = np.random.default_rng(0)
    return np.stack([rng.uniform(cx - width / 4, cx + width / 4, n),
                     rng.uniform(cy - width / 2, cy + width / 2, n),
                     rng.uniform(0.0, height, n) - H], axis=1)


def test_ground_removed_and_person_sized_cluster_kept():
    ground = np.stack(np.meshgrid(np.linspace(1, 5, 80), np.linspace(-2, 2, 80)), -1)
    ground = np.c_[ground.reshape(-1, 2), np.full(6400, -H)]
    wall = column(6.0, 0.0, 3.0, 1.5, 4000)
    xyz = np.vstack([ground, column(3.0, 1.0, 0.45, 1.3), wall])
    found = person_candidates(crop_and_remove_ground(xyz, H), H)
    assert len(found) == 1
    assert np.allclose(found[0]['centre'][:2], [3.0, 1.0], atol=0.1)


def test_depth_back_projection_ignores_background():
    depth = np.full((480, 640), 9.0, np.float32)
    mask = np.zeros((480, 640), np.uint8)
    mask[200:300, 400:440] = 1
    depth[200:300, 400:436] = 2.0
    centre, _ = locate_from_mask(depth, mask, 337.2, 337.2, 320, 240)
    assert abs(centre[2] - 2.0) < 1e-6 and abs(centre[0] - (417.5 - 320) * 2 / 337.2) < 0.02


def test_lidar_cannot_create_a_person():
    tracker = PersonTracker()
    for i in range(10):
        tracker.lidar_update(i * 0.1, [np.array([3.0, 0.0])])
    assert tracker.people(1.0) == []


def test_lidar_sustains_only_for_a_limited_time():
    tracker = PersonTracker()
    for i in range(5):
        tracker.camera_update(i * 0.1, [(np.array([3.0, 0.0]), 0.1)])
    alive = []
    for i in range(5, 60):
        t = i * 0.1
        tracker.lidar_update(t, [np.array([3.0, 0.0])])
        alive.append((t, len(tracker.people(t))))
    assert {round(t, 1): n for t, n in alive}[1.9] == 1
    assert alive[-1][1] == 0


def test_safety_zone():
    assert safety_zone([(1.8, 0.0)])[0] == 'STOP'
    assert safety_zone([(3.0, 0.5)])[0] == 'SLOW'
    assert safety_zone([(3.0, 2.0)])[0] == 'CLEAR'
    assert safety_zone([])[0] == 'CLEAR'
