from pathlib import Path

import numpy as np
import pytest

from oseater_perception.evaluation import (ActorTrajectory, CameraModel, load_actor_trajectory,
                                           score_detections, score_tracks, score_zones)

WORLD = Path(__file__).resolve().parents[2] / 'oseater_robot_des' / 'worlds' / 'person.sdf'


def test_spline_passes_through_waypoints_and_loops():
    traj = ActorTrajectory([0, 2, 4], [[0, 0, 1], [2, 0, 1], [0, 0, 1]])
    assert np.allclose(traj.position(2.0), [2, 0, 1])
    assert np.allclose(traj.position(5.0), traj.position(1.0))      # loops every 4 s


def test_tension_one_sticks_to_the_straight_line():
    traj = ActorTrajectory([0, 1, 2, 3], [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0]], tension=1.0)
    x, y, _ = traj.position(0.5)
    assert abs(y) < 1e-9 and abs(x - 0.5) < 1e-9                   # smoothstep midpoint


def test_tension_zero_overshoots_a_turn_in_place():
    # walk to x=2, turn on the spot for 1 s, walk back: Catmull-Rom overshoots past x=2
    traj = ActorTrajectory([0, 4, 5, 9], [[0, 0, 0], [2, 0, 0], [2, 0, 0], [0, 0, 0]])
    assert max(traj.position(t)[0] for t in np.linspace(4, 5, 21)) > 2.05


@pytest.mark.skipif(not WORLD.exists(), reason='world file not found')
def test_world_file_trajectory():
    name, traj = load_actor_trajectory(WORLD)
    assert name == 'walking_person'
    assert traj.period == 22.0
    assert np.allclose(traj.position(0.0)[:2], [3, -2])


def test_camera_model_field_of_view():
    # optical frame: Z forward, X right, Y down; camera at the base origin looking along +x
    r = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    cam = CameraModel(r, [0, 0, 0], [320, 0, 320, 0, 320, 240, 0, 0, 1], 640, 480)
    assert cam.sees([3, 0, 0])
    assert not cam.sees([3, 4, 0])       # 53 deg to the side, outside 90 deg field of view
    assert not cam.sees([-3, 0, 0])      # behind
    assert not cam.sees([9, 0, 0])       # beyond 8 m


def test_detection_scoring():
    frames = [(True, (3, 0), [(3.1, 0)]),             # hit
              (True, (3, 0), []),                      # miss
              (True, (3, 0), [(3, 0), (6, 0)]),        # hit + false
              (False, (3, 0), [(3, 0.1)])]             # out of view: ignored
    s = score_detections(frames, 0.5)
    assert (s['found'], s['frames_with_person'], s['false_detections']) == (2, 3, 1)
    assert s['recall'] == pytest.approx(2 / 3)


def test_tracking_scores_mota_and_id_switch():
    samples = [(True, (3, 0), [('1', (3, 0))]),
               (True, (3, 0), [('2', (3.2, 0))]),     # same person, new ID
               (True, (3, 0), []),                     # miss
               (True, (3, 0), [('2', (3, 0)), ('3', (5, 5))])]   # false track
    s = score_tracks(samples, 0.5)
    assert (s['tracked'], s['missed'], s['false_tracks'], s['id_switches']) == (3, 1, 1, 1)
    assert s['mota'] == pytest.approx(1 - 3 / 4)


def test_zone_scoring():
    pairs = [('STOP', 'STOP'), ('STOP', 'SLOW'), ('CLEAR', 'STOP'), ('SLOW', 'SLOW')]
    s = score_zones(pairs, 0.1)
    assert s['accuracy'] == 0.5
    assert s['missed_stop_s'] == pytest.approx(0.1) and s['false_stop_s'] == pytest.approx(0.1)
