"""The held-out rule on synthetic bodies: no camera or MediaPipe."""

import numpy as np
from perception.hand_pose import ARM_LANDMARKS, POSE_LANDMARK_COUNT, BodyKeypoints, HandPoseConfig, arm_reaches

UPPER_ARM, FOREARM = 0.30, 0.27
"""Metres."""


def body(left_wrist_forward: float, right_wrist_forward: float) -> BodyKeypoints:
    """A person facing the camera, upper arms hanging; each forearm swung forward (towards the camera, -z) by the given
    fraction of a right angle at the elbow."""
    metres = np.zeros((POSE_LANDMARK_COUNT, 3))
    for side, forward, shoulder_x in (("left", left_wrist_forward, 0.18), ("right", right_wrist_forward, -0.18)):
        arm = ARM_LANDMARKS[side]
        shoulder = np.array([shoulder_x, -0.50, 0.0])
        elbow = shoulder + [0.0, UPPER_ARM, 0.0]
        angle = forward * np.pi / 2
        wrist = elbow + FOREARM * np.array([0.0, np.cos(angle), -np.sin(angle)])
        metres[[arm.shoulder, arm.elbow, arm.wrist]] = shoulder, elbow, wrist
    return BodyKeypoints(
        pixels=np.zeros((POSE_LANDMARK_COUNT, 2)), metres=metres, visibility=np.ones(POSE_LANDMARK_COUNT)
    )


def test_a_forearm_held_forward_counts_and_a_hanging_arm_does_not() -> None:
    left, right = arm_reaches(body(left_wrist_forward=1.0, right_wrist_forward=0.0), HandPoseConfig())
    assert left.side == "left" and left.is_held_out
    assert left.forward_reach_fraction is not None and np.isclose(
        left.forward_reach_fraction, FOREARM / (UPPER_ARM + FOREARM)
    )
    assert right.side == "right" and not right.is_held_out
    assert right.forward_reach_fraction is not None and np.isclose(right.forward_reach_fraction, 0.0)


def test_an_arm_the_camera_cannot_see_is_never_held_out() -> None:
    keypoints = body(left_wrist_forward=1.0, right_wrist_forward=1.0)
    keypoints.visibility[ARM_LANDMARKS["left"].elbow] = 0.1
    left, right = arm_reaches(keypoints, HandPoseConfig())
    assert left.forward_reach_fraction is None and not left.is_held_out
    assert right.is_held_out
