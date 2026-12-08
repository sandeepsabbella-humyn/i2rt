"""Choreographed joint-space motion for two arms: motions, segments, and their assembly into trajectories.

A motion works on *poses*: a vector of ``ROLE_COUNT`` role fractions (-1..1 of each role's safe swing) followed by the
gripper command (0..1, absolute). A segment says what each arm does for the same number of beats, and how arm B relates
to arm A: its mirror image, an identical copy, or something of its own.
"""

from dataclasses import dataclass
from typing import List, Literal, Sequence, Tuple, Union

import numpy as np

from core.planning import smooth_progress

ROLE_COUNT = 6
POSE_SIZE = ROLE_COUNT + 1


@dataclass(frozen=True)
class Move:
    """Go to ``pose`` and stop there."""

    pose: Tuple[float, ...]
    beats: float

    def sample(self, start_pose: np.ndarray, beat_seconds: float, timestep_seconds: float) -> np.ndarray:
        sample_count = max(round(self.beats * beat_seconds / timestep_seconds), 1)
        progress = smooth_progress(np.linspace(0.0, 1.0, sample_count + 1)[1:])
        return start_pose + progress[:, None] * (np.asarray(self.pose, float) - start_pose)


@dataclass(frozen=True)
class Wave:
    """Oscillate about the pose the arm is in, ``cycles`` whole times, and come back to rest on it. The swing is
    enveloped by ``sin(pi s)``, so velocity is zero at both ends."""

    amplitude: Tuple[float, ...]
    cycles: int
    beats: float

    def sample(self, start_pose: np.ndarray, beat_seconds: float, timestep_seconds: float) -> np.ndarray:
        sample_count = max(round(self.beats * beat_seconds / timestep_seconds), 1)
        progress = np.linspace(0.0, 1.0, sample_count + 1)[1:]
        swing = np.sin(2 * np.pi * self.cycles * progress) * np.sin(np.pi * progress)
        return start_pose + swing[:, None] * np.asarray(self.amplitude, float)


Motion = Union[Move, Wave]


def total_beats(motions: Sequence[Motion]) -> float:
    return sum(motion.beats for motion in motions)


@dataclass(frozen=True)
class Segment:
    name: str
    relation: Literal["mirrored", "identical", "individual"]
    arm_a: Tuple[Motion, ...]
    arm_b: Tuple[Motion, ...] = ()
    """Only for ``individual``: arm B's own motions, with the same total beats as arm A's."""


def _sample_motions(
    motions: Sequence[Motion], start_pose: np.ndarray, beat_seconds: float, timestep_seconds: float
) -> np.ndarray:
    rows: List[np.ndarray] = []
    pose = start_pose
    for motion in motions:
        samples = motion.sample(pose, beat_seconds, timestep_seconds)
        rows.append(samples)
        pose = samples[-1]
    return np.vstack(rows)


def assemble(
    segments: Sequence[Segment],
    beat_seconds: float,
    timestep_seconds: float,
    mirror_pose_signs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Both arms' pose rows for the whole choreography, and the segment name of every row.

    ``mirror_pose_signs`` are ``POSE_SIZE`` signs that reflect a pose about the table centre (role fractions flip
    where the arm's axis lies in the mirror plane; the gripper never does). Both arms start at rest, at pose zero with
    the gripper open.
    """
    start = np.zeros(POSE_SIZE)
    start[ROLE_COUNT] = 1.0
    pose_a, pose_b = start.copy(), start.copy()
    rows_a: List[np.ndarray] = []
    rows_b: List[np.ndarray] = []
    labels: List[str] = []
    for segment in segments:
        samples_a = _sample_motions(segment.arm_a, pose_a, beat_seconds, timestep_seconds)
        if segment.relation == "individual":
            assert total_beats(segment.arm_b) == total_beats(segment.arm_a), f"{segment.name}: arms differ in length"
            samples_b = _sample_motions(segment.arm_b, pose_b, beat_seconds, timestep_seconds)
        else:
            signs = mirror_pose_signs if segment.relation == "mirrored" else np.ones(POSE_SIZE)
            samples_b = pose_b + signs * (samples_a - pose_a)
        rows_a.append(samples_a)
        rows_b.append(samples_b)
        labels += [segment.name] * len(samples_a)
        pose_a, pose_b = samples_a[-1], samples_b[-1]
    return np.vstack(rows_a), np.vstack(rows_b), labels
