"""Names shared by the scene, the contact checks and the physics."""

ARM_DOFS = 6
MIT_KP_MAX = 500.0
MIT_KD_MAX = 5.0
"""DM motors encode kp on 0..500 and kd on 0..5 in an MIT frame (i2rt/motor_drivers/utils.py)."""
SITE = "grasp_site"
"""Fingertip midpoint, the planner's tool frame."""
TCP_SITE = "tcp_site"
"""The gripper's flange frame, ~15 cm behind the fingertips. The \"TCP never reaches the gift\" check uses it."""


# Contact softness for everything that must not be passed through: stiffer than MuJoCo's default (timeconst
# 0.02 s) but still >= 2 timesteps, which MuJoCo needs for stability.
STIFF_SOLREF = [0.005, 1.0]
STIFF_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]
