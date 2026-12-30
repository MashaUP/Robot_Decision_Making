"""The state encoders of the course notebooks, to compare ours with.

The only change is in the Ant: the velocities are read in the frame of the torso (mjOBJ_XBODY),
the one of the data set, and not in the frame of the axes of inertia (mjOBJ_BODY).
"""

import mujoco
import numpy as np


def _wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def _yaw(xmat):
    rot = xmat.reshape(3, 3)
    return np.arctan2(rot[1, 0], rot[0, 0])


def encode_diffdrive(model, data, target_xy, box_name="box1"):
    robot_xy = data.body("diffdrive").xpos[:2].copy()
    robot_yaw = _yaw(data.body("diffdrive").xmat)
    box_xy = data.body(box_name).xpos[:2].copy()
    robot_box, box_target = box_xy - robot_xy, target_xy - box_xy
    return np.array(
        [
            np.linalg.norm(robot_box),
            _wrap(np.arctan2(robot_box[1], robot_box[0]) - robot_yaw),
            np.linalg.norm(box_target),
            _wrap(np.arctan2(box_target[1], box_target[0]) - robot_yaw),
            model.body(box_name).mass[0],
            model.geom(box_name).friction[0],
        ]
    )


def encode_ant(model, data, target, frame=mujoco.mjtObj.mjOBJ_XBODY):
    torso = data.body("ant")
    rot = torso.xmat.reshape(3, 3)
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, frame, torso.id, vel, 1)
    to_target = target - torso.xpos[:2]
    angle = np.arctan2(to_target[1], to_target[0]) - np.arctan2(rot[1, 0], rot[0, 0])
    return np.concatenate(
        [
            [np.linalg.norm(to_target), np.cos(angle), np.sin(angle)],
            rot[2, :],
            vel[3:],
            vel[:3],
            data.qpos[7:15],
            data.qvel[6:14],
        ]
    )
