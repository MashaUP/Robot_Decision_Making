"""Both robots have a mirror image, and the Ant also looks the same after a quarter turn.

One recorded sample is then worth two for the wheeled robot and eight for the Ant.
"""

# legs in the order front left, front right, back left, back right
TURNED = [2, 0, 3, 1]  # after a quarter turn to the left, front left is the old back left
MIRRORED = [1, 0, 3, 2]


def mirror_push(f, a):
    """Left becomes right: the two angles change sign, the two wheels change place."""
    f = f.copy()
    f[:, [1, 3]] *= -1
    return f, a[:, ::-1].copy()


def _legs(joints, order, hip_sign=1):
    """Eight values, hip and ankle of each leg, with the legs in another order."""
    legs = joints.reshape(-1, 4, 2)[:, order] * [hip_sign, 1]
    return legs.reshape(joints.shape).astype(joints.dtype)


def turn_walk(f, a, quarters):
    """The same moment described by an ant that faces `quarters` quarter turns more to the left."""
    f = f.copy()
    for _ in range(quarters % 4):
        for x, y in ((1, 2), (3, 4), (6, 7), (9, 10)):  # target, up, velocity, angular velocity
            f[:, x], f[:, y] = f[:, y].copy(), -f[:, x]
        f[:, 12:20], f[:, 20:28], a = (_legs(v, TURNED) for v in (f[:, 12:20], f[:, 20:28], a))
    return f, a


def mirror_walk(f, a):
    f = f.copy()
    # y components change sign, for the angular velocity it is the other way round
    f[:, [2, 4, 7, 9, 11]] *= -1
    f[:, 12:20], f[:, 20:28], a = (_legs(v, MIRRORED, -1) for v in (f[:, 12:20], f[:, 20:28], a))
    return f, a


def random_symmetry(task, f, a, rng):
    """The same samples under a symmetry drawn at random, the identity included."""
    if task == "walk":
        f, a = turn_walk(f, a, int(rng.integers(4)))
    if rng.integers(2):
        f, a = (mirror_push if task == "push" else mirror_walk)(f, a)
    return f, a
