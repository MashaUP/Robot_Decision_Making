"""MuJoCo scenes: a robot from assets/ plus boxes, targets and walls.

The bodies are the ones given in the assignment, added after the body of the robot.
"""

from math import degrees

import mujoco

from config import ASSETS, BOX_SIDE

BOX = """
    <body name="{name}" pos="{x} {y} {half}" euler="0 0 {yaw}">
      <freejoint name="{name}_freejoint"/>
      <geom name="{name}" type="box" size="{half} {half} {half}" rgba="0.75 0.5 0.25 1"
            mass="{mass}" priority="1" friction="{friction} 0.001 0.001"/>
    </body>"""

# As in the course notebook: the robot pushes with its body, not with the wheels
NO_WHEELS = """
    <exclude body1="left_wheel" body2="{name}"/>
    <exclude body1="right_wheel" body2="{name}"/>"""

TARGET = """
    <body name="{name}" pos="{x} {y} {hz}">
      <geom name="{name}" type="{shape}" size="{size}" rgba="{rgba}" contype="0" conaffinity="0"/>
    </body>"""

WALL = """
    <body name="{name}" pos="{x} {y} {hz}">
      <geom name="{name}" type="box" size="{hx} {hy} {hz}" rgba="{rgba}"/>
    </body>"""


def box(name, x, y, mass, friction, yaw=0.0):
    return BOX.format(
        name=name, x=x, y=y, yaw=degrees(yaw), half=BOX_SIDE / 2, mass=mass, friction=friction
    )


def box_target(name, x, y, rgba="0.3 0.8 0.3 0.35"):
    """See-through copy of the box where it has to go."""
    half = BOX_SIDE / 2
    return TARGET.format(name=name, x=x, y=y, hz=half, shape="box", size=f"{half} " * 3, rgba=rgba)


def tile(name, x, y, side, rgba="0.3 0.8 0.3 1"):
    """Coloured square on the floor."""
    size = f"{side / 2} {side / 2} 0.001"
    return TARGET.format(name=name, x=x, y=y, hz=0.001, shape="box", size=size, rgba=rgba)


def wall(name, x, y, length, width, height, rgba="0.7 0.35 0 1"):
    return WALL.format(name=name, x=x, y=y, hx=length / 2, hy=width / 2, hz=height / 2, rgba=rgba)


def build(robot, bodies=(), boxes=()):
    """Compile assets/<robot>.xml with more bodies. The wheels do not touch the named boxes."""
    xml = (ASSETS / f"{robot}.xml").read_text(encoding="utf-8")
    contact = "".join(NO_WHEELS.format(name=b) for b in boxes)
    added = "".join(bodies) + "\n  </worldbody>"
    if contact:
        added += f"\n\n  <contact>{contact}\n  </contact>"
    return mujoco.MjModel.from_xml_string(xml.replace("</worldbody>", added, 1))
