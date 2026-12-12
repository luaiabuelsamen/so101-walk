"""Build the free-floating SO-101 MuJoCo model from MuJoCo Menagerie's robotstudio_so101."""
import copy
import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MENAGERIE = os.path.abspath(os.path.join(HERE, "..", "third_party", "mujoco_menagerie",
                                         "robotstudio_so101", "so101.xml"))
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def build_spec(kp=200.0, kv=2.0, torque=1.5, timestep=0.005, simple_gripper=True, visual=True):
    spec = mujoco.MjSpec.from_file(MENAGERIE)
    spec.option.timestep = timestep
    base = spec.body("base")
    base.add_freejoint(name="root")
    # Menagerie's base has no collision geometry: add the bottom plate and the motor tower.
    base.add_geom(name="base_plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0435, 0.0555, 0.004],
                  pos=[0.0211, 0, 0.0016], group=3)
    base.add_geom(name="base_tower", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.040, 0.025, 0.030],
                  pos=[0.013, 0, 0.038], group=3)
    if simple_gripper:
        # Convex-hull jaw meshes only matter for grasping and are slow; the jaw boxes stay.
        for g in spec.geoms:
            if g.classname.name == "collision_gripper_mesh":
                g.contype = 0
                g.conaffinity = 0
    if not visual:
        # Training copy: drop render-only meshes (each model copy is ~65 MB with them). Links carry
        # explicit <inertial>, so masses are unchanged; camera_mount (mass from geoms) is kept.
        drop, keep_mesh = [], set()
        for g in list(spec.geoms):
            cls = g.classname.name
            if g.parent.name != "camera_mount" and (
                    cls == "visual" or (simple_gripper and cls == "collision_gripper_mesh")):
                drop.append(g)
            elif g.meshname:
                keep_mesh.add(g.meshname)
        for g in drop:
            spec.delete(g)
        for mesh in list(spec.meshes):
            mname = mesh.name or os.path.splitext(os.path.basename(mesh.file))[0]
            if mname not in keep_mesh:
                spec.delete(mesh)
    w = spec.worldbody
    w.add_light(pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.85, 0.85, 0.85], rgb2=[0.72, 0.72, 0.72], width=200, height=200,
                     mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.3, 0.3, 0.3])
    mat = spec.add_material(name="grid", texrepeat=[10, 10], texuniform=True)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    # priority=2: the (randomized) floor friction governs every robot-table contact.
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="grid",
               priority=2, condim=3, friction=[0.8, 0.005, 0.0001])
    for a in spec.actuators:
        a.gainprm[0] = kp
        a.biasprm[1] = -kp
        a.biasprm[2] = -kv
        a.forcelimited = True
        a.forcerange = [-torque, torque]
    return spec


_CACHE = {}


def build_model(**kw):
    """Compile once per process (mesh hulls are slow and memory-heavy), hand out copies."""
    key = tuple(sorted(kw.items()))
    if key not in _CACHE:
        _CACHE[key] = build_spec(**kw).compile()
    return copy.deepcopy(_CACHE[key])
