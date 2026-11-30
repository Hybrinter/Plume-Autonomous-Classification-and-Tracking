"""Payload thermal network: nodes, internal conductors, cavity radiation and exterior faces.

``build_payload`` turns a ``DesignConfig`` and a ``Corner`` into a ``PayloadModel``: every
part of the network that does not depend on where the payload is. ``tcs.boundaries``
attaches space, station hardware, the facility or the transfer tray, and the orbit.

Non-obvious points:
- Node list (16 nodes) follows ``research/conduction_network.md`` section 9 with its merge
  advice: the gap pads merge into the imaging end fitting, the hood and the motor rotor
  merge into the camera mount, the strap midpoint is dropped, fasteners and strap fittings
  are lumped into the plates, the SWIR lens is one node.
- Conductor values follow the conduction notes as corrected by their review: motor path
  0.01 / 0.02 / 0.15 W/K, C-mount thread 0.03 / 0.15 / 0.5 W/K, visible front element to
  barrel 0.03 / 0.05 / 0.10 W/K, M4 bolts 0.25 / 0.6 / 1.0 W/K, camera bolts 0.1 / 0.4 /
  1.0 W/K, backstop 12.5 mm thick. Each conductor is a ``ConductorSpec``: one or more
  bands in series, each with its own corner field. Bolted joints, pads, the TIM and
  in-plane spreading take ``corner.joints``; strap ratings, the motor path, the lens
  threads and the heat pipe take ``corner.links``. Plate in-plane conductance is folded in
  series into the joint conductors as a fixed DERIVED value.
- Straps: the GIVEN 0.2 W/K rating is read as the value between the end fittings
  (INPUTS 4), carried as 0.15 / 0.20 / 0.25 W/K. Each strap is that rating in series with
  the bolted joint of every end fitting that is bolted to a plate: one joint for the
  camera strap (the imaging end fitting bears on the pads, which are their own
  conductors), two for the Jetson strap. Nominal end to end: 0.16 and 0.133 W/K.
- What the gap pads bear on is a design input (``PadContact``). GIVEN: the top face of
  each camera body (default); the lens-barrel reading is kept as a sensitivity only.
- The exterior is treated as convex: exterior faces exchange only with space, station
  hardware, the mount plane, neighbors and the environment, never with each other. The
  exposed edges of the kickplates (+z top, +x and -x ends) and the backstop top edge are
  exterior faces with their own finish field.
- The cavity is a closed box made of the inner faces, the imaging assembly box and two
  black openings (+z fully open; the part of the +x face not covered by the lens cover).
  The lens cover is the GIVEN 0.050 m (body z) x 0.100 m (body y) x 0.00625 m aluminum
  plate in the +x face plane, centred on the stowed lens fronts so that it fully blocks
  them (checked when the patches are built); the rest of the +x face is open. Its
  thickness only sets its heat capacity.
- The imaging assembly box is split so that every imaging node owns radiating area: two
  lens-front patches of the ASSUMED aperture areas inside the front face (the rest of the
  front face, the back face and the rear band of the side faces belong to the camera
  mount and hood), a front band of the side faces for the lens barrels and a middle band
  for the camera bodies (ASSUMED axial fractions), visible on the -y half, SWIR on the +y
  half. The lens fronts take the assembly finish (simplification).
- The backstop spans the gap between the kickplates (GIVEN 0.125 m x 0.150 m x
  0.0125 m); its exterior and cavity faces are both the full 0.125 m x 0.150 m.
- The Jetson outer face is the underside of its PCB (GIVEN: faces port, outward, to be
  conformally coated with a coating not yet selected); ``jetson_outer_finish`` is a
  design parameter whose default is an ASSUMED stand-in for that coated board.
- The inner face of the port kickplate belongs to the port-rest node (the Jetson
  footprint position on the plate is not known).
- View factors are cached in memory per (pose, lens cover fitted) with ``functools.lru_cache``
  so that sweeps over finishes and corners do not re-trace rays. Every other dimension
  is a module constant. The ray casting must leak less than ``VF_MAX_LEAK``. A process
  pool can compute each geometry once (``compute_cavity_view_factors``) and seed its
  workers (``prime_cavity_view_factors``).
- Cavity radiation links are named ``cav:<node_a>:<node_b>`` so that they cannot collide
  with links of any other enclosure.
- Flux that enters an opening is treated as diffuse (stated simplification); the stored
  solar-band and infrared-band absorbed fractions spread it over the cavity surfaces.
"""

import enum
import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from .finishes import get_finish, optical
from .radiation import absorbed_fractions, radiation_links, rect_patch, view_factors
from .types import (
    Band,
    Conductor,
    Corner,
    FinishState,
    FloatArray,
    Node,
    Optical,
    Patch,
    RadLink,
    SwitchSense,
    ThermalSwitch,
    ViewFactors,
    c_to_k,
)

# ---------------------------------------------------------------------------------------
# Geometry, body frame, metres (see tcs.types for the frame).
# ---------------------------------------------------------------------------------------
ENV_X_MIN_M: float = -0.100  # GIVEN envelope 0.200 m along x
ENV_X_MAX_M: float = 0.100  # GIVEN
ENV_Y_HALF_M: float = 0.075  # GIVEN envelope 0.150 m along y
ENV_Z_MIN_M: float = 0.0  # GIVEN mounting plate side
ENV_Z_MAX_M: float = 0.150  # GIVEN open side
KICK_LEN_X_M: float = 0.200  # GIVEN kickplate length
KICK_HEIGHT_Z_M: float = 0.150  # GIVEN kickplate height
KICK_THK_M: float = 0.0125  # GIVEN kickplate thickness
BACKSTOP_W_M: float = 0.125  # GIVEN backstop width along y (spans the kickplate gap)
BACKSTOP_H_M: float = 0.150  # GIVEN backstop height along z
BACKSTOP_THK_M: float = 0.0125  # GIVEN backstop thickness
JETSON_FOOT_A_M: float = 0.100  # GIVEN Jetson footprint edge
JETSON_FOOT_B_M: float = 0.090  # GIVEN Jetson footprint edge
MOTOR_FOOT_A_M: float = 0.070  # GIVEN motor footprint edge
MOTOR_FOOT_B_M: float = 0.070  # GIVEN motor footprint edge
COVER_HEIGHT_Z_M: float = 0.050  # GIVEN lens cover height (body z)
COVER_LENGTH_Y_M: float = 0.100  # GIVEN lens cover length (body y)
COVER_THK_M: float = 0.00625  # GIVEN lens cover thickness
ASSEMBLY_AXIS_M: float = 0.12  # ASSUMED imaging assembly length along the optical axis
ASSEMBLY_WIDTH_M: float = 0.10  # ASSUMED imaging assembly width along y (rotation axis)
ASSEMBLY_THICK_M: float = 0.07  # ASSUMED imaging assembly third dimension
ASM_LENS_AXIS_FRACTION: float = 0.40  # ASSUMED front share of the box length: lens barrels
ASM_CAMERA_AXIS_FRACTION: float = 0.25  # ASSUMED middle share of the box length: cameras
ASM_VIS_Y_FRACTION: float = 0.5  # ASSUMED share of the box width (from -y) on the visible side
VIS_APERTURE_D_M: float = 0.040  # ASSUMED visible lens front aperture (conduction notes)
SWIR_APERTURE_D_M: float = 0.025  # ASSUMED SWIR lens front aperture
CARRIER_PLATE_A_M: float = 0.45  # SNIPPET MISSE pallet carrier plate edge
CARRIER_PLATE_B_M: float = 0.24  # SNIPPET MISSE pallet carrier plate edge

CAV_X_MIN_M: float = ENV_X_MIN_M + BACKSTOP_THK_M  # DERIVED backstop inner face
CAV_X_MAX_M: float = ENV_X_MAX_M  # DERIVED +x face of the cavity
CAV_Y_HALF_M: float = ENV_Y_HALF_M - KICK_THK_M  # DERIVED kickplate inner faces
CAV_Z_MIN_M: float = ENV_Z_MIN_M  # DERIVED mounting plate inner face
CAV_Z_MAX_M: float = ENV_Z_MAX_M  # DERIVED open side

KICK_AREA_M2: float = KICK_LEN_X_M * KICK_HEIGHT_Z_M  # DERIVED 0.0300
BACKSTOP_AREA_M2: float = BACKSTOP_W_M * BACKSTOP_H_M  # DERIVED 0.01875
JETSON_FOOT_M2: float = JETSON_FOOT_A_M * JETSON_FOOT_B_M  # DERIVED 0.0090
MOTOR_FOOT_M2: float = MOTOR_FOOT_A_M * MOTOR_FOOT_B_M  # DERIVED 0.0049
KICK_EDGE_TOP_M2: float = KICK_LEN_X_M * KICK_THK_M  # DERIVED 0.0025, +z edge
KICK_EDGE_END_M2: float = KICK_HEIGHT_Z_M * KICK_THK_M  # DERIVED 0.001875, each x end
BACKSTOP_EDGE_TOP_M2: float = BACKSTOP_W_M * BACKSTOP_THK_M  # DERIVED 0.0015625, +z edge
COVER_AREA_M2: float = COVER_HEIGHT_Z_M * COVER_LENGTH_Y_M  # DERIVED 0.005
PAYLOAD_FOOTPRINT_M2: float = KICK_LEN_X_M * 2.0 * ENV_Y_HALF_M  # DERIVED 0.0300
PLATE_EXPOSED_MAX_M2: float = (
    CARRIER_PLATE_A_M * CARRIER_PLATE_B_M - PAYLOAD_FOOTPRINT_M2
)  # DERIVED about 0.078

VF_N_RAYS: int = 200_000  # rays per cavity surface
VF_SEED: int = 20261125  # fixed seed for the cavity view factors
VF_MAX_LEAK: float = 1.0e-3  # largest accepted ray leak of the closed cavity
_EDGE_TOL_M: float = 1.0e-9  # strips thinner than this are not built

# ---------------------------------------------------------------------------------------
# Masses (kg) and specific heats (J/kg/K).
# ---------------------------------------------------------------------------------------
MASS_TOTAL_KG: float = 6.1  # GIVEN
MASS_VIS_CAMERA_KG: float = 0.065  # GIVEN
MASS_SWIR_CAMERA_KG: float = 0.035  # GIVEN
MASS_VIS_LENS_KG: float = 0.260  # GIVEN
MASS_SWIR_LENS_KG: float = 0.109  # GIVEN
MASS_CAMERA_MOUNT_KG: float = 0.200  # GIVEN
MASS_END_FITTING_KG: float = 0.100  # GIVEN
MASS_JETSON_KG: float = 0.400  # GIVEN
MASS_MOTOR_KG: float = 0.489  # GIVEN
MASS_HOOD_KG: float = 0.231  # ASSUMED imaging remainder (hood, brackets), aluminum
MASS_STRAPS_KG: float = 0.29  # ASSUMED straps and their structure-side fittings, copper
MASS_EPS_KG: float = 0.30  # ASSUMED
MASS_FASTENERS_KG: float = 0.30  # ASSUMED fasteners and harness
VIS_FRONT_MASS_FRACTION: float = 30.0 / 182.0  # ASSUMED front element share of the lens
MOTOR_ROTOR_MASS_FRACTION: float = 0.3  # ASSUMED rotor share of the motor mass
RHO_AL_KG_PER_M3: float = 2700.0  # ASSUMED 6061 density
MASS_COVER_KG: float = (
    COVER_HEIGHT_Z_M * COVER_LENGTH_Y_M * COVER_THK_M * RHO_AL_KG_PER_M3
)  # DERIVED from the GIVEN cover volume, about 0.084 kg

CP_AL: float = 896.0  # VERIFIED (INPUTS 8.4)
CP_CU: float = 385.0  # VERIFIED (INPUTS 8.4)
CP_ELECTRONICS: float = 800.0  # ASSUMED cameras, Jetson, EPS
CP_LENS: float = 700.0  # ASSUMED glass plus aluminum barrel
CP_MOTOR: float = 500.0  # ASSUMED steel, copper, magnets
CP_FASTENERS: float = 600.0  # ASSUMED steel fasteners and harness

GIVEN_MASSES_KG: Mapping[str, float] = MappingProxyType(
    {
        "total": MASS_TOTAL_KG,
        "vis_camera": MASS_VIS_CAMERA_KG,
        "swir_camera": MASS_SWIR_CAMERA_KG,
        "vis_lens": MASS_VIS_LENS_KG,
        "swir_lens": MASS_SWIR_LENS_KG,
        "camera_mount": MASS_CAMERA_MOUNT_KG,
        "end_fitting": MASS_END_FITTING_KG,
        "jetson": MASS_JETSON_KG,
        "motor": MASS_MOTOR_KG,
    }
)

# ---------------------------------------------------------------------------------------
# Power (W).
# ---------------------------------------------------------------------------------------
P_JETSON_TRACKING_W: float = 25.0  # GIVEN
P_JETSON_OTHER_W: float = 10.0  # GIVEN "about 10 other tasks"
P_JETSON_MIN_W: float = 6.0  # GIVEN range 5 to 7, midpoint
P_JETSON_HEATER_W: float = 25.0  # GIVEN Jetson can dissipate 25 W in eclipse
P_VIS_CAMERA_W: float = 5.0  # GIVEN
P_SWIR_CAMERA_W: float = 5.0  # GIVEN
P_MOTOR_W: float = 10.0  # GIVEN
P_EPS_FULL_W: float = 5.0  # GIVEN EPS losses at full operation
P_TOTAL_FULL_W: float = 50.0  # GIVEN
EPS_LOSS_FRACTION: float = 0.10  # DERIVED 5 W of 50 W input

# ---------------------------------------------------------------------------------------
# Conductances (W/K) as low / nominal / high bands.
# ---------------------------------------------------------------------------------------
K_AL_W_PER_M_K: float = 167.0  # VERIFIED 6061-T6
G_VIS_FRONT_BARREL = Band(0.03, 0.05, 0.10)  # ASSUMED, conduction review
G_CMOUNT = Band(0.03, 0.15, 0.5)  # ASSUMED, conduction review (each lens)
G_CAMERA_MOUNT = Band(0.1, 0.4, 1.0)  # ASSUMED bolts, each camera (notes section 2, review)
G_PAD_VIS = Band(2.25, 9.0, 36.0)  # DERIVED (conduction notes section 1), k and t ASSUMED
G_PAD_SWIR = Band(1.125, 4.5, 18.0)  # DERIVED (conduction notes section 1), k and t ASSUMED
G_MOUNT_END_FITTING = Band(0.3, 0.8, 2.0)  # ASSUMED bolted
G_STRAP_RATING = Band(0.15, 0.20, 0.25)  # ASSUMED spread around the GIVEN 0.2 W/K rating
G_STRAP_END_JOINT = Band(0.3, 0.8, 3.0)  # ASSUMED bolted end fitting to its plate (notes)
G_MOTOR_PATH = Band(0.01, 0.02, 0.15)  # ASSUMED, conduction review
G_STATOR_KICK = Band(0.3, 1.0, 3.0)  # ASSUMED 4 x M3 flange
G_JETSON_TIM = Band(2.0, 5.0, 20.0)  # ASSUMED 1/R of the TIM
G_PORT_SPREAD = Band(3.0, 5.0, 8.0)  # DERIVED footprint-to-rest spreading
G_M4_PER_BOLT = Band(0.25, 0.6, 1.0)  # ASSUMED, conduction review
N_BOLTS_PER_JOINT: int = 2  # GIVEN minimum "at least two per joint"
G_EPS_PLATE = Band(0.3, 1.0, 3.0)  # ASSUMED 4 x M3
G_COVER_PLATE = Band(0.1, 0.5, 2.0)  # ASSUMED

HEAT_PIPE_G_ON = Band(0.14, 0.37, 1.3)  # ASSUMED, heat pipe review, bolted ends
HEAT_PIPE_G_OFF = Band(0.01, 0.016, 0.03)  # ASSUMED frozen pipe wall
HEAT_PIPE_END_JOINTS: str = "bolted"  # ASSUMED end joints of the heat pipe (strap-type)
HEAT_PIPE_T_ON_C: float = 2.0  # ASSUMED thaw threshold (INPUTS 8A.5 "about 2 C")
HEAT_PIPE_T_OFF_C: float = -2.0  # ASSUMED freeze threshold (supercooling a few K)
HEAT_PIPE_Q_MAX_W: float = 10.0  # ASSUMED transport limit of one 6 mm pipe near 5 C

LENS_SWITCH_G_CLOSED = Band(0.6, 0.9, 1.2)  # SNIPPET 0.6 test, 1.2 flight; nom midpoint
LENS_SWITCH_G_OPEN = Band(0.015, 0.018, 0.02)  # SNIPPET / coatings review
LENS_SWITCH_T_ON_C: float = 5.0  # ASSUMED closing set point (swept 0 to 10 C)
LENS_SWITCH_T_OFF_C: float = 0.0  # ASSUMED opening point (paraffin hysteresis)

GUIDELINE_MIN_C: float = -46.0  # GIVEN Aegis design guideline, low end
GUIDELINE_MAX_C: float = 55.0  # GIVEN Aegis design guideline, high end

DEFAULT_INITIAL_K: float = c_to_k(0.0)

# Node names.
N_VIS_FRONT = "vis_lens_front"
N_VIS_BARREL = "vis_lens_barrel"
N_SWIR_LENS = "swir_lens"
N_VIS_CAM = "vis_camera"
N_SWIR_CAM = "swir_camera"
N_MOUNT = "camera_mount"
N_END_FIT = "end_fitting"
N_STATOR = "motor_stator"
N_KICK_STBD = "kick_stbd"
N_KICK_PORT_J = "kick_port_jetson"
N_KICK_PORT_R = "kick_port_rest"
N_JETSON = "jetson"
N_BACKSTOP = "backstop"
N_PLATE = "plate"
N_EPS = "eps"
N_COVER = "cover"

IMAGING_NODES: tuple[str, ...] = (
    N_VIS_FRONT,
    N_VIS_BARREL,
    N_SWIR_LENS,
    N_VIS_CAM,
    N_SWIR_CAM,
    N_MOUNT,
    N_END_FIT,
)
LENS_NODES: tuple[str, ...] = (N_VIS_FRONT, N_VIS_BARREL, N_SWIR_LENS)

OPEN_Z = "open_z"
OPEN_X = "open_x"

# Cavity surfaces of the imaging assembly.
S_ASSEMBLY = "assembly"
S_VIS_FRONT = "lens_vis_front"
S_SWIR_FRONT = "lens_swir_front"
S_VIS_BARREL = "lens_vis_barrel"
S_SWIR_BARREL = "lens_swir_barrel"
S_VIS_CAM = "vis_camera_body"
S_SWIR_CAM = "swir_camera_body"

STRAP_CAMERA = "strap_camera"
STRAP_JETSON = "strap_jetson"
HEAT_PIPE = "heat_pipe"
CAVITY_LINK_PREFIX = "cav:"


class Pose(enum.Enum):
    """Pose of the imaging assembly.

    STOWED: lens fronts toward +x, facing the lens cover. OPERATING: lens fronts toward
    +z, the open aperture side.
    """

    STOWED = "STOWED"
    OPERATING = "OPERATING"


class PadContact(enum.Enum):
    """What the two gap pads (and so the imaging end fitting) bear on.

    CAMERA: on the top face of each camera body (GIVEN; default). LENS_BARREL: on top of
    each lens barrel (superseded reading, kept for sensitivity only). The GIVEN pad areas
    are used in both readings.
    """

    LENS_BARREL = "LENS_BARREL"
    CAMERA = "CAMERA"


class JointKind(enum.Enum):
    """Which corner field picks the level of a conductor band."""

    JOINT = "JOINT"
    LINK = "LINK"


@dataclass(slots=True, frozen=True)
class DesignConfig:
    """One payload design.

    Inputs:
        port_kickplate_finish (str): exterior of the port kickplate (carries the Jetson).
        starboard_kickplate_finish (str): exterior of the starboard kickplate (motor).
        backstop_finish (str): exterior of the backstop (counted as radiator area).
        edge_finish (str): exposed edges of the kickplates and the backstop.
        cover_finish (str): lens cover exterior.
        plate_finish (str): exposed mounting plate (+z margins around the payload).
        cavity_finish (str): inner faces of kickplates, backstop, plate and cover.
        assembly_finish (str): imaging assembly exterior (mount, hood, cameras, lens
            barrels and lens fronts).
        jetson_outer_finish (str): outer face of the Jetson, the underside of its PCB, to be
            conformally coated (GIVEN; coating not selected). The default black anodize
            is an ASSUMED stand-in for a dark, high-emittance coated board.
        motor_outer_finish (str): outer face of the motor (ASSUMED black anodize).
        finish_state (FinishState): NEW or AGED absorptance.
        camera_strap_g_w_per_k (float | None): overrides the camera strap end-to-end
            conductance (rating and end joint) at every corner level.
        jetson_strap_g_w_per_k (float | None): same for the Jetson strap.
        plate_exposed_area_m2 (float): exposed mounting plate area that radiates toward
            +z, 0 to about ``PLATE_EXPOSED_MAX_M2``.
        heat_pipe (bool): copper-water pipe from the Jetson footprint to the starboard
            kickplate in place of the second strap.
        lens_strap_switch (bool): paraffin switch in series with the camera strap.
        pose (Pose): imaging assembly pose.
        lens_cover (bool): True (GIVEN) for the lens cover on the +x face; False removes it
            (sensitivity only; the whole +x face is then open).
        pad_contact (PadContact): what the gap pads bear on.
    Notes: finish names are keys of ``tcs.finishes.FINISHES``. The default is the owner
    baseline: AZ-93 on the radiators (kickplates and backstop) and their edges, black
    anodize inside the cavity and on the imaging assembly (ASSUMED), AZ-93 on the cover
    and plate (ASSUMED). ``with_kickplate_finish`` sets both kickplates at once.
    """

    port_kickplate_finish: str = "az93"
    starboard_kickplate_finish: str = "az93"
    backstop_finish: str = "az93"
    edge_finish: str = "az93"  # ASSUMED the radiator coating wraps the plate edges
    cover_finish: str = "az93"  # ASSUMED
    plate_finish: str = "az93"  # ASSUMED
    cavity_finish: str = "black_anodize"  # ASSUMED
    assembly_finish: str = "black_anodize"  # ASSUMED
    jetson_outer_finish: str = "black_anodize"  # ASSUMED stand-in for the coated PCB
    motor_outer_finish: str = "black_anodize"  # ASSUMED
    finish_state: FinishState = FinishState.NEW
    camera_strap_g_w_per_k: float | None = None
    jetson_strap_g_w_per_k: float | None = None
    plate_exposed_area_m2: float = 0.0
    heat_pipe: bool = False
    lens_strap_switch: bool = False
    pose: Pose = Pose.OPERATING
    lens_cover: bool = True
    pad_contact: PadContact = PadContact.CAMERA


def with_kickplate_finish(cfg: DesignConfig, finish: str) -> DesignConfig:
    """Return a copy of a design with the same finish on both kickplates.

    Inputs: cfg (DesignConfig); finish (str), key of ``tcs.finishes.FINISHES``.
    Outputs: DesignConfig. Notes: the edge, backstop and other finishes are unchanged.
    """
    return replace(cfg, port_kickplate_finish=finish, starboard_kickplate_finish=finish)


@dataclass(slots=True, frozen=True)
class PowerState:
    """Dissipation of each heat source.

    Inputs: jetson_w, vis_camera_w, swir_camera_w, motor_w, eps_w (float), W.
    Notes: use the constructors for the GIVEN operating points.
    """

    jetson_w: float
    vis_camera_w: float
    swir_camera_w: float
    motor_w: float
    eps_w: float

    @staticmethod
    def unpowered() -> PowerState:
        """Return the all-off state.

        Outputs: PowerState with every source at 0 W.
        """
        return PowerState(0.0, 0.0, 0.0, 0.0, 0.0)

    @staticmethod
    def idle() -> PowerState:
        """Return the idle state: Jetson on other tasks, cameras and motor off.

        Outputs: PowerState (Jetson 10 W, EPS loss on the delivered 10 W).
        """
        return PowerState(P_JETSON_OTHER_W, 0.0, 0.0, 0.0, eps_loss_w(P_JETSON_OTHER_W))

    @staticmethod
    def full() -> PowerState:
        """Return the full operation state of INPUTS.md 5.2.

        Outputs: PowerState (25, 5, 5, 10, 5 W; 50 W total).
        """
        return PowerState(
            P_JETSON_TRACKING_W, P_VIS_CAMERA_W, P_SWIR_CAMERA_W, P_MOTOR_W, P_EPS_FULL_W
        )

    def total_w(self) -> float:
        """Return the total dissipation.

        Outputs: float, W.
        """
        return self.jetson_w + self.vis_camera_w + self.swir_camera_w + self.motor_w + self.eps_w


def eps_loss_w(delivered_w: float) -> float:
    """Return the EPS conversion loss for a delivered load.

    Inputs: delivered_w (float), power delivered to the loads, W.
    Outputs: float, W.
    Notes: the loss is 10 percent of the EPS input, so ``loss = f / (1 - f) * delivered``;
    45 W delivered gives 5 W, as GIVEN for full operation. Proportional loss with no
    fixed part is ASSUMED (a real converter also has a no-load loss).
    """
    return EPS_LOSS_FRACTION / (1.0 - EPS_LOSS_FRACTION) * delivered_w


@dataclass(slots=True, frozen=True)
class NodeLimits:
    """Temperature limits of one node, kelvin, None where no limit applies.

    Inputs: cold_survival_k, min_turn_on_k, hot_operating_k (float | None).
    """

    cold_survival_k: float | None
    min_turn_on_k: float | None
    hot_operating_k: float | None


def _limits_c(survival: float | None, turn_on: float | None, hot: float | None) -> NodeLimits:
    """Build NodeLimits from deg C values.

    Inputs: survival, turn_on, hot (float | None), deg C.
    Outputs: NodeLimits in kelvin.
    """
    return NodeLimits(
        None if survival is None else c_to_k(survival),
        None if turn_on is None else c_to_k(turn_on),
        None if hot is None else c_to_k(hot),
    )


LIMITS: Mapping[str, NodeLimits] = MappingProxyType(
    {
        N_VIS_FRONT: _limits_c(-20.0, -20.0, 60.0),  # GIVEN visible lens
        N_VIS_BARREL: _limits_c(-20.0, -20.0, 60.0),  # GIVEN visible lens
        N_SWIR_LENS: _limits_c(-20.0, -20.0, 60.0),  # GIVEN
        N_VIS_CAM: _limits_c(-25.0, -5.0, 45.0),  # GIVEN
        N_SWIR_CAM: _limits_c(-50.0, -20.0, 85.0),  # GIVEN
        N_STATOR: _limits_c(-30.0, -20.0, 70.0),  # GIVEN motor
        N_JETSON: _limits_c(None, -20.0, 90.0),  # GIVEN, 90 C at the die
        N_KICK_PORT_J: _limits_c(None, None, 80.0),  # GIVEN, about 80 C at the cooled surface
    }
)


@dataclass(slots=True, frozen=True)
class ExteriorSurface:
    """One exterior face that exchanges only with the environment and the sinks.

    Inputs:
        name (str): unique label.
        node (str): thermal node.
        area_m2 (float): radiating area.
        normal_body (FloatArray, (3,)): outward unit normal, body frame.
        optical (Optical): resolved absorptance and emittance.
    """

    name: str
    node: str
    area_m2: float
    normal_body: FloatArray  # np.ndarray[float64, (3,)]
    optical: Optical


@dataclass(slots=True, frozen=True)
class CavitySurface:
    """One radiating surface of the cavity enclosure.

    Inputs: name (str); node (str), thermal node or opening name; area_m2 (float);
    optical (Optical), black (1, 1) for an opening.
    """

    name: str
    node: str
    area_m2: float
    optical: Optical


@dataclass(slots=True, frozen=True)
class Opening:
    """One black opening of the cavity.

    Inputs:
        name (str): opening name, also its pseudo node in ``PayloadModel.cavity_links``.
        area_m2 (float): opening area.
        normal_body (FloatArray, (3,)): outward unit normal (away from the cavity).
        solar_fractions (tuple[tuple[str, float], ...]): fraction of diffuse solar-band
            flux entering here that is absorbed by each node.
        ir_fractions (tuple[tuple[str, float], ...]): same for infrared-band flux.
        solar_escape (float), ir_escape (float): fractions that leave through any opening.
    """

    name: str
    area_m2: float
    normal_body: FloatArray  # np.ndarray[float64, (3,)]
    solar_fractions: tuple[tuple[str, float], ...]
    ir_fractions: tuple[tuple[str, float], ...]
    solar_escape: float
    ir_escape: float


@dataclass(slots=True, frozen=True)
class PayloadModel:
    """The internal network of the payload before boundaries are attached.

    Inputs:
        nodes (tuple[Node, ...]): diffusion nodes with capacitances.
        conductors (tuple[Conductor, ...]): internal conductors at the chosen corner.
        conductor_bands (tuple[tuple[str, Band], ...]): band of every fixed conductor
            (series parts combined level by level).
        cavity_links (tuple[RadLink, ...]): cavity radiation links; ends named after an
            opening are pseudo nodes that ``tcs.boundaries`` maps to space and sinks.
        exterior (tuple[ExteriorSurface, ...]): exterior faces.
        openings (tuple[Opening, ...]): cavity openings.
        cavity_surfaces (tuple[CavitySurface, ...]): cavity surfaces in view-factor order.
        cavity_vf (ViewFactors): cavity view factors.
        source_nodes (Mapping[str, str]): node of each heat source (jetson, vis_camera,
            swir_camera, motor, eps).
        imaging_nodes (tuple[str, ...]): nodes of the rotating imaging assembly.
        plate_node (str): node that carries the mount interface.
        plate_area_m2 (float): footprint plus exposed plate area (covers a tray).
    """

    nodes: tuple[Node, ...]
    conductors: tuple[Conductor, ...]
    conductor_bands: tuple[tuple[str, Band], ...]
    cavity_links: tuple[RadLink, ...]
    exterior: tuple[ExteriorSurface, ...]
    openings: tuple[Opening, ...]
    cavity_surfaces: tuple[CavitySurface, ...]
    cavity_vf: ViewFactors
    source_nodes: Mapping[str, str]
    plate_area_m2: float
    imaging_nodes: tuple[str, ...] = IMAGING_NODES
    plate_node: str = N_PLATE

    def total_capacitance_j_per_k(self) -> float:
        """Return the sum of node capacitances.

        Outputs: float, J/K.
        """
        return sum(n.capacitance_j_per_k for n in self.nodes)


# ---------------------------------------------------------------------------------------
# Capacitances.
# ---------------------------------------------------------------------------------------
def _kickplate_mass_kg() -> float:
    """Return the mass of one kickplate from its GIVEN dimensions.

    Outputs: float, kg (about 1.01 kg). Notes: the motor cut-out is not subtracted.
    """
    return KICK_LEN_X_M * KICK_HEIGHT_Z_M * KICK_THK_M * RHO_AL_KG_PER_M3


def _backstop_mass_kg() -> float:
    """Return the backstop mass from its GIVEN dimensions (12.5 mm thick).

    Outputs: float, kg (about 0.633 kg).
    """
    return BACKSTOP_W_M * BACKSTOP_H_M * BACKSTOP_THK_M * RHO_AL_KG_PER_M3


def plate_mass_kg() -> float:
    """Return the mounting plate mass as the remainder of the GIVEN 6.1 kg.

    Outputs: float, kg (about 0.58 kg).
    Notes: every other mass is GIVEN or ASSUMED above; the plate takes what is left, as in
    the conduction notes (whose 0.88 kg drops by the thicker, wider 12.5 mm backstop;
    the lens cover mass follows from its GIVEN volume).
    """
    others = (
        MASS_VIS_CAMERA_KG
        + MASS_SWIR_CAMERA_KG
        + MASS_VIS_LENS_KG
        + MASS_SWIR_LENS_KG
        + MASS_CAMERA_MOUNT_KG
        + MASS_END_FITTING_KG
        + MASS_JETSON_KG
        + MASS_MOTOR_KG
        + MASS_HOOD_KG
        + 2.0 * _kickplate_mass_kg()
        + _backstop_mass_kg()
        + MASS_STRAPS_KG
        + MASS_EPS_KG
        + MASS_COVER_KG
        + MASS_FASTENERS_KG
    )
    return MASS_TOTAL_KG - others


def node_capacitances() -> Mapping[str, float]:
    """Return the heat capacity of every payload node.

    Outputs: Mapping[str, float], J/K; the total is about 4.83 kJ/K.
    Notes:
        - Visible lens 0.26 kg x 700 split 30 / 152 J/K between front element and barrel.
        - Camera mount = mount 0.2 kg Al + hood 0.231 kg Al + motor rotor (30 percent of the
          motor, ASSUMED). Motor stator takes the other 70 percent at 500 J/kg/K.
        - End fitting 0.1 kg Cu; the pads are negligible.
        - Port kickplate split by area: the Jetson footprint share (0.3) to the footprint
          node. Strap and fitting copper (0.29 kg) goes half to the backstop and a quarter
          to each plate under the second strap. Fasteners and harness (0.3 kg at
          600 J/kg/K) go in equal parts to port rest, starboard, backstop and plate.
    """
    kick_c = _kickplate_mass_kg() * CP_AL
    foot_share = JETSON_FOOT_M2 / KICK_AREA_M2
    straps_c = MASS_STRAPS_KG * CP_CU
    fast_c = MASS_FASTENERS_KG * CP_FASTENERS
    lens_vis_c = MASS_VIS_LENS_KG * CP_LENS
    motor_c = MASS_MOTOR_KG * CP_MOTOR
    return MappingProxyType(
        {
            N_VIS_FRONT: lens_vis_c * VIS_FRONT_MASS_FRACTION,
            N_VIS_BARREL: lens_vis_c * (1.0 - VIS_FRONT_MASS_FRACTION),
            N_SWIR_LENS: MASS_SWIR_LENS_KG * CP_LENS,
            N_VIS_CAM: MASS_VIS_CAMERA_KG * CP_ELECTRONICS,
            N_SWIR_CAM: MASS_SWIR_CAMERA_KG * CP_ELECTRONICS,
            N_MOUNT: (MASS_CAMERA_MOUNT_KG + MASS_HOOD_KG) * CP_AL
            + motor_c * MOTOR_ROTOR_MASS_FRACTION,
            N_END_FIT: MASS_END_FITTING_KG * CP_CU,
            N_STATOR: motor_c * (1.0 - MOTOR_ROTOR_MASS_FRACTION),
            N_KICK_STBD: kick_c + 0.25 * straps_c + 0.25 * fast_c,
            N_KICK_PORT_J: kick_c * foot_share + 0.25 * straps_c,
            N_KICK_PORT_R: kick_c * (1.0 - foot_share) + 0.25 * fast_c,
            N_JETSON: MASS_JETSON_KG * CP_ELECTRONICS,
            N_BACKSTOP: _backstop_mass_kg() * CP_AL + 0.5 * straps_c + 0.25 * fast_c,
            N_PLATE: plate_mass_kg() * CP_AL + 0.25 * fast_c,
            N_EPS: MASS_EPS_KG * CP_ELECTRONICS,
            N_COVER: MASS_COVER_KG * CP_AL,
        }
    )


# ---------------------------------------------------------------------------------------
# Conductors.
# ---------------------------------------------------------------------------------------
def series_band(first: Band, second: Band) -> Band:
    """Return two conductance bands in series, level by level.

    Inputs: first, second (Band), W/K.
    Outputs: Band, W/K.
    """
    return Band(
        1.0 / (1.0 / first.lo + 1.0 / second.lo),
        1.0 / (1.0 / first.nom + 1.0 / second.nom),
        1.0 / (1.0 / first.hi + 1.0 / second.hi),
    )


def _fixed(value: float) -> Band:
    """Return a band with one value at every level.

    Inputs: value (float). Outputs: Band.
    """
    return Band(value, value, value)


def _in_plane_g(thk_m: float, width_m: float, length_m: float) -> float:
    """Return the in-plane conductance of an aluminum plate strip.

    Inputs: thk_m, width_m, length_m (float), m.
    Outputs: float, W/K, ``k t w / L``.
    """
    return K_AL_W_PER_M_K * thk_m * width_m / length_m


def _structure_joint_bands() -> tuple[Band, Band]:
    """Return the backstop-to-kickplate and kickplate-to-plate conductor bands.

    Outputs: tuple (backstop to kickplate, kickplate to plate), W/K.
    Notes: each is ``N_BOLTS_PER_JOINT`` M4 bolts in series with the DERIVED in-plane
    conductance between the node centres and the joint: half the backstop span (2.51 W/K
    full span, so 5.0 W/K for half) plus the kickplate from its centre to the -x end
    (3.1 W/K); kickplate to plate uses the kickplate from centre to the plate edge
    (5.6 W/K). Nominal results: 0.74 and 0.99 W/K.
    """
    bolts = Band(
        N_BOLTS_PER_JOINT * G_M4_PER_BOLT.lo,
        N_BOLTS_PER_JOINT * G_M4_PER_BOLT.nom,
        N_BOLTS_PER_JOINT * G_M4_PER_BOLT.hi,
    )
    g_bs_half = 2.0 * _in_plane_g(BACKSTOP_THK_M, BACKSTOP_H_M, BACKSTOP_W_M)
    g_kick_x = _in_plane_g(KICK_THK_M, KICK_HEIGHT_Z_M, 0.5 * KICK_LEN_X_M)
    g_kick_z = _in_plane_g(KICK_THK_M, KICK_LEN_X_M, 0.5 * KICK_HEIGHT_Z_M)
    bs_path = 1.0 / (1.0 / g_bs_half + 1.0 / g_kick_x)
    return series_band(bolts, _fixed(bs_path)), series_band(bolts, _fixed(g_kick_z))


def _pick(band: Band, kind: JointKind, corner: Corner) -> float:
    """Return the band value for the corner level of its kind.

    Inputs: band (Band); kind (JointKind); corner (Corner).
    Outputs: float, W/K.
    """
    return band.pick(corner.joints if kind is JointKind.JOINT else corner.links)


@dataclass(slots=True, frozen=True)
class ConductorSpec:
    """One fixed internal conductor as bands in series.

    Inputs:
        name (str): conductor name.
        node_a, node_b (str): end nodes.
        parts (tuple[tuple[Band, JointKind], ...]): series parts, each with the corner
            field that picks its level (at least one part).
    Notes: a strap mixes a LINK part (the rating) with JOINT parts (bolted end fittings),
    so one corner can pick different levels for its parts.
    """

    name: str
    node_a: str
    node_b: str
    parts: tuple[tuple[Band, JointKind], ...]

    def value(self, corner: Corner) -> float:
        """Return the series conductance at a corner.

        Inputs: corner (Corner). Outputs: float, W/K.
        """
        return 1.0 / sum(1.0 / _pick(band, kind, corner) for band, kind in self.parts)

    def band(self) -> Band:
        """Return the series conductance with every part at the same level.

        Outputs: Band, W/K. Notes: equals ``value`` for any corner whose joint and link
        levels agree (all predefined corners).
        """
        out = self.parts[0][0]
        for band, _ in self.parts[1:]:
            out = series_band(out, band)
        return out


def _camera_strap_parts(cfg: DesignConfig) -> tuple[tuple[Band, JointKind], ...]:
    """Return the series parts of the camera strap.

    Inputs: cfg (DesignConfig). Outputs: tuple of (Band, JointKind).
    Notes: rating (LINK) plus the bolted backstop-side end fitting (JOINT); the imaging
    end fitting bears on the pads. An override replaces both by one fixed value.
    """
    if cfg.camera_strap_g_w_per_k is not None:
        return ((_fixed(cfg.camera_strap_g_w_per_k), JointKind.LINK),)
    return ((G_STRAP_RATING, JointKind.LINK), (G_STRAP_END_JOINT, JointKind.JOINT))


def _jetson_strap_parts(cfg: DesignConfig) -> tuple[tuple[Band, JointKind], ...]:
    """Return the series parts of the Jetson strap.

    Inputs: cfg (DesignConfig). Outputs: tuple of (Band, JointKind).
    Notes: rating (LINK) plus two bolted end fittings (JOINT), one on each kickplate.
    """
    if cfg.jetson_strap_g_w_per_k is not None:
        return ((_fixed(cfg.jetson_strap_g_w_per_k), JointKind.LINK),)
    j = JointKind.JOINT
    return ((G_STRAP_RATING, JointKind.LINK), (G_STRAP_END_JOINT, j), (G_STRAP_END_JOINT, j))


def camera_strap_g_w_per_k(cfg: DesignConfig, corner: Corner) -> float:
    """Return the camera strap end-to-end conductance of a design at a corner.

    Inputs: cfg (DesignConfig); corner (Corner). Outputs: float, W/K (0.16 nominal).
    """
    return ConductorSpec(STRAP_CAMERA, N_END_FIT, N_BACKSTOP, _camera_strap_parts(cfg)).value(
        corner
    )


def conductor_table(cfg: DesignConfig) -> tuple[ConductorSpec, ...]:
    """Return every fixed (non-switched) internal conductor.

    Inputs: cfg (DesignConfig).
    Outputs: tuple[ConductorSpec, ...].
    Notes: the camera strap is listed here only without the lens strap switch, and the
    Jetson strap only without the heat pipe. The pads join the end fitting to the lens
    barrels (visible barrel, SWIR lens) or to the camera bodies, by ``cfg.pad_contact``.
    """
    bs_kick, kick_plate = _structure_joint_bands()
    j = JointKind.JOINT
    lk = JointKind.LINK
    if cfg.pad_contact is PadContact.LENS_BARREL:
        pad_vis_node, pad_swir_node = N_VIS_BARREL, N_SWIR_LENS
    else:
        pad_vis_node, pad_swir_node = N_VIS_CAM, N_SWIR_CAM
    rows: list[tuple[str, str, str, Band, JointKind]] = [
        ("vis_front_barrel", N_VIS_FRONT, N_VIS_BARREL, G_VIS_FRONT_BARREL, lk),
        ("vis_cmount", N_VIS_BARREL, N_VIS_CAM, G_CMOUNT, lk),
        ("swir_cmount", N_SWIR_LENS, N_SWIR_CAM, G_CMOUNT, lk),
        ("vis_camera_mount", N_VIS_CAM, N_MOUNT, G_CAMERA_MOUNT, j),
        ("swir_camera_mount", N_SWIR_CAM, N_MOUNT, G_CAMERA_MOUNT, j),
        ("pad_vis", pad_vis_node, N_END_FIT, G_PAD_VIS, j),
        ("pad_swir", pad_swir_node, N_END_FIT, G_PAD_SWIR, j),
        ("mount_end_fitting", N_MOUNT, N_END_FIT, G_MOUNT_END_FITTING, j),
        ("motor_path", N_MOUNT, N_STATOR, G_MOTOR_PATH, lk),
        ("stator_kick", N_STATOR, N_KICK_STBD, G_STATOR_KICK, j),
        ("jetson_tim", N_JETSON, N_KICK_PORT_J, G_JETSON_TIM, j),
        ("port_spread", N_KICK_PORT_J, N_KICK_PORT_R, G_PORT_SPREAD, j),
        ("backstop_port", N_BACKSTOP, N_KICK_PORT_R, bs_kick, j),
        ("backstop_stbd", N_BACKSTOP, N_KICK_STBD, bs_kick, j),
        ("port_plate", N_KICK_PORT_R, N_PLATE, kick_plate, j),
        ("stbd_plate", N_KICK_STBD, N_PLATE, kick_plate, j),
        ("eps_plate", N_EPS, N_PLATE, G_EPS_PLATE, j),
        ("cover_plate", N_COVER, N_PLATE, G_COVER_PLATE, j),
    ]
    specs = [ConductorSpec(n, a, b, ((band, kind),)) for n, a, b, band, kind in rows]
    if not cfg.lens_strap_switch:
        specs.append(ConductorSpec(STRAP_CAMERA, N_END_FIT, N_BACKSTOP, _camera_strap_parts(cfg)))
    if not cfg.heat_pipe:
        specs.append(
            ConductorSpec(STRAP_JETSON, N_KICK_PORT_J, N_KICK_STBD, _jetson_strap_parts(cfg))
        )
    return tuple(specs)


def _switched_conductors(cfg: DesignConfig, corner: Corner) -> tuple[Conductor, ...]:
    """Return the switched conductors of a design (heat pipe, lens strap switch).

    Inputs: cfg (DesignConfig); corner (Corner).
    Outputs: tuple[Conductor, ...], heat pipe first if present.
    Notes:
        - Heat pipe: copper-water, Jetson footprint to starboard kickplate, ends bolted
          (``HEAT_PIPE_END_JOINTS``), so on 0.14 / 0.37 / 1.3 W/K; frozen wall 0.01 /
          0.016 / 0.03 W/K; senses the colder end; on above 2 C, off below -2 C; 10 W
          transport limit; starts off (the payload arrives frozen).
        - Lens strap switch: paraffin switch at the backstop end of the camera strap,
          sensing the backstop (node b). Its conductance is the end-to-end strap in series
          with the closed (0.6 / 0.9 / 1.2 W/K) or open (0.015 / 0.018 / 0.02 W/K) switch;
          closes above 5 C, opens below 0 C; starts open.
    """
    out: list[Conductor] = []
    lv = corner.links
    if cfg.heat_pipe:
        pipe = ThermalSwitch(
            g_on_w_per_k=HEAT_PIPE_G_ON.pick(lv),
            g_off_w_per_k=HEAT_PIPE_G_OFF.pick(lv),
            t_on_k=c_to_k(HEAT_PIPE_T_ON_C),
            t_off_k=c_to_k(HEAT_PIPE_T_OFF_C),
            sense=SwitchSense.COLDER_END,
            q_max_w=HEAT_PIPE_Q_MAX_W,
            initial_on=False,
        )
        out.append(Conductor(HEAT_PIPE, N_KICK_PORT_J, N_KICK_STBD, 0.0, pipe))
    if cfg.lens_strap_switch:
        strap_g = camera_strap_g_w_per_k(cfg, corner)
        g_closed = 1.0 / (1.0 / strap_g + 1.0 / LENS_SWITCH_G_CLOSED.pick(lv))
        g_open = 1.0 / (1.0 / strap_g + 1.0 / LENS_SWITCH_G_OPEN.pick(lv))
        sw = ThermalSwitch(
            g_on_w_per_k=g_closed,
            g_off_w_per_k=g_open,
            t_on_k=c_to_k(LENS_SWITCH_T_ON_C),
            t_off_k=c_to_k(LENS_SWITCH_T_OFF_C),
            sense=SwitchSense.NODE_B,
            q_max_w=math.inf,
            initial_on=False,
        )
        out.append(Conductor(STRAP_CAMERA, N_END_FIT, N_BACKSTOP, 0.0, sw))
    return tuple(out)


# ---------------------------------------------------------------------------------------
# Cavity geometry and radiation.
# ---------------------------------------------------------------------------------------
def _rect(
    name: str,
    surface: str,
    axis: int,
    sign: int,
    plane: float,
    span_i: tuple[float, float],
    span_j: tuple[float, float],
) -> Patch:
    """Build an axis-aligned rectangle with a chosen emitting side.

    Inputs:
        name, surface (str): patch and surface names.
        axis (int): 0, 1, 2 for the normal along x, y, z.
        sign (int): +1 or -1, direction of the emitting normal along ``axis``.
        plane (float): coordinate of the rectangle along ``axis``, m.
        span_i, span_j (tuple[float, float]): extents along the cyclic next axes
            ``i = (axis + 1) % 3`` and ``j = (axis + 2) % 3``, m.
    Outputs: Patch whose ``edge_u x edge_v`` points along ``sign`` times the axis.
    """
    i = (axis + 1) % 3
    j = (axis + 2) % 3
    origin = np.zeros(3, dtype=np.float64)  # np.ndarray[float64, (3,)]
    origin[axis] = plane
    origin[i] = span_i[0]
    origin[j] = span_j[0]
    vec_i = np.zeros(3, dtype=np.float64)  # np.ndarray[float64, (3,)]
    vec_j = np.zeros(3, dtype=np.float64)  # np.ndarray[float64, (3,)]
    vec_i[i] = span_i[1] - span_i[0]
    vec_j[j] = span_j[1] - span_j[0]
    if sign > 0:
        return rect_patch(name, surface, origin, vec_i, vec_j)
    return rect_patch(name, surface, origin, vec_j, vec_i)


def _face_rect(
    name: str,
    surface: str,
    axis: int,
    sign: int,
    plane: float,
    spans: dict[int, tuple[float, float]],
) -> Patch:
    """Build an axis-aligned rectangle from per-axis spans.

    Inputs: name, surface (str); axis (int), normal axis; sign (int); plane (float), m;
        spans (dict[int, tuple[float, float]]), extent along each of the two in-plane axes.
    Outputs: Patch (see ``_rect``).
    """
    return _rect(name, surface, axis, sign, plane, spans[(axis + 1) % 3], spans[(axis + 2) % 3])


def assembly_box(pose: Pose) -> tuple[FloatArray, FloatArray, int]:
    """Return the imaging assembly box for a pose.

    Inputs: pose (Pose).
    Outputs: tuple (center (FloatArray (3,)), size (FloatArray (3,)), front axis (int)).
    Notes: the box is centred in the cavity. The rotation axis is body y (the motor is on
    the starboard kickplate), so the 0.10 m width stays along y and the optical axis is
    x (stowed) or z (operating). The lens fronts face +front-axis.
    """
    center = np.array(
        [
            0.5 * (CAV_X_MIN_M + CAV_X_MAX_M),
            0.0,
            0.5 * (CAV_Z_MIN_M + CAV_Z_MAX_M),
        ],
        dtype=np.float64,
    )  # np.ndarray[float64, (3,)]
    if pose is Pose.STOWED:
        size = np.array([ASSEMBLY_AXIS_M, ASSEMBLY_WIDTH_M, ASSEMBLY_THICK_M])
        return center, size, 0
    size = np.array([ASSEMBLY_THICK_M, ASSEMBLY_WIDTH_M, ASSEMBLY_AXIS_M])
    return center, size, 2


def lens_front_side_m() -> tuple[float, float]:
    """Return the edge of the square lens-front patches.

    Outputs: tuple (visible, SWIR), m. Each square has the area of its ASSUMED circular
    aperture, ``pi d^2 / 4``.
    """
    return (
        0.5 * math.sqrt(math.pi) * VIS_APERTURE_D_M,
        0.5 * math.sqrt(math.pi) * SWIR_APERTURE_D_M,
    )


def _front_face_patches(
    lo: FloatArray, hi: FloatArray, center: FloatArray, front_axis: int, w_axis: int
) -> list[Patch]:
    """Tile the lens-front face of the assembly box.

    Inputs: lo, hi, center (FloatArray (3,)), box corners and centre; front_axis (int);
        w_axis (int), the in-plane axis of the face other than y.
    Outputs: list[Patch]: one square per lens front (true aperture area) centred on its
    half of the face, and rectangles of the assembly surface that fill the rest.
    Notes: raises ValueError if a lens front does not fit in its half.
    """
    y_split = float(lo[1] + ASM_VIS_Y_FRACTION * (hi[1] - lo[1]))
    s_vis, s_swir = lens_front_side_m()
    w_c = float(center[w_axis])
    w_lo, w_hi = float(lo[w_axis]), float(hi[w_axis])
    holes = (
        (S_VIS_FRONT, 0.5 * (float(lo[1]) + y_split), s_vis, float(lo[1]), y_split),
        (S_SWIR_FRONT, 0.5 * (y_split + float(hi[1])), s_swir, y_split, float(hi[1])),
    )
    plane = float(hi[front_axis])
    out: list[Patch] = []
    count = 0

    def add(surface: str, y_span: tuple[float, float], w_span: tuple[float, float]) -> None:
        """Append one rectangle of the front face if it is not degenerate."""
        nonlocal count
        if y_span[1] - y_span[0] <= _EDGE_TOL_M or w_span[1] - w_span[0] <= _EDGE_TOL_M:
            return
        spans = {1: y_span, w_axis: w_span}
        out.append(_face_rect(f"{surface}:front:{count}", surface, front_axis, 1, plane, spans))
        count += 1

    for surface, y_c, side, y_min, y_max in holes:
        y0, y1 = y_c - 0.5 * side, y_c + 0.5 * side
        if y0 <= y_min or y1 >= y_max or side >= w_hi - w_lo:
            raise ValueError(f"{surface} does not fit on the assembly front face")
        add(S_ASSEMBLY, (y_min, y0), (w_lo, w_hi))
        add(S_ASSEMBLY, (y0, y1), (w_lo, w_c - 0.5 * side))
        add(surface, (y0, y1), (w_c - 0.5 * side, w_c + 0.5 * side))
        add(S_ASSEMBLY, (y0, y1), (w_c + 0.5 * side, w_hi))
        add(S_ASSEMBLY, (y1, y_max), (w_lo, w_hi))
    return out


def _assembly_patches(pose: Pose) -> tuple[Patch, ...]:
    """Build the outward faces of the imaging assembly split among its nodes.

    Inputs: pose (Pose).
    Outputs: tuple[Patch, ...]; surfaces ``S_ASSEMBLY`` (mount and hood), the two lens
    fronts, the two lens barrels and the two camera bodies.
    Notes: along the optical axis the side faces are cut into a front band (lens barrels,
    ``ASM_LENS_AXIS_FRACTION``), a middle band (camera bodies,
    ``ASM_CAMERA_AXIS_FRACTION``) and a rear band (mount). The -y side face and the -y
    part of the faces normal to the third axis are visible, the +y ones SWIR. With the
    ASSUMED box this gives lens barrels 0.016 m^2, cameras 0.010 m^2, lens fronts
    0.0017 m^2 and mount plus hood 0.027 m^2 of the 0.0548 m^2 box.
    """
    center, size, fa = assembly_box(pose)
    lo = center - 0.5 * size  # np.ndarray[float64, (3,)]
    hi = center + 0.5 * size  # np.ndarray[float64, (3,)]
    w_axis = 2 if fa == 0 else 0
    y_split = float(lo[1] + ASM_VIS_Y_FRACTION * size[1])
    l_lens = ASM_LENS_AXIS_FRACTION * float(size[fa])
    l_cam = ASM_CAMERA_AXIS_FRACTION * float(size[fa])
    top = float(hi[fa])
    bands = (
        ((float(lo[fa]), top - l_lens - l_cam), S_ASSEMBLY, S_ASSEMBLY),
        ((top - l_lens - l_cam, top - l_lens), S_VIS_CAM, S_SWIR_CAM),
        ((top - l_lens, top), S_VIS_BARREL, S_SWIR_BARREL),
    )
    y_halves = ((float(lo[1]), y_split), (y_split, float(hi[1])))
    patches: list[Patch] = _front_face_patches(lo, hi, center, fa, w_axis)
    for axis in range(3):
        for sign in (-1, 1):
            plane = float(hi[axis] if sign > 0 else lo[axis])
            tag = f"{'+' if sign > 0 else '-'}{'xyz'[axis]}"
            full = {k: (float(lo[k]), float(hi[k])) for k in range(3)}
            if axis == fa:
                if sign < 0:
                    patches.append(
                        _face_rect(f"assembly:{tag}", S_ASSEMBLY, axis, sign, plane, full)
                    )
                continue
            for k, (ax_span, s_vis, s_swir) in enumerate(bands):
                if axis == 1:
                    surf = s_vis if sign < 0 else s_swir
                    spans = dict(full)
                    spans[fa] = ax_span
                    patches.append(_face_rect(f"{surf}:{tag}:{k}", surf, axis, sign, plane, spans))
                    continue
                for side, half, surf in zip("vs", y_halves, (s_vis, s_swir), strict=True):
                    spans = dict(full)
                    spans[fa] = ax_span
                    spans[1] = half
                    name = f"{surf}:{tag}:{k}:{side}"
                    patches.append(_face_rect(name, surf, axis, sign, plane, spans))
    return tuple(patches)


def cover_rect_m() -> tuple[float, float, float, float]:
    """Return the extent of the lens cover in the +x face plane.

    Outputs: tuple (y_lo, y_hi, z_lo, z_hi), m.
    Notes: the GIVEN 0.100 m (y) x 0.050 m (z) cover is centred on the stowed lens fronts
    (the assembly box centre) and shifted to stay inside the cavity face. Raises
    ValueError if it would not fully block both stowed lens fronts.
    """
    center = assembly_box(Pose.STOWED)[0]
    y_c, z_c = float(center[1]), float(center[2])
    y_lo = min(max(y_c - 0.5 * COVER_LENGTH_Y_M, -CAV_Y_HALF_M), CAV_Y_HALF_M - COVER_LENGTH_Y_M)
    z_lo = min(max(z_c - 0.5 * COVER_HEIGHT_Z_M, CAV_Z_MIN_M), CAV_Z_MAX_M - COVER_HEIGHT_Z_M)
    rect = (y_lo, y_lo + COVER_LENGTH_Y_M, z_lo, z_lo + COVER_HEIGHT_Z_M)
    for p in _assembly_patches(Pose.STOWED):
        if p.surface not in (S_VIS_FRONT, S_SWIR_FRONT):
            continue
        corners = [p.origin, p.origin + p.edge_u, p.origin + p.edge_v]
        ys = [float(c[1]) for c in corners]
        zs = [float(c[2]) for c in corners]
        if min(ys) < rect[0] or max(ys) > rect[1] or min(zs) < rect[2] or max(zs) > rect[3]:
            raise ValueError("the lens cover does not fully block the stowed lens fronts")
    return rect


def cavity_patches(pose: Pose, lens_cover: bool) -> tuple[Patch, ...]:
    """Build every patch of the cavity enclosure.

    Inputs: pose (Pose); lens_cover (bool), True for the GIVEN lens cover.
    Outputs: tuple[Patch, ...]. Surface names: port_inner, stbd_inner, backstop_inner,
    plate_inner, cover_inner (with the cover), open_z, open_x, and the assembly surfaces
    of ``_assembly_patches``. Every structural normal points into the cavity; opening
    normals point into the cavity too (their emitting side).
    Notes: the +x opening is the +x face less the cover rectangle (``cover_rect_m``):
    strips below and above it over the full width, and the two side strips beside it.
    """
    x0, x1 = CAV_X_MIN_M, CAV_X_MAX_M
    y0, y1 = -CAV_Y_HALF_M, CAV_Y_HALF_M
    z0, z1 = CAV_Z_MIN_M, CAV_Z_MAX_M
    patches: list[Patch] = [
        _rect("port_inner", "port_inner", 1, 1, y0, (z0, z1), (x0, x1)),
        _rect("stbd_inner", "stbd_inner", 1, -1, y1, (z0, z1), (x0, x1)),
        _rect("backstop_inner", "backstop_inner", 0, 1, x0, (y0, y1), (z0, z1)),
        _rect("plate_inner", "plate_inner", 2, 1, z0, (x0, x1), (y0, y1)),
        _rect(OPEN_Z, OPEN_Z, 2, -1, z1, (x0, x1), (y0, y1)),
    ]
    if not lens_cover:
        patches.append(_rect(f"{OPEN_X}:all", OPEN_X, 0, -1, x1, (y0, y1), (z0, z1)))
    else:
        c_y0, c_y1, c_z0, c_z1 = cover_rect_m()
        patches.append(_rect("cover_inner", "cover_inner", 0, -1, x1, (c_y0, c_y1), (c_z0, c_z1)))
        pieces = (
            ("lo", (y0, y1), (z0, c_z0)),
            ("hi", (y0, y1), (c_z1, z1)),
            ("left", (y0, c_y0), (c_z0, c_z1)),
            ("right", (c_y1, y1), (c_z0, c_z1)),
        )
        for tag, ys, zs in pieces:
            if ys[1] - ys[0] > _EDGE_TOL_M and zs[1] - zs[0] > _EDGE_TOL_M:
                patches.append(_rect(f"{OPEN_X}:{tag}", OPEN_X, 0, -1, x1, ys, zs))
    patches.extend(_assembly_patches(pose))
    return tuple(patches)


_VF_PRIMED: dict[tuple[Pose, bool], ViewFactors] = {}


def compute_cavity_view_factors(pose: Pose, lens_cover: bool) -> ViewFactors:
    """Ray-trace the cavity view factors of one geometry, without any cache.

    Inputs: pose (Pose); lens_cover (bool).
    Outputs: ViewFactors, exactly what ``cavity_view_factors`` returns for the same key.
    Notes: used to compute a geometry once in one process and hand it to worker
    processes with ``prime_cavity_view_factors``.
    """
    return view_factors(cavity_patches(pose, lens_cover), VF_N_RAYS, VF_SEED, max_leak=VF_MAX_LEAK)


def prime_cavity_view_factors(pose: Pose, lens_cover: bool, vf: ViewFactors) -> None:
    """Store precomputed cavity view factors for one geometry key in this process.

    Inputs: pose (Pose); lens_cover (bool); vf (ViewFactors), from
    ``compute_cavity_view_factors`` with the same key.
    Outputs: None.
    Notes: the only module state that can be written from outside. ``cavity_view_factors``
    returns a primed value instead of tracing rays; the result is identical because the
    ray casting is seeded. Intended for process-pool initializers.
    """
    _VF_PRIMED[(pose, lens_cover)] = vf


@functools.lru_cache(maxsize=32)
def cavity_view_factors(pose: Pose, lens_cover: bool) -> ViewFactors:
    """Return the cavity view factors, cached in memory per geometry key.

    Inputs: pose (Pose); lens_cover (bool).
    Outputs: ViewFactors (``VF_N_RAYS`` rays per surface, seed ``VF_SEED``, leak at most
    ``VF_MAX_LEAK``, else ValueError).
    Notes: the cache key is the pose and whether the cover is fitted; every other
    dimension is a module constant. A value stored by ``prime_cavity_view_factors`` is used first.
    Callers must not modify the returned arrays.
    """
    primed = _VF_PRIMED.get((pose, lens_cover))
    if primed is not None:
        return primed
    return view_factors(cavity_patches(pose, lens_cover), VF_N_RAYS, VF_SEED, max_leak=VF_MAX_LEAK)


def _resolve(name: str, cfg: DesignConfig, corner: Corner) -> Optical:
    """Resolve a finish name at the design state and corner.

    Inputs: name (str); cfg (DesignConfig); corner (Corner). Outputs: Optical.
    """
    return optical(get_finish(name), cfg.finish_state, corner)


def _cavity_surfaces(
    vf: ViewFactors, cfg: DesignConfig, corner: Corner
) -> tuple[CavitySurface, ...]:
    """Assign a node and optical properties to every cavity surface.

    Inputs: vf (ViewFactors); cfg (DesignConfig); corner (Corner).
    Outputs: tuple[CavitySurface, ...] in ``vf.names`` order.
    """
    cav = _resolve(cfg.cavity_finish, cfg, corner)
    asm = _resolve(cfg.assembly_finish, cfg, corner)
    black = Optical(1.0, 1.0)
    table: dict[str, tuple[str, Optical]] = {
        "port_inner": (N_KICK_PORT_R, cav),
        "stbd_inner": (N_KICK_STBD, cav),
        "backstop_inner": (N_BACKSTOP, cav),
        "plate_inner": (N_PLATE, cav),
        "cover_inner": (N_COVER, cav),
        OPEN_Z: (OPEN_Z, black),
        OPEN_X: (OPEN_X, black),
        S_ASSEMBLY: (N_MOUNT, asm),
        S_VIS_FRONT: (N_VIS_FRONT, asm),
        S_SWIR_FRONT: (N_SWIR_LENS, asm),
        S_VIS_BARREL: (N_VIS_BARREL, asm),
        S_SWIR_BARREL: (N_SWIR_LENS, asm),
        S_VIS_CAM: (N_VIS_CAM, asm),
        S_SWIR_CAM: (N_SWIR_CAM, asm),
    }
    out: list[CavitySurface] = []
    for name, area in zip(vf.names, vf.areas_m2, strict=True):
        node, opt = table[name]
        out.append(CavitySurface(name, node, float(area), opt))
    return tuple(out)


def _node_fractions(
    surfaces: tuple[CavitySurface, ...], fractions: FloatArray
) -> tuple[tuple[tuple[str, float], ...], float]:
    """Sum per-surface absorbed fractions into per-node fractions.

    Inputs: surfaces (tuple[CavitySurface, ...]); fractions (FloatArray (S,)).
    Outputs: tuple (per-node fractions sorted by node name, escape fraction).
    """
    acc: dict[str, float] = {}
    escape = 0.0
    for surf, frac in zip(surfaces, fractions, strict=True):
        if surf.node in (OPEN_Z, OPEN_X):
            escape += float(frac)
        else:
            acc[surf.node] = acc.get(surf.node, 0.0) + float(frac)
    return tuple(sorted(acc.items())), escape


def _openings(vf: ViewFactors, surfaces: tuple[CavitySurface, ...]) -> tuple[Opening, ...]:
    """Build the opening descriptions with solar and infrared absorbed fractions.

    Inputs: vf (ViewFactors); surfaces (tuple[CavitySurface, ...]).
    Outputs: tuple[Opening, ...], +z first.
    """
    alpha = np.array([s.optical.absorptance for s in surfaces])  # np.ndarray[float64, (S,)]
    eps = np.array([s.optical.emittance for s in surfaces])  # np.ndarray[float64, (S,)]
    normals = {
        OPEN_Z: np.array([0.0, 0.0, 1.0]),
        OPEN_X: np.array([1.0, 0.0, 0.0]),
    }
    out: list[Opening] = []
    for surf in surfaces:
        if surf.node not in normals:
            continue
        sol, sol_esc = _node_fractions(surfaces, absorbed_fractions(vf, alpha, surf.name))
        ir, ir_esc = _node_fractions(surfaces, absorbed_fractions(vf, eps, surf.name))
        out.append(Opening(surf.name, surf.area_m2, normals[surf.node], sol, ir, sol_esc, ir_esc))
    out.sort(key=lambda o: 0 if o.name == OPEN_Z else 1)
    return tuple(out)


def _exterior(cfg: DesignConfig, corner: Corner) -> tuple[ExteriorSurface, ...]:
    """Build the exterior faces.

    Inputs: cfg (DesignConfig); corner (Corner).
    Outputs: tuple[ExteriorSurface, ...]: port_outer, jetson_outer, stbd_outer,
    motor_outer, backstop_outer, the seven edge faces (port_edge_z, stbd_edge_z,
    backstop_edge_z, port_edge_xp, stbd_edge_xp, port_edge_xm, stbd_edge_xm),
    cover_outer (with the lens cover), plate_exposed (if its area is above 0).
    Notes: kickplate outer faces exclude the Jetson and motor footprints; together with
    the backstop they give the owner radiating area 0.06485 m^2 (edges excluded). The
    cover outer face has the GIVEN 0.005 m^2 of its cavity face (its edges are
    neglected).
    """
    port = _resolve(cfg.port_kickplate_finish, cfg, corner)
    stbd = _resolve(cfg.starboard_kickplate_finish, cfg, corner)
    edge = _resolve(cfg.edge_finish, cfg, corner)
    ny = np.array([0.0, 1.0, 0.0])  # np.ndarray[float64, (3,)]
    nx = np.array([1.0, 0.0, 0.0])  # np.ndarray[float64, (3,)]
    nz = np.array([0.0, 0.0, 1.0])  # np.ndarray[float64, (3,)]
    out = [
        ExteriorSurface("port_outer", N_KICK_PORT_R, KICK_AREA_M2 - JETSON_FOOT_M2, -ny, port),
        ExteriorSurface(
            "jetson_outer",
            N_JETSON,
            JETSON_FOOT_M2,
            -ny,
            _resolve(cfg.jetson_outer_finish, cfg, corner),
        ),
        ExteriorSurface("stbd_outer", N_KICK_STBD, KICK_AREA_M2 - MOTOR_FOOT_M2, ny, stbd),
        ExteriorSurface(
            "motor_outer",
            N_STATOR,
            MOTOR_FOOT_M2,
            ny,
            _resolve(cfg.motor_outer_finish, cfg, corner),
        ),
        ExteriorSurface(
            "backstop_outer",
            N_BACKSTOP,
            BACKSTOP_AREA_M2,
            -nx,
            _resolve(cfg.backstop_finish, cfg, corner),
        ),
        ExteriorSurface("port_edge_z", N_KICK_PORT_R, KICK_EDGE_TOP_M2, nz, edge),
        ExteriorSurface("stbd_edge_z", N_KICK_STBD, KICK_EDGE_TOP_M2, nz, edge),
        ExteriorSurface("backstop_edge_z", N_BACKSTOP, BACKSTOP_EDGE_TOP_M2, nz, edge),
        ExteriorSurface("port_edge_xp", N_KICK_PORT_R, KICK_EDGE_END_M2, nx, edge),
        ExteriorSurface("stbd_edge_xp", N_KICK_STBD, KICK_EDGE_END_M2, nx, edge),
        ExteriorSurface("port_edge_xm", N_KICK_PORT_R, KICK_EDGE_END_M2, -nx, edge),
        ExteriorSurface("stbd_edge_xm", N_KICK_STBD, KICK_EDGE_END_M2, -nx, edge),
    ]
    cover_area = COVER_AREA_M2 if cfg.lens_cover else 0.0
    if cover_area > 0.0:
        out.append(
            ExteriorSurface(
                "cover_outer", N_COVER, cover_area, nx, _resolve(cfg.cover_finish, cfg, corner)
            )
        )
    if cfg.plate_exposed_area_m2 > 0.0:
        out.append(
            ExteriorSurface(
                "plate_exposed",
                N_PLATE,
                cfg.plate_exposed_area_m2,
                nz,
                _resolve(cfg.plate_finish, cfg, corner),
            )
        )
    return tuple(out)


def owner_radiating_area_m2(model: PayloadModel) -> float:
    """Return the owner-defined radiating area of a model.

    Inputs: model (PayloadModel).
    Outputs: float, m^2: kickplate outer faces less the footprints plus the backstop.
    """
    names = ("port_outer", "stbd_outer", "backstop_outer")
    return sum(s.area_m2 for s in model.exterior if s.name in names)


def build_payload(cfg: DesignConfig, corner: Corner) -> PayloadModel:
    """Build the internal payload network for one design and one corner.

    Inputs: cfg (DesignConfig); corner (Corner).
    Outputs: PayloadModel.
    Notes: raises ValueError for a negative exposed
    plate area or a non-positive strap override. View factors come from the in-memory
    cache. Cavity link names carry the ``cav:`` prefix.
    """
    if cfg.plate_exposed_area_m2 < 0.0:
        raise ValueError("plate_exposed_area_m2 must not be negative")
    for g in (cfg.camera_strap_g_w_per_k, cfg.jetson_strap_g_w_per_k):
        if g is not None and not g > 0.0:
            raise ValueError("strap overrides must be positive")
    caps = node_capacitances()
    nodes = tuple(Node(name, c, False, DEFAULT_INITIAL_K) for name, c in caps.items())
    table = conductor_table(cfg)
    fixed = tuple(Conductor(s.name, s.node_a, s.node_b, s.value(corner), None) for s in table)
    conductors = fixed + _switched_conductors(cfg, corner)
    vf = cavity_view_factors(cfg.pose, cfg.lens_cover)
    surfaces = _cavity_surfaces(vf, cfg, corner)
    eps = np.array([s.optical.emittance for s in surfaces])  # np.ndarray[float64, (S,)]
    links = tuple(
        replace(link, name=CAVITY_LINK_PREFIX + link.name.split(":", 1)[1])
        for link in radiation_links(vf, eps, [s.node for s in surfaces])
    )
    return PayloadModel(
        nodes=nodes,
        conductors=conductors,
        conductor_bands=tuple((s.name, s.band()) for s in table),
        cavity_links=links,
        exterior=_exterior(cfg, corner),
        openings=_openings(vf, surfaces),
        cavity_surfaces=surfaces,
        cavity_vf=vf,
        source_nodes=MappingProxyType(
            {
                "jetson": N_JETSON,
                "vis_camera": N_VIS_CAM,
                "swir_camera": N_SWIR_CAM,
                "motor": N_STATOR,
                "eps": N_EPS,
            }
        ),
        plate_area_m2=PAYLOAD_FOOTPRINT_M2 + cfg.plate_exposed_area_m2,
    )


def power_by_node(model: PayloadModel, power: PowerState) -> Mapping[str, float]:
    """Map a power state onto the source nodes.

    Inputs: model (PayloadModel); power (PowerState).
    Outputs: Mapping[str, float], W per node.
    """
    src = model.source_nodes
    pairs = (
        (src["jetson"], power.jetson_w),
        (src["vis_camera"], power.vis_camera_w),
        (src["swir_camera"], power.swir_camera_w),
        (src["motor"], power.motor_w),
        (src["eps"], power.eps_w),
    )
    acc: dict[str, float] = {}
    for node, w in pairs:
        acc[node] = acc.get(node, 0.0) + w
    return acc
