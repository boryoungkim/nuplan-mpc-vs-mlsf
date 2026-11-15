"""Import shims for aumovio/pred2plan @ 2779f47 (no file in third_party/ is edited).

Why: the official commit imports modules that are not in the repository, so
`simulation.modular_planner` (the nuPlan planner class) cannot be imported as published:
    predictor/models/autobot/__init__.py      -> .autobotJoint            (file missing)
    predictor/models/__init__.py              -> .wayformer.wayformer     (file missing)
                                              -> .smart.smart             (package missing)
    predictor/datasets/__init__.py            -> .query_centric.smart_dataset (file missing)
    predictor/datasets/{data_utils,wosac_transform_dataset}.py -> waymo_open_dataset
        (no wheel for this Python; only needed for Waymo data conversion)
    predictor/models/ep/...                   -> torch_scatter / torch_cluster (compiled PyG
        extensions, no wheel for torch 2.14; EP-Diffuser predictor only)
    predictor/models/ep/ep_diffuser.py        -> predictor.utils.utils.wosac_utils,
                                                 predictor.models.smart.metrics (both missing)
The constant-velocity path (`predictor/model=constvel`, dataset AutoBotEgoDataset, model ConstVel)
uses none of them. Each stub raises if it is ever instantiated or used, so a silent substitution
is impossible.

Call install() before importing anything from pred2plan.
"""
import importlib.machinery
import sys
import types

P2P_COMMIT = "2779f47ba3c4ce26aed1ce5efb1649aea0d78ee6"


class _Missing:
    _name = "missing"

    def __init__(self, *a, **k):
        raise NotImplementedError(f"{self._name} is not in pred2plan@{P2P_COMMIT[:7]}; stubbed by envctl.p2p_shims")


def _cls(name):
    return type(name, (_Missing,), {"_name": name})


class _AnyAttr(types.ModuleType):
    """Module whose every attribute is a stub class (for waymo protobuf imports)."""

    def __getattr__(self, item):
        if item.startswith("__"):
            raise AttributeError(item)
        return _cls(f"{self.__name__}.{item}")


def _put(name, module=None, **attrs):
    m = module or types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    m.__shimmed__ = True
    m.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    sys.modules[name] = m
    return m


STUBBED = [
    "predictor.models.autobot.autobotJoint",
    "predictor.models.wayformer.wayformer",
    "predictor.models.smart", "predictor.models.smart.smart",
    "predictor.datasets.query_centric.smart_dataset",
    "waymo_open_dataset", "waymo_open_dataset.protos",
    "waymo_open_dataset.protos.scenario_pb2", "waymo_open_dataset.protos.map_pb2",
    "waymo_open_dataset.protos.sim_agents_submission_pb2",
    "torch_scatter", "torch_cluster",
    "predictor.models.ep.ep_diffuser",
]


def install():
    _put("predictor.models.autobot.autobotJoint", AutoBotJoint=_cls("AutoBotJoint"))
    _put("predictor.models.wayformer.wayformer", Wayformer=_cls("Wayformer"))
    pkg = _put("predictor.models.smart")
    pkg.__path__ = []
    _put("predictor.models.smart.smart", SMART=_cls("SMART"))
    _put("predictor.datasets.query_centric.smart_dataset", SmartDataset=_cls("SmartDataset"))
    # EP-Diffuser imports predictor.utils.utils.wosac_utils and predictor.models.smart.metrics (both missing)
    _put("predictor.models.ep.ep_diffuser", EPDiffuser=_cls("EPDiffuser"))
    w = _put("waymo_open_dataset")
    w.__path__ = []
    p = _put("waymo_open_dataset.protos")
    p.__path__ = []
    for sub in ["scenario_pb2", "map_pb2", "sim_agents_submission_pb2"]:
        m = _put(f"waymo_open_dataset.protos.{sub}", _AnyAttr(f"waymo_open_dataset.protos.{sub}"))
        setattr(p, sub, m)
    # compiled PyG extensions (no wheel for torch 2.14); imported by the EP-Diffuser predictor only
    for name in ["torch_scatter", "torch_cluster"]:
        if name not in sys.modules:
            _put(name, _AnyAttr(name))
    return STUBBED
