from src.envs.reacher import Reacher
from src.envs.walker2d import Walker2d

ENVS = {"reacher": Reacher, "walker2d": Walker2d}


def make(name: str, **kwargs):
    return ENVS[name](**kwargs)
