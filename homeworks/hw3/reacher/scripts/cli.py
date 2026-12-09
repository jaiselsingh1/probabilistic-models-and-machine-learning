"""Shared command-line conventions for the experiment scripts."""

import sys
from typing import Never

import tyro

from src.envs import ENVS

EnvironmentArg = tyro.conf.Positional[tyro.extras.literal_type_from_choices(ENVS)]
CLI_MARKERS = (tyro.conf.DisallowNone, tyro.conf.FlagCreatePairsOff)


def usage_error(program: str, message: str) -> Never:
    print(f"{program}: error: {message}", file=sys.stderr)
    raise SystemExit(2)
