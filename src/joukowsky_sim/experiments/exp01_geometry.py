"""Experiment 1: baseline circle and mapped-airfoil geometry."""

import numpy as np
import pandas as pd

from .common import geometry
from ..utils import ModelConfig


def run() -> pd.DataFrame:
    config = ModelConfig()
    shape = geometry(config)
    return pd.DataFrame(
        {
            "theta_index": np.arange(len(shape.zeta)),
            "zeta_x": shape.zeta.real,
            "zeta_y": shape.zeta.imag,
            "x": shape.x,
            "y": shape.y,
            "x_over_chord": (shape.x - shape.leading_edge.real) / shape.chord,
            "chord": shape.chord,
            "max_thickness": shape.max_thickness,
            "thickness_ratio": shape.thickness_ratio,
            "max_camber": shape.max_camber,
            "camber_ratio": shape.camber_ratio,
        }
    )

