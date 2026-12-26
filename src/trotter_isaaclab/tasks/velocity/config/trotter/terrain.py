# SPDX-License-Identifier: BSD-3-Clause

"""Rough terrain scaled for Trotter.

Isaac Lab's stock rough terrain is sized for a ~50 kg quadruped (steps up to 23 cm), far too tall for Trotter.

The terrain curriculum scales stairs, boxes and slopes from the low to the high end of their range. The random
bumps have the same height at every level.
"""

import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg

# Flat area at the center of each patch, where the robots spawn.
PLATFORM_WIDTH = 1.0
# Height-field terrains have their own default scales; None makes them use the generator's.
INHERIT_SCALES = {"horizontal_scale": None, "vertical_scale": None}

TROTTER_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    # The curriculum promotes a robot after it walks half a patch: 2 m here.
    size=(4.0, 4.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,  # spacing of the bump heights
    vertical_scale=0.001,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.4, noise_range=(0.003, 0.015), noise_step=0.003, border_width=0.25, **INHERIT_SCALES
        ),
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.01, 0.04),
            step_width=0.25,
            platform_width=PLATFORM_WIDTH,
            border_width=0.25,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.01, 0.04),
            step_width=0.25,
            platform_width=PLATFORM_WIDTH,
            border_width=0.25,
            holes=False,
        ),
        # Each box is raised or lowered by up to this height, so neighbors differ by up to twice it: 1 to 3 cm.
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.1,
            grid_width=0.15,
            grid_height_range=(0.005, 0.015),
            platform_width=PLATFORM_WIDTH,
        ),
        # slope is rise/run: 0.14 is about 8 degrees
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.1,
            slope_range=(0.0, 0.14),
            platform_width=PLATFORM_WIDTH,
            border_width=0.25,
            **INHERIT_SCALES,
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.1,
            slope_range=(0.0, 0.14),
            platform_width=PLATFORM_WIDTH,
            border_width=0.25,
            **INHERIT_SCALES,
        ),
    },
)
"""Rough terrain for Trotter: bumps, small stairs and boxes, gentle slopes and some flat ground."""
