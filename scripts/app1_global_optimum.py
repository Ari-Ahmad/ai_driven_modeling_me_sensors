#!/usr/bin/env python3
"""Application I -- global LOD optimum.

Thin CLI wrapper around :mod:`me_sensor.applications.global_opt`.
Flags are inherited from ``me_sensor.lod.plot.parse_args`` -- run with
``--help`` for the full list.
"""

from me_sensor.applications.global_opt import main

if __name__ == "__main__":
    main()
