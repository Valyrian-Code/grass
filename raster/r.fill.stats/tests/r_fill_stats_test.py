# SPDX-License-Identifier: GPL-2.0-or-later
import os
import pathlib

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

DATA = pathlib.Path(__file__).parent / "data"
INPUT = DATA / "input_ascii.txt"
REFERENCE = {
    mode: DATA / f"output_{mode}.txt" for mode in ("wmean", "mean", "median", "mode")
}


@pytest.fixture
def session(tmp_path):
    """A GRASS session with the input raster used by all modes."""
    project = tmp_path / "r_fill_stats_project"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        tools = Tools(session=session)
        tools.r_in_ascii(input=str(INPUT), output="ascii", type="CELL")
        tools.g_region(raster="ascii")
        yield session


@pytest.mark.parametrize("mode", ["wmean", "mean", "median", "mode"])
def test_matches_reference(session, mode):
    """Each mode fills the gaps the way its reference raster does."""
    tools = Tools(session=session)

    actual = tools.r_fill_stats(
        input="ascii", output=np.array, distance=1, mode=mode, power=2, cells=2
    )
    reference = tools.r_in_ascii(
        input=str(REFERENCE[mode]), output=np.array, type="DCELL"
    )

    assert np.allclose(actual, reference, rtol=0, atol=1e-6, equal_nan=True)


def test_uncertainty_matches_cells(session):
    """Uncertainty is 0 for kept cells, 0 to 1 for filled ones, null elsewhere"""
    tools = Tools(session=session)

    tools.r_fill_stats(
        input="ascii",
        output="filled",
        uncertainty="uncertainty",
        flags="k",
        distance=1,
        mode="wmean",
        power=2,
        cells=2,
    )
    input_values = garray.array("ascii", null=np.nan, dtype=np.float64, env=session.env)
    filled = garray.array("filled", null=np.nan, env=session.env)
    uncertainty = garray.array("uncertainty", null=np.nan, env=session.env)

    kept = ~np.isnan(input_values)
    gaps_filled = np.isnan(input_values) & ~np.isnan(filled)
    assert gaps_filled.any()
    assert np.all(uncertainty[kept] == 0)
    assert np.all((uncertainty[gaps_filled] >= 0) & (uncertainty[gaps_filled] <= 1))
    assert np.array_equal(np.isnan(uncertainty), np.isnan(filled))
