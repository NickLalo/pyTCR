import numpy as np
import xarray as xr

from tcr.iodata import load_best_tracks_obs


def test_observed_track_wind_units(tmp_path):
    """A 100 kt best-track wind retains its magnitude when returned in m/s."""
    data = xr.Dataset(
        {
            "name": ("storm", ["EXAMPLE"]),
            "season": ("storm", [2017]),
            "basin": (("storm", "fix"), [["NA"]]),
            "lat": (("storm", "fix"), [[28.0]]),
            "lon": (("storm", "fix"), [[-96.0]]),
            "time": (("storm", "fix"), [[np.datetime64("2017-08-26")]]),
            "usa_wind": (("storm", "fix"), [[100.0]]),
            "storm_speed": (("storm", "fix"), [[10.0]]),
        }
    )
    track = tmp_path / "best_track.nc"
    data.to_netcdf(track)
    *_, wind_mps, speed_mps = load_best_tracks_obs(track, 2017, 2017)
    np.testing.assert_allclose(wind_mps, [[51.4444]], atol=1e-4)
    np.testing.assert_allclose(speed_mps, [[5.14444]], atol=1e-5)
