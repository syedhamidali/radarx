"""NEXRAD missing-code and per-sweep metadata regressions without network."""

import numpy as np
import pytest
import xarray as xr
from mldata import nexrad


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nexrad_legacy_codes_not_physical_floor(dtype):
    zdr = xr.DataArray(
        np.array([-8, -7.9375, -7.875, np.nan], dtype=dtype), dims="range"
    )
    rho = xr.DataArray(
        np.array([60.5, 61.5, 62.5, np.nan], dtype=dtype) / 300.0, dims="range"
    )
    zdr.encoding = {"scale_factor": 1 / 16, "add_offset": -8, "dtype": "uint8"}
    rho.encoding = {"scale_factor": 1 / 300, "add_offset": 60.5 / 300, "dtype": "uint8"}
    ds = xr.Dataset({"ZDR": zdr, "RHOHV": rho, "CFP": ("range", [0, 1, 2, 8])})
    result = nexrad._mask_decoded_nexrad(ds.copy())
    for name in ("ZDR", "RHOHV"):
        expected = ds[name].where(
            xr.DataArray([False, False, True, False], dims="range")
        )
        xr.testing.assert_identical(result[name], expected)
    xr.testing.assert_identical(result.CFP, ds.CFP)


def test_unrecoverable_encoding_falls_back_to_existing_mask():
    ds = xr.Dataset({"RHOHV": ("range", np.array([0.20, 0.22], dtype="f4"))})
    ds.RHOHV.encoding = {"scale_factor": 1, "add_offset": 2**25, "dtype": "uint8"}
    actual = nexrad._mask_decoded_nexrad(ds.copy())
    xr.testing.assert_identical(actual, nexrad.mask_nodata(ds.copy()))


@pytest.mark.parametrize("native_nyquist", [np.nan, 25.37])
def test_native_decode_preserves_values_and_scalar_coordinate(
    monkeypatch, native_nyquist
):
    import xradar as xd

    ds = xr.Dataset(
        {
            "RHOHV": ("range", [np.nan, 62.5 / 300]),
            "nyquist_velocity": xr.Variable(
                (), native_nyquist, attrs={"units": "m s-1"}
            ),
        }
    )
    ds.RHOHV.encoding = {"_FillValue": 0}

    def fake_open(path, sweep):
        assert sweep == [1]
        return xr.DataTree.from_dict({"/sweep_9": ds})

    monkeypatch.setattr(
        nexrad, "sweep_headers", lambda path: [(0.51, 8.32), (0.40, 33.21)]
    )
    monkeypatch.setattr(xd.io, "open_nexradlevel2_datatree", fake_open)
    with nexrad.read_volume("unused", max_elevation=0.20) as tree:
        actual = tree["sweep_9"].to_dataset()
        expected = ds.set_coords("nyquist_velocity")
        xr.testing.assert_identical(actual, expected)


def test_16bit_zdr_preserves_valid_lowest_codes():
    # A 16-bit NEXRAD differential-reflectivity encoding (offset 418, scale 32).
    raw = np.asarray([0, 1, 2, 3], dtype=np.uint16)
    zdr = xr.DataArray((raw.astype("float64") - 418) / 32, dims="range")
    zdr.encoding = {"dtype": "uint16", "scale_factor": 1 / 32, "add_offset": -418 / 32}
    ds = xr.Dataset({"ZDR": zdr})
    expected = xr.DataArray([np.nan, np.nan, -13, -12.96875], dims="range", name="ZDR")
    xr.testing.assert_identical(nexrad._mask_decoded_nexrad(ds).ZDR, expected)
