from types import SimpleNamespace
import shutil

import numpy as np
import pytest

from radprocess.pipeline.Pipeline import Pipeline
from radprocess.radmc3d import prepare
from radprocess import ramses


def _opacity(path, contents="1\n2\n0.1 1\n1000 2\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents)
    return path


def _density(path, species):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"1\n1\n{species}\n" + "1\n" * species)


def test_existing_opacities_preserve_order_and_prepare_full_cloud(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "derive_stars_properties", lambda *args, **kwargs: ([], 0))
    sources = [_opacity(tmp_path / "inputs" / "dustkappa_z.inp"),
               _opacity(tmp_path / "inputs" / "dustkappa_a.inp")]
    model = tmp_path / "radmc3d"
    _density(model / "dust_density.inp", 2)
    pipe = Pipeline()
    pipe.configparams.dir.pipeline_output = str(tmp_path)

    pipe.prepare_radmc3d_inputs(dustkappa_files=sources, n_wavelengths=3)

    assert (model / "dustopac.inp").read_text().split() == ["2", "2", "-", "1", "0", "z", "-", "1", "0", "a"]
    assert (model / sources[0].name).read_text() == sources[0].read_text()
    assert (model / sources[1].name).read_text() == sources[1].read_text()
    assert (model / "wavelength_micron.inp").is_file()
    assert (model / "radmc3d.inp").is_file()
    assert not (tmp_path / "polaris").exists()
    pipe.prepare_radmc3d_inputs(dustkappa_files=[model / p.name for p in sources])


def test_existing_opacities_distributed_to_subboxes(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "derive_stars_properties", lambda *args, **kwargs: ([], 0))
    sinks = SimpleNamespace(
        columns=["M[Msol]", "acc_rate[Msol/y]", "acc_lum[Lsol]", "int_lum[Lsol]", "Teff[K]"],
        data=np.array([[1, 0, 1, 1, 4000]]),
    )
    monkeypatch.setattr(ramses.read, "sink_info", lambda *args: sinks)
    model = tmp_path / "radmc3d"
    sink = model / "subboxes" / "sink_0001"
    _density(sink / "dust_density.inp", 1)
    (sink / "sink_offset.txt").write_text("1 2 3\n")
    (sink / "requested_hw_au.txt").write_text("50\n")
    (model / "subboxes" / "sink_catalog.csv").write_text("folder,row_idx\nsink_0001,0\n")
    source = _opacity(tmp_path / "inputs" / "dustkappa_custom.inp")
    pipe = Pipeline()
    pipe.configparams.dir.pipeline_output = str(tmp_path)

    pipe.prepare_radmc3d_inputs(dustkappa_files=source, subbox=True, n_wavelengths=3)

    assert (sink / source.name).read_text() == source.read_text()
    assert "custom" in (sink / "dustopac.inp").read_text()
    assert (sink / "wavelength_micron.inp").is_file()
    assert (sink / "stars.inp").is_file()
    assert "subbox_x0" in (sink / "radmc3d.inp").read_text()
    assert not (tmp_path / "polaris").exists()


def test_direct_input_rejects_bad_species_and_conflicting_files(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "derive_stars_properties", lambda *args, **kwargs: ([], 0))
    source = _opacity(tmp_path / "inputs" / "dustkappa_a.inp")
    model = tmp_path / "radmc3d"
    _density(model / "dust_density.inp", 2)
    pipe = Pipeline()
    pipe.configparams.dir.pipeline_output = str(tmp_path)
    with pytest.raises(ValueError, match="2 dust species"):
        pipe.prepare_radmc3d_inputs(dustkappa_files=source)
    assert not (model / source.name).exists()
    _density(model / "dust_density.inp", 1)
    with pytest.raises(ValueError, match="either"):
        pipe.prepare_radmc3d_inputs(dustkappa_files=source, polaris_data_dir="data")
    with pytest.raises(ValueError, match="Expected 2"):
        pipe.prepare_radmc3d_inputs(dustkappa_files=source, n_dust=2)
    with pytest.raises(ValueError, match="dustkappa_<species>"):
        pipe.prepare_radmc3d_inputs(dustkappa_files=_opacity(tmp_path / "inputs" / "bad.inp"))
    with pytest.raises(FileNotFoundError):
        pipe.prepare_radmc3d_inputs(dustkappa_files=tmp_path / "dustkappa_missing.inp")
    _opacity(model / source.name, "different")
    with pytest.raises(FileExistsError, match="Different opacity file"):
        pipe.prepare_radmc3d_inputs(dustkappa_files=source)
    assert (model / source.name).read_text() == "different"


def test_polaris_preparation_still_converts_opacities(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "derive_stars_properties", lambda *args, **kwargs: ([], 0))
    data = tmp_path / "polaris" / "data"
    _opacity(data / "dust_mixture_001.dat", "1e-6 0 1 1 2 2\n2e-6 0 3 3 4 4\n")
    pipe = Pipeline()
    pipe.configparams.dir.pipeline_output = str(tmp_path)
    pipe.prepare_radmc3d_inputs()
    model = tmp_path / "radmc3d"
    assert (model / "dustkappa_dust_mixture_001.inp").exists()
    assert "dust_mixture_001" in (model / "dustopac.inp").read_text()


def test_direct_opacity_rejects_mismatched_subbox_before_copying(tmp_path):
    source = _opacity(tmp_path / "inputs" / "dustkappa_custom.inp")
    sink = tmp_path / "radmc3d" / "subboxes" / "sink_0001"
    _density(sink / "dust_density.inp", 2)
    pipe = Pipeline()
    pipe.configparams.dir.pipeline_output = str(tmp_path)
    with pytest.raises(ValueError, match="2 dust species"):
        pipe.prepare_radmc3d_inputs(dustkappa_files=source, subbox=True)
    assert not (tmp_path / "radmc3d" / source.name).exists()


def test_direct_opacity_with_radmc3d(tmp_path, monkeypatch):
    binary = shutil.which("radmc3d")
    if binary is None:
        pytest.skip("RADMC-3D executable not available")
    from radprocess.radmc3d.imaging import render_images
    from radprocess.radmc3d.run import mctherm

    star = {"pos_m": [0, 0, 0], "radius_rsun": 1, "mass_msun": 1, "temperature_k": 5000}
    monkeypatch.setattr(prepare, "derive_stars_properties", lambda *args, **kwargs: ([star], 0))
    model = tmp_path / "radmc3d"
    _density(model / "dust_density.inp", 1)
    (model / "dust_density.inp").write_text("1\n1\n1\n1e-18\n")
    (model / "amr_grid.inp").write_text(
        "1\n0\n0\n0\n1 1 1\n1 1 1\n-1e13 1e13\n-1e13 1e13\n-1e13 1e13\n"
    )
    source = _opacity(tmp_path / "inputs" / "dustkappa_model.inp",
                      "1\n3\n0.1 1\n10 1\n1000 1\n")
    pipe = Pipeline()
    pipe.configparams.dir.pipeline_output = str(tmp_path)
    pipe.prepare_radmc3d_inputs(
        dustkappa_files=source, wave_min=0.1, wave_max=1000, n_wavelengths=10,
        nphot=100, setthreads=1, scattering_mode=0, scattering_mode_max=0,
        modified_random_walk=0,
    )
    assert mctherm(model, radmc3d_binary=binary).is_file()
    result = render_images(
        model, model / "images", npix=4, wavelengths_mm=[0.1],
        views=["xy"], radmc3d_binary=binary,
    )
    assert (result["xy"] / "image.out").is_file()
