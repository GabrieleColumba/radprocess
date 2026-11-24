import io
import subprocess
import sys

import numpy as np
import pytest

from radprocess.constants.constants import au2cm, au2m
from radprocess.pipeline.Pipeline import Pipeline
from radprocess.polaris.view_geometry import STANDARD_VIEW_AXES, resolve_view_geometry
from radprocess.radmc3d.imaging import _camera_angles, image_to_fits


def _model(path):
    path.mkdir(parents=True)
    for name in ("amr_grid.inp", "dust_density.inp", "dustopac.inp",
                 "radmc3d.inp", "wavelength_micron.inp", "dustkappa_test.inp",
                 "dust_temperature.bdat"):
        (path / name).write_text("input")


class _FakeProcess:
    def __init__(self, output="done\n", returncode=0):
        self.stdout = io.StringIO(output)
        self.returncode = returncode

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stdout.close()

    def wait(self):
        return self.returncode


@pytest.mark.parametrize("spec", [
    *STANDARD_VIEW_AXES.values(),
    {"right": [0, 1, 0], "up": [-1, 0, 0]},
    {"right": [1, 1, 0], "up": [-1, 1, 2]},
])
def test_camera_angles_reproduce_view_frame(spec):
    geometry = resolve_view_geometry("view", spec)
    incl, phi, posang = np.radians(_camera_angles(geometry))
    rz_phi = np.array([[np.cos(phi), np.sin(phi), 0],
                       [-np.sin(phi), np.cos(phi), 0], [0, 0, 1]])
    rx_incl = np.array([[1, 0, 0], [0, np.cos(incl), -np.sin(incl)],
                        [0, np.sin(incl), np.cos(incl)]])
    rz_posang = np.array([[np.cos(posang), np.sin(posang), 0],
                          [-np.sin(posang), np.cos(posang), 0], [0, 0, 1]])
    frame = rz_phi @ rx_incl @ rz_posang
    for index, key in enumerate(("ex", "ey", "ez")):
        np.testing.assert_allclose(frame[:, index], geometry[key], atol=1e-10)


def test_full_cloud_renders_multiple_wavelengths_without_polaris(tmp_path, monkeypatch):
    model = tmp_path / "radmc3d"
    _model(model)
    (model / "image.out").write_text("old user image")
    (model / "camera_wavelength_micron.inp").write_text("user wavelengths")
    calls = []

    def fake_run(command, cwd, **kwargs):
        calls.append((command, (cwd / "camera_wavelength_micron.inp").read_text()))
        assert (cwd / "dust_temperature.bdat").read_text() == "input"
        (cwd / "image.out").write_text("new image")
        return _FakeProcess()

    monkeypatch.setattr(subprocess, "Popen", fake_run)
    pipe = Pipeline()
    pipe.configparams.dir.pipeline_output = str(tmp_path)
    pipe.configparams.imaging.wavelengths_mm = [0.87, 1.3]
    pipe.configparams.imaging.views = ["xy", "yz"]
    result = pipe.render_radmc3d_images(npix=64, fov_au=500)

    assert set(result) == {"xy", "yz"}
    assert all((path / "image.out").read_text() == "new image" for path in result.values())
    assert (model / "image.out").read_text() == "old user image"
    assert (model / "camera_wavelength_micron.inp").read_text() == "user wavelengths"
    assert len(calls) == 2
    command, wavelength_file = calls[0]
    assert list(map(float, wavelength_file.split())) == [2, 870, 1300]
    assert command[1:5] == ["image", "loadlambda", "npix", "64"]
    assert command[command.index("sizeau") + 1] == "500"
    assert not (tmp_path / "polaris").exists()


def test_subbox_centers_camera_and_uses_requested_width(tmp_path, monkeypatch):
    model = tmp_path / "radmc3d" / "subboxes" / "sink_0001"
    _model(model)
    (model / "sink_offset.txt").write_text(f"{au2cm} {-2 * au2cm} 0")
    (model / "requested_hw_au.txt").write_text("50")
    commands = []

    def fake_run(command, cwd, **kwargs):
        commands.append(command)
        (cwd / "image.out").write_text("image")
        return _FakeProcess()

    monkeypatch.setattr(subprocess, "Popen", fake_run)
    pipe = Pipeline()
    pipe.configparams.dir.pipeline_output = str(tmp_path)
    result = pipe.render_radmc3d_images(
        npix=8, wavelengths_mm=[1.3], views=["xz"], subbox="all",
    )
    assert (result["sink_0001"]["xz"] / "image.out").exists()
    command = commands[0]
    assert float(command[command.index("sizeau") + 1]) == 100
    assert list(map(float, command[command.index("pointau") + 1:])) == [1, -2, 0]

    pipe.render_radmc3d_images(
        npix=8, wavelengths_mm=[1.3], views=["xy"], subbox="sink_0001",
        fov_m=40 * au2m, fov_au=200,
    )
    assert float(commands[-1][commands[-1].index("sizeau") + 1]) == 40


def test_failure_does_not_replace_existing_image(tmp_path, monkeypatch):
    model = tmp_path / "radmc3d"
    _model(model)
    output = model / "images" / "whole" / "xy"
    output.mkdir(parents=True)
    (output / "image.out").write_text("previous")

    def fake_run(command, cwd, **kwargs):
        (cwd / "image.out").write_text("partial")
        return _FakeProcess("ERROR: failed")

    monkeypatch.setattr(subprocess, "Popen", fake_run)
    pipe = Pipeline()
    pipe.configparams.dir.pipeline_output = str(tmp_path)
    with pytest.raises(RuntimeError, match="imaging failed"):
        pipe.render_radmc3d_images(npix=8, wavelengths_mm=[1], views=["xy"])
    assert (output / "image.out").read_text() == "previous"
    assert "ERROR" in (output / "render.log").read_text()


def test_output_streams_to_terminal_and_log_before_process_finishes(tmp_path, monkeypatch, capsys):
    model = tmp_path / "radmc3d"
    _model(model)
    log_path = model / "images" / "whole" / "xy" / "render.log"

    def fake_run(command, cwd, **kwargs):
        (cwd / "image.out").write_text("image")
        process = _FakeProcess()

        def lines():
            yield "first progress\n"
            assert "first progress\n" in capsys.readouterr().out
            assert log_path.read_text() == "first progress\n"
            yield "second progress\n"

        process.stdout = lines()
        return process

    monkeypatch.setattr(subprocess, "Popen", fake_run)
    pipe = Pipeline()
    pipe.configparams.dir.pipeline_output = str(tmp_path)
    pipe.render_radmc3d_images(npix=8, wavelengths_mm=[1], views=["xy"])
    assert "second progress\n" in capsys.readouterr().out
    assert log_path.read_text() == "first progress\nsecond progress\n"


def test_nonzero_exit_is_reported_and_logged(tmp_path, monkeypatch):
    model = tmp_path / "radmc3d"
    _model(model)
    monkeypatch.setattr(
        subprocess, "Popen", lambda *args, **kwargs: _FakeProcess("failure details\n", 1)
    )
    pipe = Pipeline()
    pipe.configparams.dir.pipeline_output = str(tmp_path)
    with pytest.raises(RuntimeError, match="imaging failed"):
        pipe.render_radmc3d_images(npix=8, wavelengths_mm=[1], views=["xy"])
    assert (model / "images" / "whole" / "xy" / "render.log").read_text() == "failure details\n"


def test_real_subprocess_streams_stdout_and_stderr(tmp_path, monkeypatch, capsys):
    model = tmp_path / "radmc3d"
    _model(model)
    popen = subprocess.Popen

    def run_child(command, **kwargs):
        return popen(
            [sys.executable, "-u", "-c",
             "import sys; from pathlib import Path; "
             "print('stdout message', flush=True); "
             "print('stderr message', file=sys.stderr, flush=True); "
             "Path('image.out').write_text('image')"],
            **kwargs,
        )

    monkeypatch.setattr(subprocess, "Popen", run_child)
    pipe = Pipeline()
    pipe.configparams.dir.pipeline_output = str(tmp_path)
    pipe.render_radmc3d_images(npix=8, wavelengths_mm=[1], views=["xy"])
    output = capsys.readouterr().out
    log = (model / "images" / "whole" / "xy" / "render.log").read_text()
    assert "stdout message" in output and "stderr message" in output
    assert "stdout message" in log and "stderr message" in log


def test_rejects_missing_temperatures_and_invalid_views(tmp_path):
    model = tmp_path / "radmc3d"
    _model(model)
    (model / "dust_temperature.bdat").unlink()
    pipe = Pipeline()
    pipe.configparams.dir.pipeline_output = str(tmp_path)
    with pytest.raises(FileNotFoundError, match="dust_temperature"):
        pipe.render_radmc3d_images(npix=8, wavelengths_mm=[1], views=["xy"])
    (model / "dust_temperature.bdat").write_text("input")
    with pytest.raises(ValueError, match="Unknown view"):
        pipe.render_radmc3d_images(npix=8, wavelengths_mm=[1], views=["wrong"])


def test_image_to_fits_preserves_wavelength_coordinates_and_flux(tmp_path):
    pytest.importorskip("radmc3dPy")
    from astropy.io import fits
    from radmc3dPy import natconst

    image_path = tmp_path / "image.out"
    image_path.write_text(
        "1\n2 2\n2\n1e13 2e13\n870\n1300\n"
        "\n1\n2\n3\n4\n\n10\n20\n30\n40\n"
    )
    result = image_to_fits(
        image_path, distance_pc=140, coord="03h10m05s -00d30m00s",
        wavelength_index=1,
    )
    with fits.open(result) as hdus:
        header = hdus[0].header
        data = hdus[0].data
        assert header["BUNIT"] == "JY/PIXEL"
        assert header["WAVELEN"] == pytest.approx(1300)
        assert header["DIST_PC"] == 140
        assert header["CRVAL1"] == pytest.approx(47.5208333333333)
        assert header["CRVAL2"] == pytest.approx(-0.5)
        assert header["CRVAL3"] == pytest.approx(natconst.cc / 1300 * 1e4)
        assert header["CDELT1"] == pytest.approx(-1e13 / natconst.au / 140 / 3600)
        scale = 1e13 * 2e13 / (140 * natconst.pc) ** 2 * 1e23
        np.testing.assert_allclose(data, np.array([[10, 20], [30, 40]]) * scale)


def test_image_to_fits_rejects_ambiguous_or_existing_output(tmp_path):
    pytest.importorskip("radmc3dPy")
    image_path = tmp_path / "image.out"
    image_path.write_text("1\n1 1\n2\n1e13 1e13\n870\n1300\n\n1\n\n2\n")
    with pytest.raises(ValueError, match="wavelength_index"):
        image_to_fits(image_path, 140, "03h10m05s -10d05m30s")
    with pytest.raises(ValueError, match="wavelength_index"):
        image_to_fits(image_path, 140, "03h10m05s -10d05m30s", wavelength_index=2)
    with pytest.raises(ValueError, match="distance_pc"):
        image_to_fits(image_path, 0, "03h10m05s -10d05m30s")
    output = tmp_path / "image.fits"
    output.write_text("existing")
    with pytest.raises(FileExistsError):
        image_to_fits(image_path, 140, "03h10m05s -10d05m30s", wavelength_index=0)
    assert output.read_text() == "existing"


def test_image_to_fits_single_wavelength_without_index(tmp_path):
    pytest.importorskip("radmc3dPy")
    from astropy.io import fits

    image_path = tmp_path / "image.out"
    image_path.write_text("1\n1 1\n1\n1e13 1e13\n890\n\n1\n")
    output = image_to_fits(image_path, 140, "03h10m05s -10d05m30s")
    with fits.open(output) as hdus:
        assert hdus[0].data.shape == (1, 1)
        assert hdus[0].header["WAVELEN"] == pytest.approx(890)
