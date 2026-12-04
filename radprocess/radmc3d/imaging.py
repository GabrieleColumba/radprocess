"""RADMC-3D continuum image rendering."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from radprocess.polaris.view_geometry import STANDARD_VIEW_AXES, resolve_view_geometry

# product -> (output subdirectory, RADMC-3D output files it may produce)
PRODUCT_OUTPUTS = {
    "image": ("images", ("image.out", "image.bout")),
    "sed": ("spectra", ("spectrum.out",)),
    "spectrum": ("spectra", ("spectrum.out",)),
}


def image_to_fits( image_path, distance_pc, coord, fits_path=None, wavelength_index=None, overwrite=False):
    """Convert one wavelength of a RADMC-3D ASCII image to a FITS image.

    ``distance_pc`` is the source distance in parsecs and ``coord`` is the
    ICRS sky position of the image center, e.g. ``"03h10m05s -10d05m30s"``.
    For a multi-wavelength image, specify the zero-based ``wavelength_index``.
    The FITS image contains Stokes I in Jy/pixel, without beam convolution.
    The output defaults to ``image.fits`` beside the input and must not exist.

    Returns the path of the written FITS file. Requires the optional
    ``radmc3dPy`` package in addition to the project's Astropy dependency.
    """
    from astropy.coordinates import SkyCoord
    from radmc3dPy import image as radmc_image

    image_path = Path(image_path)
    
    if not np.isfinite(distance_pc) or distance_pc <= 0:
        raise ValueError("distance_pc must be positive and finite.")
    position = SkyCoord(coord, frame="icrs")
    if not position.isscalar:
        raise ValueError("coord must specify one sky position.")

    fits_path = Path(fits_path) if fits_path is not None else image_path.with_suffix(".fits")
    if fits_path.exists():
        if overwrite:
            print(f"FITS output already exists, overwriting it!!: {fits_path}\n")
            os.remove(fits_path)
        else:
            raise FileExistsError(f"FITS output already exists: {fits_path}")

    image = radmc_image.readImage( fname=str(image_path))
    if image.nx % 2 != 0 or image.ny % 2 != 0:
        print(f"Image dimensions are odd ({image.nx}, {image.ny}), trimming to even.\n")
        image.image = image.image[1:,1:].astype(np.float32)       # trick to make it even and single precision
        image.nx, image.ny = image.image.shape[0:2]
    if wavelength_index is None:
        if image.nwav != 1:
            raise ValueError("Specify wavelength_index for a multi-wavelength image.")
        wavelength_index = 0
    
    if (not isinstance(wavelength_index, int) or isinstance(wavelength_index, bool)
            or not 0 <= wavelength_index < image.nwav):
        raise ValueError(f"wavelength_index must be between 0 and {image.nwav - 1}.")

    # Override the library's coordinate parsing with Astropy's ICRS result.
    header = {
        "CRVAL1": float(position.ra.deg),
        "CRVAL2": float(position.dec.deg),
        "RADESYS": "ICRS",
        "WAVELEN": float(image.wav[wavelength_index]),
        "DIST_PC": float(distance_pc),
        "CRPIX1": image.nx // 2,
        "CRPIX2": image.ny // 2,
    }
    image.writeFits(
        fname=str(fits_path), dpc=distance_pc, coord="00h00m00s +00d00m00s",
        stokes="I", ifreq=wavelength_index, fitsheadkeys=header,
    )
    print( f"Wrote FITS image: {fits_path} (Stokes I)")
    return fits_path


def _camera_angles(geometry):
    """Convert the shared image frame to RADMC-3D incl, phi and posang."""
    ex = np.asarray(geometry["ex"], dtype=float)
    ez = np.asarray(geometry["ez"], dtype=float)
    if not np.all(np.isfinite(ex)) or not np.all(np.isfinite(ez)):
        raise ValueError("Image view must have finite axes.")
    incl = np.arccos(np.clip(ez[2], -1.0, 1.0))
    phi = np.arctan2(-ez[0], -ez[1]) if np.hypot(ez[0], ez[1]) > 1e-12 else 0.0
    right = np.array([np.cos(phi), -np.sin(phi), 0.0])
    up = np.array([np.sin(phi) * np.cos(incl),
                   np.cos(phi) * np.cos(incl), np.sin(incl)])
    posang = np.arctan2(-np.dot(ex, up), np.dot(ex, right))
    return tuple(np.degrees([incl, phi, posang]))


def render_images( radmc_dir, output_dir, npix, wavelengths_mm, views, product="image",
                  custom_views=None, fov_au=None, point_au=None,
                  radmc3d_binary="radmc3d", label="whole", secondorder=False
                ):
    """Render a RADMC-3D product for each requested view.

    ``product`` is ``"image"``, ``"spectrum"`` or ``"sed"``. Images use
    ``wavelengths_mm`` and ``npix``. ``spectrum`` uses ``wavelengths_mm``
    but no image plane. ``sed`` uses RADMC-3D's global wavelength grid, so
    ``wavelengths_mm`` is ignored for it.

    Returns a mapping from view names to directories under
    ``output_dir/label/view`` containing RADMC-3D's native output
    (``image.out``/``image.bout`` or ``spectrum.out``) and a render.log. The
    model directory is never used as the working directory, so rendering
    cannot overwrite its files.
    """
    radmc_dir = Path(radmc_dir).resolve()
    output_dir = Path(output_dir)

    if not isinstance(npix, int) or isinstance(npix, bool) or npix <= 0:
        raise ValueError("npix must be a positive integer.")
    
    wavelengths = np.asarray(wavelengths_mm, dtype=float)

    if (product != 'sed') and (wavelengths.ndim != 1 or not wavelengths.size or not np.all(np.isfinite(wavelengths)) or np.any(wavelengths <= 0)):
        raise ValueError("wavelengths_mm must contain positive finite wavelengths.")
    
    if fov_au is not None and (not np.isfinite(fov_au) or fov_au <= 0):
        raise ValueError("fov_au must be positive and finite.")
    
    if point_au is not None:
        point_au = np.asarray(point_au, dtype=float)
        if point_au.shape != (3,) or not np.all(np.isfinite(point_au)):
            raise ValueError("point_au must contain three finite coordinates.")

    required = ["amr_grid.inp", "dust_density.inp", "dustopac.inp",
                "radmc3d.inp", "wavelength_micron.inp"]
    missing = [name for name in required if not (radmc_dir / name).is_file()]
    
    if not any((radmc_dir / name).is_file() for name in
               ("dust_temperature.dat", "dust_temperature.bdat")):
        missing.append("dust_temperature.dat/.bdat")
    if not (list(radmc_dir.glob("dustkappa_*.inp")) or list(radmc_dir.glob("dustkapscatmat_*.inp"))):
        missing.append("dustkappa_* or dustkapscatmat_* .inp")
    if missing:
        raise FileNotFoundError(f"Missing RADMC-3D inputs in {radmc_dir}: {missing}")

    available = dict(STANDARD_VIEW_AXES)
    
    if custom_views:
        available.update(custom_views)
    if not views:
        raise ValueError("At least one view is required.")
    for name in [label, *views]:
        if not isinstance(name, str) or name in ("", ".", "..") or Path(name).name != name:
            raise ValueError(f"Invalid output name: {name!r}")
    
    geometries = {}
    
    for name in views:
        if name not in available:
            raise ValueError(f"Unknown view {name!r}. Available: {list(available)}")
        geometries[name] = _camera_angles(resolve_view_geometry(name, available[name]))

    binary = os.fspath(radmc3d_binary)
    
    if os.path.dirname(binary):
        binary = str(Path(binary).resolve())
    
    image_dirs = {}
    
    for name, angles in geometries.items():
        
        view_output = output_dir / label / name
        view_output.mkdir(parents=True, exist_ok=True)
        
        with tempfile.TemporaryDirectory(prefix="radprocess-image-") as work:
            work = Path(work)
            
            for source in radmc_dir.iterdir():
                if source.is_file() and (source.suffix in (".inp", ".binp")
                                         or source.name in ("dust_temperature.dat", "dust_temperature.bdat")):
                    if source.name != "camera_wavelength_micron.inp":
                        (work / source.name).symlink_to(source)
            
            (work / "camera_wavelength_micron.inp").write_text(
                f"{len(wavelengths)}\n" + "".join(f"{w * 1000:.17g}\n" for w in wavelengths)
            )
            
            incl, phi, posang = angles
            command = [binary, product, "npix", str(npix), "sizeau", str(fov_au),
                           "incl", str(incl), "phi", str(phi), "posang", str(posang)]       # main radmc3d command line

            if product == "sed":
                print("NOTE: 'sed' uses RADMC-3D's global wavelength grid; wavelengths_mm is ignored. "
                        "Use product='spectrum' to sample wavelengths_mm." )
            else:   # product != "sed":
                command += ["loadlambda"]     # sed is incompatible with loadlambda
            if point_au is not None:
                command += ["pointau", *(str(x) for x in point_au)]
            if secondorder == True:
                command += ["secondorder"]
            
            log_path = view_output / "render.log"
            print(f"\nRendering '{name}' ({label}); log: {log_path}", flush=True)
            print( f"Command: {' '.join(command)}", flush=True)
            has_error = False
            
            with log_path.open("w", encoding="utf-8") as log_file:      # print the output of the command to the log file and to stdout
                with subprocess.Popen(
                    command, cwd=work, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                ) as process:
                    assert process.stdout is not None
                    for line in process.stdout:
                        sys.stdout.write(line)
                        sys.stdout.flush()
                        log_file.write(line)
                        log_file.flush()
                        if "ERROR" in line or "ABORTED" in line:
                            has_error = True
                    returncode = process.wait()

            if returncode != 0 or has_error:
                raise RuntimeError(f"RADMC-3D {product} failed for {name}; see {log_path}.")
            
            outputs = [work / filename for filename in PRODUCT_OUTPUTS[product][1]
                       if (work / filename).is_file()]
            
            if len(outputs) != 1:
                raise RuntimeError(f"RADMC-3D did not produce exactly one {product} output for {name}.")
            
            # Replace only the generated output, leaving other user files intact.
            import shutil
            shutil.copyfile(outputs[0], view_output / outputs[0].name)
        
        image_dirs[name] = view_output
    
    return image_dirs
