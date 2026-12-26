'''
Render SAR and side scan sonar images of the srncars cars with the sensor settings drawn at random
for every image, each image saved beside a .json file of everything it was rendered with:

    <srncars>/<split>/<obj_id>/sar_varied_params/<view>_<k>.png                 8-bit gray, 128 x 128
    <srncars>/<split>/<obj_id>/sar_varied_params/<view>_<k>.json                its metadata
    <srncars>/<split>/<obj_id>/side_scan_sonar_varied_params/<view>_<k>.png
    <srncars>/<split>/<obj_id>/side_scan_sonar_varied_params/<view>_<k>.json

<view> names the rgb/<view>.png and pose/<view>.txt the image was rendered from, and k = 0 .. K-1
counts the K images of that view (-samples_per_view, 3 by default), each with its own draw of the
settings. Only the views whose pose elevation is inside -elevation_range get images: 20 to 60 deg
by default, the band the fixed-setting cbp_sar_135azspread and side_scan_sonar_135azspread images
were rendered in. The script makes the two folders above and writes only into them; nothing else
in the dataset is written, changed or deleted.

Settings. SAR_VARIED and SONAR_VARIED are the settings each image draws at random and the ranges
they are drawn from: the SAR's bandwidth, azimuth spread and pulses, and the sonar's bandwidth and
beam width. Both sample range at twice the drawn bandwidth. Everything else (SAR_FIXED,
SONAR_FIXED, SONAR_STANDOFF, MESH, DISPLAY) is at the simulator's defaults, as paper/main.tex's
Default Parameters and experiments/config.json give them: the SAR's wavelength of 0.1, its
aperture centered on the pose file's camera, and the side scan's standoff of 7.5, track of 1.2 and
elevation fov of 23 deg.

Ray density. Each image gets the rays it needs to image the ground smoothly at the top of its
modality's bandwidth range, whatever bandwidth it draws: the range step between neighbouring
ground returns at its most grazing look stays below the width of the pulse they are accumulated
with (see "ray density" below, and paper/main.tex, Bandwidth and Ray Density). The most grazing
look depends on the view's elevation, and for the SAR on its azimuth spread too, so the ray counts
vary from image to image, never below the simulator's defaults.

Metadata. Each .json holds every argument its image was rendered with: the renderer and its
keyword arguments, the pose (and the sonar's sensor position), the mesh file and how it was
loaded, the SAR noise seed and the display compression. render_sample renders an image from its
.json alone, and is also what renders it here, so the .json cannot leave out anything the image
depends on. It also lists which settings were drawn at random and from what (varied), the view's
azimuth and elevation, what the ray counts were made for (ray_density: the top bandwidth's pulse
width, and the range step at the most grazing look) and the simulator commit that rendered it.

Reproducible. Each image seeds its draw from its own name (split, object, view, k, modality), so
a rerun draws the same settings and renders the same image, whatever chunk or order it runs in.
An image whose .png and .json are both on disk is skipped, so an interrupted run is resumed by
rerunning it. Every .json carries the hash of its modality's settings above (config_hash): a
finished image made with other settings stops its object rather than mixing two distributions in
one dataset; -overwrite re-renders it. The hash is per modality, so a change to the sonar's
settings leaves the SAR images, which take most of the time, valid.

Cost, on one L40S: a SAR image takes ~0.35 s per pulse at the default 208 rows of rays (0.2 to
0.5 s with the car's triangle count), times its rows / 208: 1.7 on average over the in-band views,
up to ~8 at 20 deg with a 160 deg spread, so ~43 s on average at the mean of 69 pulses. A sonar
image takes ~0.6 s plus ~6 us per ray traced (num_ray_width x num_ray_height x num_pings), ~9.5 s
on average. So ~52 s per view and k for both. Two processes per GPU get ~1.2x more images through
than one.

Run with the genvs conda env, one or two processes per GPU, each on its own chunk of the objects:

    mkdir -p logs
    for i in 0 1 2 3 4 5 6 7; do
        CUDA_VISIBLE_DEVICES=$i python scripts/generate_varied_dataset.py -split cars_train \\
            -num_chunks 8 -chunk_id $i > logs/varied_cars_train_$i.log 2>&1 &
    done; wait

-out_root writes the images under another root instead, with each object's intrinsics.txt, pose/
and rgb/ linked in beside them, so a trial run makes a small dataset that mmgenvs'
genvs/data/varied_multimodal_srncars.py loads, without touching the real one. -count prints how
many images are left to render and exits. -check re-renders some finished images from their .json
files and compares them with their .png files.
'''
import argparse
import hashlib
import json
import logging
import math
import os
import random
import subprocess
import sys
import time
import zlib

# the SAR's per-pulse signal buffers change size every pulse, which fragments PyTorch's default
# CUDA cache: an image using 3.8 GiB reserved 43.8, starving a second process on the GPU.
# Expandable segments reserve 5.2 GiB for it and compute the same image. Set before torch is imported
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import numpy as np
import torch
from PIL import Image

# this checkout's sarsonar rather than any pip installed one, so the commit the metadata records
# is the code that rendered the images
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_DIR, 'src'))
import sarsonar  # noqa: E402
from sarsonar.geometry import extract_pose_info  # noqa: E402

assert os.path.abspath(sarsonar.__file__).startswith(os.path.join(REPO_DIR, 'src')), sarsonar.__file__

SPLITS = ('cars_train', 'cars_val', 'cars_test')
DEFAULT_SRN_CARS_DIR = os.environ.get('SRN_CARS_DIR', '/workspace/data/srncars')
DEFAULT_SHAPENET_CARS_DIR = os.environ.get('SHAPENET_CARS_DIR', '/workspace/data/srncars/02958343')

# modality -> the folder its images go in under each object. The only folders this script writes
MODALITIES = ('sar', 'side_scan_sonar')
FOLDERS = {'sar': 'sar_varied_params', 'side_scan_sonar': 'side_scan_sonar_varied_params'}
assert all(folder.endswith('_varied_params') for folder in FOLDERS.values())

# the poses that get images, the band of the fixed-setting images
MIN_ELEVATION_DEG = 20.0
MAX_ELEVATION_DEG = 60.0

# ---------------------------------------------------------------------------- the settings

# the settings each image draws, in this order, each from (distribution, low, high):
#   uniform           uniform on [low, high]
#   log_uniform       log of it uniform on [log low, log high], for scale-like settings
#   log_uniform_int   an integer in [low, high], each n with probability proportional to log((n+1)/n)
# Floats are rounded to 4 significant digits before rendering, so the .json holds the exact value used.
# Units: lengths in the mesh's (a car is ~0.9 long), bandwidth in cycles per unit range, sample rate
# in samples per unit range, angles in degrees
SAR_VARIED = {
    'spatial_bw':             ('log_uniform', 15.0, 60.0),     # bandwidth; range resolution ~ 1/spatial_bw
    'azimuth_spread_deg':     ('uniform', 60.0, 160.0),        # angular extent of the linear aperture
    'num_pulses':             ('log_uniform_int', 32, 128),    # pulses along the aperture
}
SONAR_VARIED = {
    'spatial_bw':             ('log_uniform', 15.0, 60.0),     # bandwidth; range resolution ~ 1/spatial_bw
    'azimuth_beam_width_deg': ('log_uniform', 0.1, 1.0),       # one-way FWHM of the along-track beam
}

# both modalities sample range at twice the drawn bandwidth, as the simulator's defaults do (30, 60)
SAMPLE_RATE_PER_BANDWIDTH = 2.0

# sar_image's other arguments, at the simulator's defaults (paper/main.tex Default Parameters,
# experiments/config.json sar_baseline), wavelength 0.1 among them. The aperture is centered on the
# pose file's camera (distance 1.3), where sar_image flies it by default; the wavefront is planar, so
# that distance only places the range window. n_ray_height comes from sar_ray_rows
SAR_FIXED = dict(
    wavelength=0.1, trajectory_type='linear', trajectory_noise_var=0.0,
    grid_width=1.2, grid_height=1.2, n_ray_width=208, num_bounce=2,
    waveform='gaussian', region_radius=1.4, snr_db=50.0, use_sig_magnitude=True,
    image_width=128, image_height=128, image_plane_width=1.2, image_plane_height=1.2,
    imaging_algorithm='cbp', signal_interpolation='bilinear', cbp_batch_size=4096,
)

# side_scan_image's other arguments, at the simulator's defaults (experiments/config.json
# side_scan_sonar_baseline): a track of 1.2, imaged over its whole length as mmgenvs' SonarRenderer
# images it, and an elevation fov of 23 deg. num_ray_width / num_ray_height come from sonar_ray_counts
SONAR_FIXED = dict(
    track_length=1.2, num_pings=128, elevation_fov_deg=23.0,
    image_width=128, image_height=128, image_cross_range_swath=1.2, image_range_swath=1.2,
    wavelength=None, num_bounce=2, water_absorption=0.0, tvg_exponent=0.0,
    waveform='gaussian', use_sig_magnitude=True,
)
# the side scan's standoff, from the origin to the track center: side_scan_sonar_baseline's sensor_distance
SONAR_STANDOFF = 7.5

# load_mesh's arguments, as experiments/common.py baseline_mesh loads the srncars cars: ShapeNet
# normalized models are unit diagonal already, so normalize is off
MESH = dict(
    rotate_xyz=(90.0, 0.0, 0.0), normalize=False, scale=None, x_flip=False,
    level_with_ground=True, ground=True,
    obj_raidsa=(1.0, 1.0, 100.0, 0.1, 0.9, 5.0), ground_raidsa=(1.0, 1.0, 1.0, 5.0, 0.1, 5.0),
)

# how each modality's raw amplitude becomes an 8-bit pixel (sarsonar.to_uint8), per image
DISPLAY = {
    'sar':             dict(compression='linear', db_floor=-60.0, asinh_k_ratio=0.005),
    'side_scan_sonar': dict(compression='db', db_floor=-60.0, asinh_k_ratio=0.005),
}

# the ray counts sar_ray_rows and sonar_ray_counts never go below: the simulator's defaults,
# sar_image's n_ray_height and side_scan_image's num_ray_height
DEFAULT_SAR_RAY_ROWS = 208
DEFAULT_SONAR_ELEVATION_RAYS = 550
# bump when sar_ray_rows, sonar_ray_counts, sample_seeds or the drawing rules change in a way the
# constants above do not show
RULES_VERSION = 1


def config_hash(modality):
    '''
    Hash of every setting that decides how one modality's images are drawn and rendered, 12 hex
    digits. Per modality, so changing one modality's settings leaves the other's images valid.
    '''
    config = dict(MESH=MESH, DISPLAY=DISPLAY[modality], FOLDER=FOLDERS[modality], RULES_VERSION=RULES_VERSION,
                  SAMPLE_RATE_PER_BANDWIDTH=SAMPLE_RATE_PER_BANDWIDTH)
    if modality == 'sar':
        config.update(SAR_VARIED=SAR_VARIED, SAR_FIXED=SAR_FIXED, DEFAULT_SAR_RAY_ROWS=DEFAULT_SAR_RAY_ROWS)
    else:
        config.update(SONAR_VARIED=SONAR_VARIED, SONAR_FIXED=SONAR_FIXED, SONAR_STANDOFF=SONAR_STANDOFF,
                      DEFAULT_SONAR_ELEVATION_RAYS=DEFAULT_SONAR_ELEVATION_RAYS)
    return hashlib.sha1(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def round_sig(value, digits=4):
    '''value rounded to digits significant digits.'''
    return float('%.*g' % (digits, value))


def draw_settings(varied, rng):
    '''
    One draw of the varied settings.

    inputs:
        varied (dict): name -> (distribution, low, high), see SAR_VARIED
        rng (np.random.Generator): one uniform is drawn per setting, in varied's order
    outputs:
        settings (dict): name -> value, ints for log_uniform_int, rounded floats otherwise
    '''
    settings = {}
    for name, (distribution, low, high) in varied.items():
        u = rng.uniform()
        if distribution == 'uniform':
            settings[name] = round_sig(low + (high - low) * u)
        elif distribution == 'log_uniform':
            settings[name] = round_sig(math.exp(math.log(low) + (math.log(high) - math.log(low)) * u))
        elif distribution == 'log_uniform_int':
            n = math.floor(math.exp(math.log(low) + (math.log(high + 1) - math.log(low)) * u))
            settings[name] = int(min(max(n, low), high))
        else:
            raise ValueError('unknown distribution %r of %s' % (distribution, name))
    return settings


# ---------------------------------------------------------------------------- ray density
#
# The returns of the rays are accumulated with a pulse whose width is inversely proportional to the
# bandwidth. While neighbouring returns lie closer in range than the pulse is wide, the signal is a
# smooth estimate of the surface they sample; once they lie farther apart, the pulse resolves the
# returns themselves, and the gaps between them show as nulls: grain in a SAR image, stripes on a
# sonar's seafloor (paper/main.tex, Bandwidth and Ray Density and Sonar Ray Density Across Range).
# The returns of the flat ground lie farthest apart at the most grazing look, so the ray counts
# below hold the range step there under the pulse width at the top of the bandwidth range, whatever
# bandwidth an image draws. The step grows as the look flattens, so the counts depend on the view's
# elevation, and for the SAR also on its azimuth spread.

def pulse_width(spatial_bw, waveform):
    '''
    Width of the pulse the returns are accumulated with: the full width at half maximum of the
    effective window. signals.py's 'gaussian' window is exp(-z^2 / (2 sigma^2)) with
    sigma = sqrt(ln 2) / (pi spatial_bw), so its FWHM is 2 sqrt(2 ln 2) sigma, ~0.624 / spatial_bw.
    '''
    assert waveform == 'gaussian', 'pulse_width knows only the gaussian window, not %r' % waveform
    sigma = math.sqrt(math.log(2.0)) / (math.pi * spatial_bw)
    return 2.0 * math.sqrt(2.0 * math.log(2.0)) * sigma


def sar_ray_rows(elevation_deg, azimuth_spread_deg):
    '''
    Rows of the SAR ray grid, enough that no pulse resolves its ground returns at the top bandwidth.

    The grid is orthographic, so on the flat ground every row of rays returns at one range: the rows
    lie grid_height / (rows - 1) apart across the beam, so that over tan(grazing) apart in range.
    The most grazing pulses are the ends of the linear aperture, azimuth_spread_deg / 2 either side
    of the center at its height and so farther out, which look down at atan(tan(elevation)
    cos(spread / 2)) (sar.generate_trajectory): 18 deg from a 40.6 deg view at the default 135 deg
    spread, where the paper finds a bandwidth of 64 needs about twice the default rows. The step is
    held below the pulse width at the top of SAR_VARIED's bandwidth range, and below a quarter
    wavelength, past which the ground's phase between rows aliases (paper/main.tex, Ray Density at
    Short Wavelengths). More columns would not help: the rays of a row return at one range anyway.

    inputs:
        elevation_deg (float): the view's elevation, at the aperture center
        azimuth_spread_deg (float): the image's azimuth spread
    outputs:
        rows (int): n_ray_height, never below DEFAULT_SAR_RAY_ROWS
        grazing_deg (float): elevation of the most grazing pulse
        range_step (float): range between the ground returns of neighbouring rows at that pulse
    '''
    grazing = math.atan(math.tan(math.radians(elevation_deg)) * math.cos(math.radians(azimuth_spread_deg / 2)))
    max_step = min(pulse_width(SAR_VARIED['spatial_bw'][2], SAR_FIXED['waveform']), SAR_FIXED['wavelength'] / 4)
    rows = max(DEFAULT_SAR_RAY_ROWS, 1 + math.ceil(SAR_FIXED['grid_height'] / (max_step * math.tan(grazing))))
    range_step = SAR_FIXED['grid_height'] / (rows - 1) / math.tan(grazing)
    return rows, math.degrees(grazing), range_step


def sonar_ray_counts(beam_width_deg, elevation_deg):
    '''
    Rays across one ping's fan, enough to image smoothly at the drawn beam width and the view's
    elevation.

    Azimuth: side_scan_image fans 3 beam widths. A ray launched phi off boresight images the scene
    shifted ~phi * range along the track, so neighbouring rays a column or less apart at the
    standoff smear the beam rather than repeat the scene (paper/main.tex, Side-Scan Sonar Azimuth
    Rays). Odd, so one ray stays on boresight.

    Elevation: the fan's rays are evenly spaced in angle, elevation_fov / (rays - 1) apart, from a
    sensor standoff * sin(elevation) above the seafloor (z = 0, where the cars stand). A ray that
    meets the seafloor at a depression theta lands at a slant range R = height / sin(theta), so
    neighbouring rays land R / tan(theta) times their angle apart in range, farthest apart at the
    far edge of the range swath. That step is held below the pulse width at the top of
    SONAR_VARIED's bandwidth range.

    inputs:
        beam_width_deg (float): one-way FWHM of the azimuth beam
        elevation_deg (float): the view's elevation, at the track center
    outputs:
        num_ray_width (int)
        num_ray_height (int): never below DEFAULT_SONAR_ELEVATION_RAYS
        grazing_deg (float): depression of the ray landing at the far edge of the range swath
        range_step (float): range between the seafloor returns of neighbouring rays there
    '''
    column = SONAR_FIXED['image_cross_range_swath'] / SONAR_FIXED['image_width']   # along-track size of a column
    fan = math.radians(3 * beam_width_deg)                            # azimuth extent of the fan
    num_ray_width = math.ceil(fan * SONAR_STANDOFF / column) + 1      # neighbours <= a column apart
    num_ray_width += 1 - num_ray_width % 2                            # odd

    height = SONAR_STANDOFF * math.sin(math.radians(elevation_deg))   # above the seafloor
    far = SONAR_STANDOFF + SONAR_FIXED['image_range_swath'] / 2       # slant range of the swath's far edge
    grazing = math.asin(height / far)                                 # depression of the ray landing there
    fov = math.radians(SONAR_FIXED['elevation_fov_deg'])
    max_step = pulse_width(SONAR_VARIED['spatial_bw'][2], SONAR_FIXED['waveform'])
    num_ray_height = max(DEFAULT_SONAR_ELEVATION_RAYS, 1 + math.ceil(far / math.tan(grazing) * fov / max_step))
    range_step = far / math.tan(grazing) * fov / (num_ray_height - 1)
    return num_ray_width, num_ray_height, math.degrees(grazing), range_step


# ---------------------------------------------------------------------------- one image

def sample_seeds(split, obj_id, view, k, modality):
    '''
    The seeds of one image, from its name, crc32 rather than hash() whose string hashing changes
    every interpreter: the settings draw, and the SAR receiver noise.
    '''
    name = '%s/%s/%s/%d/%s' % (split, obj_id, view, k, modality)
    return zlib.crc32(name.encode()), zlib.crc32((name + '/noise').encode())


def read_pose(pose_path):
    '''One srncars pose: (4,4) float32 camera-to-world, columns (right, up, forward, center).'''
    return np.loadtxt(pose_path, dtype=np.float64).reshape(4, 4).astype(np.float32)  # (4,4)


def pose_angles(pose):
    '''
    The look angles of a (4,4) float32 pose, as the simulator reads them (extract_pose_info).

    outputs:
        azimuth_deg (float), elevation_deg (float), distance (float) of the camera from the origin
    '''
    info = extract_pose_info(torch.from_numpy(pose).reshape(1, 4, 4))
    return info[6].item(), info[5].item(), info[4].item()


def sample_metadata(split, obj_id, view, k, modality, pose, mesh_file, provenance):
    '''
    Everything one image is rendered from: a draw of the varied settings plus the fixed ones.

    inputs:
        split (str), obj_id (str), view (str), k (int), modality (str): which image
        pose (4,4) float32 ndarray: the view's pose
        mesh_file (str): the car's .obj
        provenance (dict): the simulator package, version and commit
    outputs:
        metadata (dict): what is written to the .json, see the module docstring
    '''
    param_seed, noise_seed = sample_seeds(split, obj_id, view, k, modality)
    rng = np.random.default_rng(param_seed)
    azimuth_deg, elevation_deg, distance = pose_angles(pose)

    meta = dict(
        modality=modality,
        split=split,
        object_id=obj_id,
        view=view,
        sample=k,
        image='%s_%d.png' % (view, k),
        pose_file='pose/%s.txt' % view,
        pose=pose.tolist(),
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        pose_distance=distance,
        param_seed=param_seed,
    )
    if modality == 'sar':
        kwargs = dict(SAR_FIXED, **draw_settings(SAR_VARIED, rng))
        kwargs['spatial_fs'] = SAMPLE_RATE_PER_BANDWIDTH * kwargs['spatial_bw']  # exact: doubling a float rounds nothing
        kwargs['n_ray_height'], grazing_deg, range_step = sar_ray_rows(elevation_deg, kwargs['azimuth_spread_deg'])
        meta.update(
            renderer='sar_image',
            renderer_kwargs=kwargs,
            noise_seed=noise_seed,
            varied={name: list(spec) for name, spec in SAR_VARIED.items()},
        )
        max_bw = SAR_VARIED['spatial_bw'][2]
    else:
        kwargs = dict(SONAR_FIXED, **draw_settings(SONAR_VARIED, rng))
        kwargs['spatial_fs'] = SAMPLE_RATE_PER_BANDWIDTH * kwargs['spatial_bw']  # exact: doubling a float rounds nothing
        kwargs['num_ray_width'], kwargs['num_ray_height'], grazing_deg, range_step = sonar_ray_counts(
            kwargs['azimuth_beam_width_deg'], elevation_deg)
        # the track center: along the pose's direction from the origin, at the standoff, rather
        # than at the pose file's 1.3
        center = torch.from_numpy(pose[:3, 3].copy())                            # (3,)
        position = torch.nn.functional.normalize(center, dim=-1) * SONAR_STANDOFF  # (3,)
        meta.update(
            renderer='side_scan_image',
            renderer_kwargs=kwargs,
            sensor_distance=SONAR_STANDOFF,
            sensor_position=position.tolist(),
            varied={name: list(spec) for name, spec in SONAR_VARIED.items()},
        )
        max_bw = SONAR_VARIED['spatial_bw'][2]
    # what the ray counts were made for: the top bandwidth's pulse width, and the range step
    # between neighbouring ground returns at the image's most grazing look, which stays below it
    meta['ray_density'] = dict(max_spatial_bw=max_bw, pulse_width=round_sig(pulse_width(max_bw, kwargs['waveform'])),
                               grazing_deg=round_sig(grazing_deg), range_step=round_sig(range_step))
    meta.update(
        display=dict(DISPLAY[modality]),
        mesh_file=mesh_file,
        mesh_kwargs={key: list(value) if isinstance(value, tuple) else value for key, value in MESH.items()},
        simulator=provenance,
        generator=dict(script='scripts/generate_varied_dataset.py', config_hash=config_hash(modality)),
    )
    return meta


def load_sample_mesh(meta, device):
    '''The scene of one image's metadata, on device.'''
    return sarsonar.load_mesh(meta['mesh_file'], device=device, **meta['mesh_kwargs'])


def render_sample(meta, mesh, octree=None):
    '''
    Render one image from its metadata alone.

    inputs:
        meta (dict): sample_metadata's dict, or the .json read back
        mesh (Mesh): load_sample_mesh(meta), shared by every image of the object
        octree (Octree): sarsonar.build_octree(mesh), likewise
    outputs:
        image (H,W): raw amplitude
    '''
    device = mesh.device
    kwargs = dict(meta['renderer_kwargs'])
    if meta['renderer'] == 'sar_image':
        pose = torch.tensor(meta['pose'], dtype=torch.float32, device=device).reshape(1, 4, 4)  # (1,4,4)
        torch.manual_seed(meta['noise_seed'])
        rng = np.random.default_rng(meta['noise_seed'])  # the receiver noise, snr_db
        return sarsonar.sar_image(mesh, pose, octree=octree, rng=rng, **kwargs)[0]  # (H,W)
    if meta['renderer'] == 'side_scan_image':
        position = torch.tensor(meta['sensor_position'], dtype=torch.float32, device=device)  # (3,)
        return sarsonar.side_scan_image(mesh, position, octree=octree, **kwargs)[0][0]  # (H,W)
    raise ValueError('unknown renderer %r' % meta['renderer'])


def to_gray(image, meta):
    '''A raw amplitude image as its 8-bit gray pixels, by its metadata's display compression.'''
    return sarsonar.to_uint8(image.detach().abs().cpu().numpy(), **meta['display'])  # (H,W) uint8


def write_atomic(path, write):
    '''write(tmp_path), then rename onto path, so a killed run never leaves a half-written file.'''
    tmp = path + '.tmp'
    write(tmp)
    os.replace(tmp, path)


def metadata_text(meta):
    '''
    The .json text of one image's metadata: one key per line, each value on one line, except a
    dict's, whose keys get a line each. Plain JSON, json.load reads it.
    '''
    lines = []
    for key, value in meta.items():
        if isinstance(value, dict):
            inner = ',\n'.join('  %s: %s' % (json.dumps(k), json.dumps(v)) for k, v in value.items())
            lines.append(' %s: {\n%s\n }' % (json.dumps(key), inner))
        else:
            lines.append(' %s: %s' % (json.dumps(key), json.dumps(value)))
    return '{\n' + ',\n'.join(lines) + '\n}\n'


def save_sample(image, meta, folder):
    '''Write one image's .png, then its .json: an image counts as done once its .json is there.'''
    png_path = os.path.join(folder, meta['image'])
    gray = to_gray(image, meta)  # (H,W) uint8
    write_atomic(png_path, lambda tmp: Image.fromarray(gray).save(tmp, format='PNG'))

    text = metadata_text(meta)
    assert json.loads(text) == json.loads(json.dumps(meta)), 'metadata_text lost something'

    def write_json(tmp):
        with open(tmp, 'w') as f:
            f.write(text)
    write_atomic(os.path.splitext(png_path)[0] + '.json', write_json)


# ---------------------------------------------------------------------------- one object

def simulator_provenance():
    '''The package, its version, the commit of this checkout and whether src/ differs from it.'''
    def git(*args):
        try:
            return subprocess.run(['git', '-C', REPO_DIR] + list(args), capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = git('status', '--porcelain', '--untracked-files=no', '--', 'src')
    return dict(package='pytorch-sar-sonar', version=sarsonar.__version__, commit=git('rev-parse', 'HEAD'),
                src_modified=None if status is None else bool(status))


def plan_object(args, obj_id):
    '''
    Which views of one object are in band and which of their images are not done yet, reading
    nothing but the pose files and the output folders' listings.

    outputs:
        views (list of str): the in-band views, cut to -max_views
        poses (dict): view -> (4,4) float32 pose, of the in-band views
        todo (list of (view, k, modality)): the images to render
        n_views (int): all the object's views
    '''
    pose_dir = os.path.join(args.srncars_dir, args.split, obj_id, 'pose')
    all_views = sorted(os.path.splitext(name)[0] for name in os.listdir(pose_dir) if name.endswith('.txt'))
    poses = {}
    for view in all_views:
        pose = read_pose(os.path.join(pose_dir, view + '.txt'))  # (4,4)
        _, elevation_deg, _ = pose_angles(pose)
        if args.elevation_range[0] <= elevation_deg <= args.elevation_range[1]:
            poses[view] = pose
    views = sorted(poses)
    if args.max_views is not None:
        views = views[:args.max_views]
        poses = {view: poses[view] for view in views}

    todo = []
    for modality in args.modalities:
        folder = os.path.join(args.out_root, args.split, obj_id, FOLDERS[modality])
        names = set(os.listdir(folder)) if os.path.isdir(folder) else set()
        if not args.overwrite:
            check_config(folder, names, modality)
        for view in views:
            for k in range(args.samples_per_view):
                stem = '%s_%d' % (view, k)
                if args.overwrite or stem + '.png' not in names or stem + '.json' not in names:
                    todo.append((view, k, modality))
    todo.sort(key=lambda item: (item[0], item[1], MODALITIES.index(item[2])))
    return views, poses, todo, len(all_views)


def check_config(folder, names, modality):
    '''
    Refuse to add to a folder holding any finished image made with other settings: every .json in
    it must carry the modality's config_hash. Every one, not the first, so a partial -overwrite
    (-max_views, fewer -samples_per_view) that leaves older images beside new ones is caught.
    '''
    expected = config_hash(modality)
    for name in sorted(names):
        if name.endswith('.json'):
            with open(os.path.join(folder, name)) as f:
                found = json.load(f)['generator']['config_hash']
            if found != expected:
                raise RuntimeError('%s/%s was made with settings %s, these are %s: rerun with -overwrite to '
                                   're-render it (with -objects %s for this object alone), or put the old '
                                   'settings back' % (folder, name, found, expected,
                                                      os.path.basename(os.path.dirname(folder))))


def link_scene_files(args, obj_id):
    '''With -out_root, link the object's intrinsics.txt, pose/ and rgb/ in beside its images.'''
    source = os.path.join(args.srncars_dir, args.split, obj_id)
    target = os.path.join(args.out_root, args.split, obj_id)
    os.makedirs(target, exist_ok=True)
    for name in ('intrinsics.txt', 'pose', 'rgb'):
        link = os.path.join(target, name)
        if not os.path.lexists(link) and os.path.exists(os.path.join(source, name)):
            os.symlink(os.path.join(source, name), link)


def render_object(args, obj_id, provenance):
    '''
    Render the images of one object that are not done yet, off one mesh load and octree build.

    outputs:
        n_images (int): images rendered
        n_views (int): the in-band views, of n_all_views
        n_all_views (int)
        seconds_per_modality (dict): render time of each modality
    '''
    views, poses, todo, n_all_views = plan_object(args, obj_id)
    if os.path.realpath(args.out_root) != os.path.realpath(args.srncars_dir):
        link_scene_files(args, obj_id)
    seconds = {modality: 0.0 for modality in args.modalities}
    if not todo:
        return 0, len(views), n_all_views, seconds

    mesh_file = os.path.join(args.shapenet_dir, obj_id, 'models', 'model_normalized.obj')
    assert not os.path.exists(os.path.splitext(mesh_file)[0] + '.mp'), \
        '%s has a per-triangle .mp material file, which would override MESH obj_raidsa' % mesh_file
    for modality in args.modalities:
        os.makedirs(os.path.join(args.out_root, args.split, obj_id, FOLDERS[modality]), exist_ok=True)

    mesh = None
    octree = None
    for view, k, modality in todo:
        meta = sample_metadata(args.split, obj_id, view, k, modality, poses[view], mesh_file, provenance)
        if mesh is None:
            mesh = load_sample_mesh(meta, args.device)
            octree = sarsonar.build_octree(mesh)
        start = time.time()
        image = render_sample(meta, mesh, octree)  # (H,W)
        save_sample(image, meta, os.path.join(args.out_root, args.split, obj_id, FOLDERS[modality]))
        seconds[modality] += time.time() - start
    return len(todo), len(views), n_all_views, seconds


# ---------------------------------------------------------------------------- checking

def check_images(args, obj_ids, n_check):
    '''
    Re-render n_check finished images, picked at random from obj_ids, from their .json files
    alone and compare them with their .png files.

    outputs:
        worst (int): the largest pixel difference found, 0 if every image re-rendered identically
    '''
    stems = []
    for obj_id in obj_ids:
        for modality in args.modalities:
            folder = os.path.join(args.out_root, args.split, obj_id, FOLDERS[modality])
            if os.path.isdir(folder):
                stems += [os.path.join(folder, name[:-5]) for name in sorted(os.listdir(folder))
                          if name.endswith('.json')]
    assert stems, 'no finished images to check'
    random.Random(0).shuffle(stems)
    worst = 0
    for stem in stems[:n_check]:
        with open(stem + '.json') as f:
            meta = json.load(f)
        mesh = load_sample_mesh(meta, args.device)
        gray = to_gray(render_sample(meta, mesh, sarsonar.build_octree(mesh)), meta)  # (H,W) uint8
        with Image.open(stem + '.png') as png:
            saved = np.asarray(png)  # (H,W) uint8
        diff = int(np.abs(gray.astype(np.int16) - saved.astype(np.int16)).max())
        worst = max(worst, diff)
        print('check %s: %s, max pixel difference %d' % (stem, 'identical' if diff == 0 else 'DIFFERS', diff),
              flush=True)
    return worst


# ---------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-split', default='cars_train', choices=SPLITS, help='srncars split (default: cars_train)')
    parser.add_argument('-srncars_dir', default=DEFAULT_SRN_CARS_DIR,
                        help='srncars root holding the splits, $SRN_CARS_DIR if set (default: %(default)s)')
    parser.add_argument('-shapenet_dir', default=DEFAULT_SHAPENET_CARS_DIR,
                        help='ShapeNet cars synset, <obj_id>/models/model_normalized.obj per object, '
                             '$SHAPENET_CARS_DIR if set (default: %(default)s)')
    parser.add_argument('-out_root', default=None,
                        help='write the images under this root instead of -srncars_dir, with the '
                             'objects\' intrinsics.txt, pose/ and rgb/ linked in (default: -srncars_dir)')
    parser.add_argument('-samples_per_view', type=int, default=3,
                        help='images per in-band view and modality, each its own draw (default: 3)')
    parser.add_argument('-elevation_range', type=float, nargs=2, metavar=('MIN', 'MAX'),
                        default=(MIN_ELEVATION_DEG, MAX_ELEVATION_DEG),
                        help='render only views whose pose elevation is in [MIN, MAX] deg (default: %g %g)'
                             % (MIN_ELEVATION_DEG, MAX_ELEVATION_DEG))
    parser.add_argument('-modalities', nargs='+', choices=MODALITIES, default=list(MODALITIES),
                        help='modalities to render (default: both)')
    parser.add_argument('-num_chunks', type=int, default=1, help='processes the objects are split across (default: 1)')
    parser.add_argument('-chunk_id', type=int, default=0, help='this process\'s chunk, 0 .. num_chunks-1 (default: 0)')
    parser.add_argument('-objects', nargs='+', default=None, help='render only these object ids')
    parser.add_argument('-max_objects', type=int, default=None, help='stop after this many objects of the chunk')
    parser.add_argument('-max_views', type=int, default=None, help='render only the first this-many in-band views of each object')
    parser.add_argument('-overwrite', action='store_true', help='re-render images already on disk')
    parser.add_argument('-count', action='store_true',
                        help='render nothing: print "count: <split> <images left> ..." over every chunk and exit')
    parser.add_argument('-check', type=int, default=0, metavar='N',
                        help='render nothing: re-render N finished images of the chunk from their .json '
                             'files and compare them with their .png files')
    parser.add_argument('-device', default='cuda', help='torch device (default: cuda)')
    parser.add_argument('-verbose', action='store_true', help='log the renderers\' timing lines')
    args = parser.parse_args()
    args.out_root = args.srncars_dir if args.out_root is None else args.out_root
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format='%(message)s')

    lo, hi = args.elevation_range
    if not 0.0 < lo <= hi < 90.0:
        parser.error('-elevation_range must satisfy 0 < MIN <= MAX < 90: both ends of 0..90 are degenerate looks')
    if not 0 <= args.chunk_id < args.num_chunks:
        parser.error('-chunk_id must be in 0 .. num_chunks-1')
    if args.samples_per_view < 1:
        parser.error('-samples_per_view must be at least 1')

    split_dir = os.path.join(args.srncars_dir, args.split)
    obj_ids = sorted(args.objects or os.listdir(split_dir))
    # an object needs its poses to have views; one cars_test folder is empty
    empty = [obj_id for obj_id in obj_ids if not os.path.isdir(os.path.join(split_dir, obj_id, 'pose'))]
    obj_ids = [obj_id for obj_id in obj_ids if obj_id not in empty]
    fingerprint = zlib.crc32('\n'.join(obj_ids).encode()) & 0xffffffff

    def chunk_objects(chunk_id):
        chunk = [str(obj_id) for obj_id in np.array_split(np.array(obj_ids), args.num_chunks)[chunk_id]]
        return chunk if args.max_objects is None else chunk[:args.max_objects]

    if args.count:
        n_images, n_views, n_objects = 0, 0, 0
        for chunk_id in range(args.num_chunks):
            for obj_id in chunk_objects(chunk_id):
                views, _, todo, _ = plan_object(args, obj_id)
                n_images += len(todo)
                n_views += len(views)
                n_objects += 1
        print('count: %s %d images left to render, of %d in-band views x %d samples x %d modalities over %d objects'
              % (args.split, n_images, n_views, args.samples_per_view, len(args.modalities), n_objects))
        return

    chunk = chunk_objects(args.chunk_id)
    if args.check:
        worst = check_images(args, chunk, args.check)
        print('check: max pixel difference %d over %d images' % (worst, args.check))
        sys.exit(0 if worst == 0 else 1)
    if not chunk:
        print('%s: chunk %d/%d is empty, nothing to do' % (args.split, args.chunk_id, args.num_chunks))
        return

    provenance = simulator_provenance()
    print('%s: chunk %d/%d, %d of %d objects, %s .. %s (object list crc32 %08x, must match on every machine of a run)'
          % (args.split, args.chunk_id, args.num_chunks, len(chunk), len(obj_ids), chunk[0], chunk[-1], fingerprint))
    if empty:
        print('skipping %d objects with no pose folder: %s' % (len(empty), ' '.join(empty)))
    print('writing %s per object under %s, %d per view at elevation %g..%g deg; settings %s; simulator %s'
          % (', '.join(FOLDERS[m] + '/' for m in args.modalities), args.out_root, args.samples_per_view,
             lo, hi, ', '.join('%s %s' % (m, config_hash(m)) for m in args.modalities), provenance), flush=True)

    start = time.time()
    total, failed = 0, []
    for i, obj_id in enumerate(chunk):
        t_object = time.time()
        # one bad object (a malformed mesh, an OOM) costs that object rather than the chunk; its
        # images stay unrendered, so a rerun retries it
        try:
            n_images, n_views, n_all_views, seconds = render_object(args, obj_id, provenance)
        except Exception as exception:  # noqa: BLE001
            failed.append(obj_id)
            print('chunk %d/%d: %d/%d objects -- %s FAILED: %s: %s'
                  % (args.chunk_id, args.num_chunks, i + 1, len(chunk), obj_id, type(exception).__name__, exception),
                  flush=True)
            torch.cuda.empty_cache()
            continue
        total += n_images
        elapsed = time.time() - start
        print('chunk %d/%d: %d/%d objects (%.1f%%) -- %s: %d images of %d/%d views in band in %.1f s (%s) -- '
              '%.2f h elapsed, %.2f h left'
              % (args.chunk_id, args.num_chunks, i + 1, len(chunk), 100 * (i + 1) / len(chunk), obj_id, n_images,
                 n_views, n_all_views, time.time() - t_object,
                 ', '.join('%s %.1f s' % (m, s) for m, s in seconds.items()),
                 elapsed / 3600, elapsed / (i + 1) * (len(chunk) - i - 1) / 3600), flush=True)

    print('chunk %d/%d done: %d images over %d objects in %.2f h'
          % (args.chunk_id, args.num_chunks, total, len(chunk), (time.time() - start) / 3600))
    if failed:
        print('%d objects failed and were left unrendered, rerun the chunk to retry them:\n  %s'
              % (len(failed), '\n  '.join(failed)))
        sys.exit(1)


if __name__ == '__main__':
    main()
