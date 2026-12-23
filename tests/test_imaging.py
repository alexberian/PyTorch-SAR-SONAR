'''Coherent and magnitude back projection.'''
import warnings

import numpy as np
import pytest
import torch

import sarsonar
from sarsonar.imaging import projected_CBP
from sarsonar.sar import generate_trajectory
from sarsonar.signals import interpolate_signal
from conftest import SPHERE

WAVELENGTH = 0.1
SMALL = dict(num_pulses=8, n_ray_width=32, n_ray_height=32, image_width=32, image_height=32)


def _image_point(target, spatial_fs, interpolation, device, coherent=True, waveform='gaussian', pixels=161):
    '''A point scatterer at target, planar wavefront, over the default 135 deg linear aperture.'''
    pose = sarsonar.pose_matrix(20.0, 40.0, 1.3, device=device).reshape(1, 4, 4)
    trajectory, _, azimuth = generate_trajectory(pose, 'linear', 256, 135)
    distance = trajectory[0].norm(dim=-1)                                              # (P,)
    target = torch.tensor(target, dtype=trajectory.dtype, device=device)
    one_way = distance - (trajectory[0] / distance[:, None]) @ target                  # (P,)
    energy = torch.exp(4j * np.pi * one_way / WAVELENGTH)
    pulses = [interpolate_signal(one_way[p].reshape(1, 1), energy[p].reshape(1, 1), 1.4, distance[p].reshape(1),
                                 spatial_bw=30, spatial_fs=spatial_fs, waveform=waveform)
              for p in range(len(distance))]
    signals, sample_z = (torch.stack([pulse[i][0] for pulse in pulses])[None] for i in (0, 1))
    image = projected_CBP(signals if coherent else signals.abs(), sample_z, trajectory, spatial_fs,
                          image_plane_rotation_deg=azimuth + 90, image_width=pixels, image_height=pixels,
                          image_plane_width=1.2, image_plane_height=1.2, batch_size=4096,
                          coherent_integration=coherent, wavelength=WAVELENGTH,
                          signal_interpolation=interpolation)[0]
    return image / image.max(), azimuth


@pytest.mark.parametrize('interpolation, max_error', [('bilinear', 0.1), ('sinc', 0.01)])
def test_coherent_cbp_at_default_sample_rate(device, interpolation, max_error):
    # F_s = 60 is below B_s + 4/wavelength = 70, where removing the carrier from the samples aliases.
    # the sinc waveform is band-limited, so its samples at 60 lose nothing against the reference's
    target = (0.3, -0.3, 0.0)
    reference, _ = _image_point(target, 960, 'bilinear', device, waveform='sinc')
    image, _ = _image_point(target, 60, interpolation, device, waveform='sinc')
    assert (image - reference).norm() / reference.norm() < max_error


def test_coherent_cbp_peak_and_resolution(device):
    target = (0.15, -0.3, 0.0)
    image, azimuth = _image_point(target, 60, 'bilinear', device)
    magnitude, _ = _image_point(target, 60, 'bilinear', device, coherent=False)
    pixels = image.shape[0]
    rotation = np.radians(float(azimuth[0]) + 90)
    x = np.cos(rotation) * target[0] + np.sin(rotation) * target[1]
    y = -np.sin(rotation) * target[0] + np.cos(rotation) * target[1]
    row, col = divmod(int(image.argmax()), pixels)
    assert abs(col - (x / 1.2 + 0.5) * (pixels - 1)) <= 1
    assert abs(row - (0.5 - y / 1.2) * (pixels - 1)) <= 1
    # the synthetic aperture's phase sharpens the mainlobe
    assert (image > 0.5).sum() < (magnitude > 0.5).sum()


def test_sar_default_is_coherent(device):
    mesh = sarsonar.load_mesh(SPHERE, device=device)
    pose = sarsonar.pose_matrix(20.0, 40.0, 1.3, device=device).reshape(1, 4, 4)
    default, pulses = sarsonar.sar_image(mesh, pose, return_pulses=True, **SMALL)
    assert pulses['signals'].is_complex()
    assert torch.equal(default, sarsonar.sar_image(mesh, pose, use_sig_magnitude=False, **SMALL))
    assert not torch.equal(default, sarsonar.sar_image(mesh, pose, use_sig_magnitude=True, **SMALL))


def test_sar_without_wavelength_uses_magnitudes(device):
    mesh = sarsonar.load_mesh(SPHERE, device=device)
    pose = sarsonar.pose_matrix(20.0, 40.0, 1.3, device=device).reshape(1, 4, 4)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        default = sarsonar.sar_image(mesh, pose, wavelength=None, **SMALL)
    assert torch.equal(default, sarsonar.sar_image(mesh, pose, wavelength=None, use_sig_magnitude=True, **SMALL))
