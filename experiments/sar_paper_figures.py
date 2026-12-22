'''
The paper's spotlight SAR parameter sweeps: one stitched figure each, figures/sar_stitched_<name>.png.

    sphere_size            Figure "sphere size": a sphere shrinking against the resolution cell
    az_spread              Appendix: angular extent of the aperture
    num_pulse              Appendix: pulses per aperture
    snrdb                  Appendix: receiver noise
    trajectory_type        Appendix: linear vs circular aperture
    trajectory_noise_var   Appendix: sensor position error along the track
    cvdomes_ground_res_native_camry, cvdomes_ground_res_native_tacoma
                           Appendix "Ground Range Resolution": CVDomes cars at 10 cm, 1 ft and 2 ft,
                           one pixel per resolution cell; run convert_cvdomes.py first
    lobe_alpha             Appendix "Directional Lobe Exponent": alpha from 1 to 100 on every triangle

Every panel is config.json's sar_baseline with the swept keys changed, seeded alike so the noise
is the same draw.

    python sar_paper_figures.py                       # every sweep
    python sar_paper_figures.py az_spread snrdb       # just these
    python sar_paper_figures.py -replot               # restitch the saved panels
'''
import os

import numpy as np

from common import CVDOMES_DIR, SAR_BASELINE, SPHERE_OBJ, pose_az_el, sweep_main
from convert_cvdomes import cvdomes_ground_raidsa


def _sweeps():
    # angular extent of the aperture
    az_vals = np.linspace(0, 360, 5).tolist()
    az_spread = dict(
        vary={'azimuth_spread': az_vals},
        overrides={'trajectory_type': 'circular'},  # a linear track can't fly 180 deg or more
        titles=['Azimuth spread: %.0f deg' % a for a in az_vals],
    )

    # along-track sampling density
    pulse_vals = [2 ** k for k in range(3, 11)]  # 8 .. 1024
    num_pulse = dict(
        vary={'num_pulse': pulse_vals},
        titles=['Pulses: %d' % p for p in pulse_vals],
    )

    # additive receiver noise
    snr_db_vals = np.linspace(0, 22, 5).tolist()
    snrdb = dict(
        vary={'snr_db': snr_db_vals},
        titles=['SNR: %.1f dB' % s for s in snr_db_vals],
    )

    # linear vs circular at matched spreads, then the full circle only a circular track can fly
    trajectory_types = ['linear', 'circular', 'linear', 'circular', 'circular']
    trajectory_spreads = [45, 45, 135, 135, 360]
    trajectory_type = dict(
        vary={'trajectory_type': trajectory_types, 'azimuth_spread': trajectory_spreads},
        titles=['%s, %d deg' % (t.capitalize(), a) for t, a in zip(trajectory_types, trajectory_spreads)],
    )

    # sensor position error the imager doesn't know about
    noise_vals = [0] + (10 ** np.linspace(-4, -2, 4, endpoint=True)).tolist()
    trajectory_noise_var = dict(
        vary={'trajectory_noise_var': noise_vals},
        titles=['Turbulence: %.2e' % v for v in noise_vals],
    )

    # a sphere, from the diagonal of a ShapeNet car down to well under a resolution cell
    scale_vals = [1 / 8, 1 / 16, 1 / 32, 1 / 64, 1 / 128]
    sphere_size = dict(
        vary={'mesh_scale': scale_vals},
        overrides={'override_obj_path': SPHERE_OBJ, 'make_ground': False},
        titles=['Scale: 1', 'Scale: 1/2', 'Scale: 1/4', 'Scale: 1/8', 'Scale: 1/16'],
    )

    sweeps = dict(sphere_size=sphere_size, az_spread=az_spread, num_pulse=num_pulse, snrdb=snrdb,
                  trajectory_type=trajectory_type, trajectory_noise_var=trajectory_noise_var)

    # CVDomes ground range resolution, one figure per car, at exactly 45 deg elevation where
    # B_s = 1/(ground res * cos(el)). The cars are scaled to 1 l = 5 m (tab:units), about ShapeNet
    # size, so the baseline's ray grid and region radius frame them as is
    cvdomes_el = 45
    meters_per_l = 5.0
    cvdomes_unit_m = 4.8 / 12.08  # the Camry .obj is 12.08 units long, 4.8 m
    ground_res_labels = ['10 cm', '1 ft', '2 ft']
    ground_res_l = [r / meters_per_l for r in (0.1, 0.3048, 0.6096)]
    ground_res_bw = [1 / (r * np.cos(np.deg2rad(cvdomes_el))) for r in ground_res_l]
    # one pixel per ground resolution cell. CBP's pixel centers are a linspace, so n pixels span n-1
    # cells; n keeps about the baseline's image plane
    native_px = [round(SAR_BASELINE['image_plane_width'] / r) + 1 for r in ground_res_l]
    native_plane = [(n - 1) * r for n, r in zip(native_px, ground_res_l)]
    base_az, _ = pose_az_el(SAR_BASELINE['obj_id'], SAR_BASELINE['pose_num'])
    for car in ('Camry_06212012', 'Tacoma_07092012'):
        car_name = car.split('_')[0]
        sweeps['cvdomes_ground_res_native_%s' % car_name.lower()] = dict(
            vary={'spatial_bw': ground_res_bw, 'spatial_fs': [2 * bw for bw in ground_res_bw],
                  'image_width': native_px, 'image_height': native_px,
                  'image_plane_width': native_plane, 'image_plane_height': native_plane},
            overrides={'override_obj_path': os.path.join(CVDOMES_DIR, car + '.obj'),  # its .mp loads with it
                       'mesh_scale': cvdomes_unit_m / meters_per_l,
                       'object_rotate_xyz': (90.0, 0.0, 90.0),  # as render_cvdomes.py
                       'ground_raidsa': cvdomes_ground_raidsa(),
                       'pose_num': None,
                       'azimuth_deg': base_az,
                       'elevation_deg': cvdomes_el,
                       'sensor_distance': 1.3,  # the srncars pose distance
                       'num_bounce': 3},
            titles=['%s, ground res: %s, %d x %d px' % (car_name, label, n, n)
                    for label, n in zip(ground_res_labels, native_px)],
        )
    # directional lobe exponent, 1 to 100 logarithmically, the same alpha on every triangle of the
    # car and the ground
    alpha_vals = np.logspace(0, 2, 6).tolist()
    sweeps['lobe_alpha'] = dict(
        vary={'obj_raidsa': [(*SAR_BASELINE['obj_raidsa'][:5], a) for a in alpha_vals],
              'ground_raidsa': [(*SAR_BASELINE['ground_raidsa'][:5], a) for a in alpha_vals]},
        titles=[r'$\alpha$: %.3g' % a for a in alpha_vals],
    )
    return sweeps


SWEEPS = _sweeps()

if __name__ == '__main__':
    sweep_main('sar', SWEEPS, __doc__.strip().split('\n\n')[0])
