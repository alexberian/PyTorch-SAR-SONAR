'''
Figure "angular response": the directional lobe cos(theta/2)^alpha for several alpha (a), and the
hemisphere integral that normalizes it, against the reflected ray's elevation e_r (b) and against
u_r . n (c). Writes figures/angular_response/{angular_response,total_returned_energy_el,
total_returned_energy_dot}.png and prints the linear fit the paper quotes for alpha 5.

The integral here is the Riemann sum the published f_5,poly was fitted to;
sarsonar.lobe.lobe_integral is the exact version every other alpha's polynomial is fitted to.

    python alpha_scattering.py                  the paper's panels
    python alpha_scattering.py -alphas 20 100   each alpha's polynomial against the integral
'''
import argparse

import numpy as np
from matplotlib import pyplot as plt

from sarsonar.lobe import MAX_REL_ERROR, lobe_integral, polynomial_coefficients, polyval_float32

from common import figures_path

# the panels share a height and margins so they line up as (a) (b) (c) in one row
PAPER_PANEL_RC = {'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5}
PAPER_PANEL_HEIGHT_IN = 2.0
LOBE_INTEGRAL_YLABEL = '$\\oiint_H \\cos(\\theta/2)^\\alpha \\, d\\Omega$'


def _paper_panel(width_in, left_in, right_in, bottom_in=0.4, top_in=0.08):
    '''Figure with one axes placed in inches, so panels of different width keep the same axes height.'''
    fig = plt.figure(figsize=(width_in, PAPER_PANEL_HEIGHT_IN))
    ax = fig.add_axes([left_in / width_in, bottom_in / PAPER_PANEL_HEIGHT_IN,
                       (width_in - left_in - right_in) / width_in,
                       (PAPER_PANEL_HEIGHT_IN - bottom_in - top_in) / PAPER_PANEL_HEIGHT_IN])
    return fig, ax


def plot_angular_response(path, alphas=(.2, .5, 1, 2, 5, 10, 20, 50, 100), chosen_alpha=5):
    '''The lobe cos(theta/2)^alpha vs the angle theta between the reflected ray and the line of sight (a).'''
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm, ListedColormap

    theta_deg = np.linspace(0, 180, 1000)
    theta = theta_deg * np.pi / 180
    colors = list(plt.cm.Blues(np.linspace(0.35, 1.0, len(alphas))))  # light = wide lobe, dark = narrow
    colors[list(alphas).index(chosen_alpha)] = plt.matplotlib.colors.to_rgba('tab:orange')

    with plt.rc_context(PAPER_PANEL_RC):
        fig, ax = _paper_panel(2.35, left_in=0.52, right_in=0.5)
        for alpha, color in zip(alphas, colors):
            chosen = alpha == chosen_alpha
            ax.plot(theta_deg, np.cos(theta / 2) ** alpha, color=color, lw=1.8 if chosen else 1.1, zorder=3 if chosen else 2)
        ax.set_xlabel('$\\theta$ (degrees)')
        ax.set_ylabel('$\\cos(\\theta/2)^\\alpha$')
        ax.set_xlim(0, 180)
        ax.set_ylim(0, 1.02)
        ax.set_xticks(np.arange(0, 181, 45))
        ax.grid(alpha=0.3)

        # discrete colorbar as the alpha legend, one cell per curve
        pos = ax.get_position()
        cax = fig.add_axes([pos.x1 + 0.06 / 2.35, pos.y0, 0.07 / 2.35, pos.height])
        sm = ScalarMappable(norm=BoundaryNorm(np.arange(len(alphas) + 1), len(alphas)), cmap=ListedColormap(colors))
        cb = fig.colorbar(sm, cax=cax, ticks=np.arange(len(alphas)) + 0.5)
        cb.set_ticklabels(['%g' % a for a in alphas])
        cb.ax.tick_params(which='both', length=0, labelsize=6.5)
        cb.ax.minorticks_off()
        cb.set_label('$\\alpha$', labelpad=1)
        fig.savefig(path, dpi=300)
    plt.close(fig)
    print('saved %s' % path)


def directional_lobe_integral(alpha, n_numer=1000, n_r=100):
    '''
    Riemann sum of the hemisphere integral of cos(theta/2)^alpha d Omega at n_r reflected-ray elevations e_r.

    outputs:
        el_r (n_r,): e_r in radians, measured up from the surface
        total_energy (n_r,): the integral at each e_r
    '''
    az = np.linspace(0, 2 * np.pi, n_numer).reshape(-1, 1, 1)  # (n_numer,1,1)
    el = np.linspace(0, np.pi / 2, n_numer).reshape(1, -1, 1)  # (1,n_numer,1)

    # the azimuth of the reflected ray doesn't matter, so fix it and sweep its elevation
    az_r = 0
    el_r = np.linspace(0, np.pi / 2, n_r).reshape(1, 1, -1)    # (1,1,n_r)

    def vec(azimuth, elevation):
        x = np.cos(elevation) * np.cos(azimuth)
        y = np.cos(elevation) * np.sin(azimuth)
        z = np.sin(elevation) + np.zeros_like(azimuth)  # zeros broadcast z to x's shape
        return np.stack((x, y, z), axis=-1)

    # (n_r,), each tiny rectangle weighted by its width
    total_energy = np.sum(
        np.sum(
            np.sqrt((1 + np.sum(vec(az, el) * vec(az_r, el_r), axis=-1)) / 2) ** alpha * np.cos(el),  # (n_numer,n_numer,n_r)
            axis=0,
        ),
        axis=0,
    ) * (2 * np.pi / n_numer) * (np.pi / 2 / n_numer)
    return el_r[0, 0, :], total_energy


def directional_scattering_paper_figure(alpha=5):
    '''The three panels: (a) the lobe for several alpha, (b) the lobe integral vs e_r, (c) the same vs u_r . n.'''
    plot_angular_response(figures_path('angular_response', 'angular_response.png'), chosen_alpha=alpha)
    el_r, total_energy = directional_lobe_integral(alpha)
    for name, x, xlabel, xticks in [('total_returned_energy_el', np.degrees(el_r), '$e_r$ (degrees)', np.arange(0, 91, 30)),
                                    ('total_returned_energy_dot', np.sin(el_r), '$\\vec{u}_r \\cdot \\vec{n}$', np.arange(0, 1.01, 0.5))]:
        with plt.rc_context(PAPER_PANEL_RC):
            fig, ax = _paper_panel(2.0, left_in=0.55, right_in=0.15)
            ax.plot(x, total_energy, color='tab:orange', lw=1.8)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(LOBE_INTEGRAL_YLABEL)
            ax.set_xlim(x[0], x[-1])
            ax.set_xticks(xticks)
            ax.grid(alpha=0.3)
            path = figures_path('angular_response', name + '.png')
            fig.savefig(path, dpi=300)
        plt.close(fig)
        print('saved %s' % path)

    # linear fit quality, quoted in the paper text
    coeffs = np.polyfit(np.sin(el_r), total_energy, 1)
    rel_err = np.abs(np.polyval(coeffs, np.sin(el_r)) / total_energy - 1)
    print('alpha %g: integral %.3f..%.3f, linear fit %s, max rel err %.2f%%'
          % (alpha, total_energy.min(), total_energy.max(), coeffs, 100 * rel_err.max()))


def plot_polynomial_fits(alphas):
    '''Each alpha's f_alpha,poly against lobe_integral (left), and its relative error (right).'''
    x = np.linspace(0, 1, 1001)
    fig, (ax_value, ax_error) = plt.subplots(1, 2, figsize=(10, 4))
    for alpha, coefficients in zip(alphas, polynomial_coefficients(alphas)):
        integral = lobe_integral(alpha, x)
        polynomial = polyval_float32(coefficients, x)
        error = 100 * (polynomial / integral - 1)
        line, = ax_value.plot(x, integral, label='$\\alpha$ = %g, order %d' % (alpha, len(coefficients) - 1))
        ax_value.plot(x, polynomial, '--', color=line.get_color())
        ax_error.plot(x, error, color=line.get_color())
        print('alpha %g: order %d, max error %.3f%%, coefficients %s'
              % (alpha, len(coefficients) - 1, np.abs(error).max(), coefficients))
    ax_value.set_yscale('log')
    ax_value.set_ylabel(LOBE_INTEGRAL_YLABEL + ' (solid), polynomial (dashed)')
    ax_value.legend()
    for limit in (-100 * MAX_REL_ERROR, 100 * MAX_REL_ERROR):
        ax_error.axhline(limit, color='k', ls=':', lw=1)
    ax_error.set_ylabel('polynomial error (%)')
    for ax in (ax_value, ax_error):
        ax.set_xlabel('$\\vec{u}_r \\cdot \\vec{n}$')
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.3)
    path = figures_path('angular_response', 'alpha_polynomial_fits.png')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print('saved %s' % path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.strip().split('\n\n')[0])
    parser.add_argument('-alphas', type=float, nargs='+',
                        help='plot these alphas\' polynomials against the integral, fitting any the package lacks')
    args = parser.parse_args()
    if args.alphas:
        plot_polynomial_fits(args.alphas)
    else:
        directional_scattering_paper_figure(alpha=5)
