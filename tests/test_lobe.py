'''The directional lobe's normalizing polynomial, one per alpha.'''
import json

import numpy as np
import pytest
import torch

from sarsonar import lobe


def test_published_alpha_5_polynomial():
    # the paper's f_5,poly; refitting it would move every result
    with open(lobe.POLYNOMIALS_PATH) as f:
        assert json.load(f)['5'] == [1.46792856, 1.81188202]
    assert lobe.polynomial_coefficients([5.0]) == [[1.46792856, 1.81188202]]


@pytest.mark.parametrize('alpha', [0.0, 1.0, 5.0, 100.0])
def test_lobe_integral_closed_forms(alpha):
    # grazing: half the whole-sphere integral 8 pi / (alpha + 2); normal: the lobe cut at 90 deg off the ray
    grazing, normal = lobe.lobe_integral(alpha, [0.0, 1.0])
    np.testing.assert_allclose(grazing, 4 * np.pi / (alpha + 2), rtol=1e-6)
    np.testing.assert_allclose(normal, 8 * np.pi / (alpha + 2) * (1 - 0.5 ** (alpha / 2 + 1)), rtol=1e-4)


def test_shipped_polynomials_within_max_error():
    x = np.linspace(0, 1, 1001)
    with open(lobe.POLYNOMIALS_PATH) as f:
        table = json.load(f)
    for key, coefficients in table.items():
        error = np.abs(lobe.polyval_float32(coefficients, x) / lobe.lobe_integral(float(key), x) - 1).max()
        assert error <= lobe.MAX_REL_ERROR, (key, error)


@pytest.mark.parametrize('alpha', [0.2, 20.0])
def test_fit_polynomial(alpha):
    coefficients, error = lobe.fit_polynomial(alpha)
    assert error <= lobe.MAX_REL_ERROR
    x = np.linspace(0, 1, 777)  # off the fitting grid
    assert np.abs(lobe.polyval_float32(coefficients, x) / lobe.lobe_integral(alpha, x) - 1).max() <= lobe.MAX_REL_ERROR


def test_missing_alpha_fitted_in_memory_only():
    with open(lobe.POLYNOMIALS_PATH, 'rb') as f:
        before = f.read()
    five, new = lobe.polynomial_coefficients([5.0, 2.75])
    assert five == [1.46792856, 1.81188202]
    assert new == lobe.fit_polynomial(2.75)[0]
    with open(lobe.POLYNOMIALS_PATH, 'rb') as f:
        assert f.read() == before


def test_face_polynomials_pad_orders():
    materials = torch.tensor([[1, 0, 1, 0, 0, 5.0], [1, 0, 1, 0, 0, 100.0], [1, 0, 1, 0, 0, 5.0]])
    table = lobe.face_polynomials(materials)
    five, hundred = lobe.polynomial_coefficients([5.0, 100.0])
    assert table.shape == (3, len(hundred))
    x = torch.tensor([0.1, 0.5, 0.9])
    want = [np.polyval(five, 0.1), np.polyval(hundred, 0.5), np.polyval(five, 0.9)]
    np.testing.assert_allclose(lobe.evaluate_polynomials(table, x).numpy(), want, rtol=1e-6)


def test_with_alpha():
    assert lobe.with_alpha(torch.ones(4, 5))[:, 5].tolist() == [5.0] * 4
    six = torch.rand(4, 6)
    assert lobe.with_alpha(six) is six
    with pytest.raises(ValueError):
        lobe.with_alpha(torch.ones(4, 7))
