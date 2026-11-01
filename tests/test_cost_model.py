"""独立手算夹具：错误单位、系数裁剪、训练误差冒充留出误差会失败。"""
import pytest
from trainerlab import cost_model as model


def test_exact_line_and_holdout():
    assert hasattr(model, 'fit_affine'), 'missing cost model'
    fit = model.fit_affine([(0, .0002), (1000, .000203), (10000, .00023)])
    assert fit['intercept_s'] == pytest.approx(.0002)
    assert fit['slope_s_per_byte'] == pytest.approx(3e-9)
    assert fit['physical_valid']
    good = model.evaluate(fit, [(5000, .000215), (20000, .00026)])
    assert good['rmse_s'] < 1e-12
    bad = model.evaluate(fit, [(5000, .002), (20000, .003)])
    assert bad['rmse_s'] > .001
    assert model.evaluate(fit, [(1, .1), (2, .1)])['r2'] is None


def test_negative_slope_is_not_silently_clamped():
    assert hasattr(model, 'fit_affine'), 'missing cost model'
    fit = model.fit_affine([(1, 3.), (2, 2.), (3, 1.)])
    assert fit['slope_s_per_byte'] == pytest.approx(-1.)
    assert not fit['physical_valid']
    with pytest.raises(ValueError):
        model.fit_affine([(1, 1.), (1, 2.)])
    with pytest.raises(ValueError):
        model.fit_affine([(1, 0.), (2, 2.)])


def test_paired_sign_test_ties_and_holm():
    assert hasattr(model, 'paired_summary'), 'missing paired comparison'
    positive = model.paired_summary([2.] * 6, [1.] * 6)
    assert positive['two_sided_p'] == pytest.approx(.03125)
    assert positive['median_difference_s'] == 1.
    tied = model.paired_summary([1., 1.], [1., 1.])
    assert tied['two_sided_p'] == 1.
    assert tied['nonzero_pairs'] == 0
    assert model.holm([.01, .04, .03]) == pytest.approx([.03, .06, .06])


def test_repeated_summary_keeps_spread():
    assert hasattr(model, 'summarize'), 'missing repeated measurements summary'
    row = model.summarize([1., 2., 3., 4.])
    assert row['median_s'] == 2.5
    assert row['min_s'] == 1.
    assert row['max_s'] == 4.
    assert row['q25_s'] < row['q75_s']
