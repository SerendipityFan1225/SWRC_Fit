"""Regression tests for physical parameter settings (pytest/unittest compatible)."""

import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from models import registry
from core.fitting import fit_model
from core.parameters import ParameterSetting, build_parameter_space, describe_parameters


H = np.r_[0., np.logspace(-1, 5, 40)]
THETA = .05 + .4 / np.sqrt(1 + (.01 * H) ** 2)


class ParameterTests(unittest.TestCase):
    def test_unconstrained_regression(self):
        r = fit_model('vg4', H, THETA)
        self.assertEqual(r.metrics['n_params'], 4)
        self.assertLess(r.metrics['RMSE'], 1e-6)
        self.assertEqual(r.fixed_parameters, {})

    def test_fixed_theta_s_all_ten_models(self):
        for model in registry.list_models():
            with self.subTest(model=model.model_id):
                r = fit_model(model.model_id, H, THETA, n_starts=4,
                              parameter_settings={'theta_s': {'fixed': .45}})
                self.assertTrue(r.success)
                self.assertEqual(r.parameters['theta_s'], .45)
                self.assertEqual(r.metrics['n_params'], len(model.parameter_specs)-1)
                self.assertEqual(r.fixed_parameters, {'theta_s': .45})

    def test_fixed_theta_r_and_custom_bounds(self):
        r = fit_model('vg4', H, THETA, parameter_settings={
            'theta_r': ParameterSetting(fixed=.05),
            'theta_s': {'lower': .42, 'upper': .48, 'initial': .46},
            'alpha': {'lower': .005, 'upper': .02, 'initial': .009},
            'n': {'lower': 1.5, 'upper': 3.0, 'initial': 2.1},
        })
        self.assertEqual(r.parameters['theta_r'], .05)
        self.assertEqual(r.metrics['n_params'], 3)
        self.assertLess(r.metrics['RMSE'], 1e-6)
        self.assertTrue(.42 <= r.parameters['theta_s'] <= .48)
        self.assertTrue(.005 <= r.parameters['alpha'] <= .02)
        self.assertTrue(1.5 <= r.parameters['n'] <= 3)

    def test_all_fixed_direct_evaluation(self):
        p = dict(theta_s=.45, theta_r=.05, alpha=.01, n=2.)
        r = fit_model('vg4', [0.], [.45], parameter_settings={
            key: {'fixed': value} for key, value in p.items()})
        self.assertEqual(r.parameters, p)
        self.assertEqual(r.metrics['n_params'], 0)
        self.assertEqual(r.nfev, 0)
        self.assertEqual(r.n_starts, 0)

    def test_equal_bounds_count_as_fixed(self):
        r = fit_model('vg4', H, THETA, parameter_settings={
            'theta_s': {'lower': .45, 'upper': .45}})
        self.assertEqual(r.parameters['theta_s'], .45)
        self.assertEqual(r.metrics['n_params'], 3)

    def test_all_model_boundary_combinations(self):
        for model in registry.list_models():
            with self.subTest(model=model.model_id):
                space = build_parameter_space(model, H, THETA, {})
                for x in itertools.product([0., 1.], repeat=len(space.free_names)):
                    p = space.decode(x)
                    model.validate_parameters(p)
                    self.assertTrue(np.all(np.isfinite(model.evaluate(H, p))))

    def test_coupled_fixed_boundaries(self):
        for model_id, setting in [
            ('vg4', {'theta_r': {'fixed': .39}}),
            ('durner', {'alpha2': {'fixed': .1}}),
            ('durner', {'alpha1': {'fixed': .001}}),
            ('seki', {'h_m1': {'fixed': 1000.}}),
            ('seki', {'h_m2': {'fixed': 1.}}),
            ('rn', {'h_0': {'fixed': 100000.}}),
            ('rn', {'lambda': {'fixed': .1}}),
        ]:
            with self.subTest(model=model_id, setting=setting):
                model = registry.get(model_id)
                space = build_parameter_space(model, H, THETA, setting)
                for x in itertools.product([0., 1.], repeat=len(space.free_names)):
                    p = space.decode(x)
                    model.validate_parameters(p)
                    for key, control in setting.items():
                        self.assertEqual(p[key], control['fixed'])

    def test_invalid_constraints(self):
        cases = [
            ('vg4', {'unknown': {'fixed': 1.}}),
            ('vg4', {'theta_s': {'fixed': 1.2}}),
            ('vg4', {'theta_r': {'fixed': .5}, 'theta_s': {'fixed': .4}}),
            ('vg4', {'alpha': {'lower': .1, 'upper': .01}}),
            ('vg4', {'alpha': {'initial': np.nan}}),
            ('vg4', {'n': {'fixed': 1.0}}),
            ('vg4', {'theta_s': {'initial': .5, 'fixed': .4}}),
            ('durner', {'alpha1': {'fixed': .01}, 'alpha2': {'fixed': .1}}),
            ('seki', {'h_m1': {'fixed': 100.}, 'h_m2': {'fixed': 10.}}),
            ('rn', {'h_0': {'fixed': 1e5}, 'lambda': {'fixed': .05}}),
        ]
        for model_id, settings in cases:
            with self.subTest(model=model_id, settings=settings):
                with self.assertRaises(ValueError):
                    build_parameter_space(registry.get(model_id), H, THETA, settings)

    def test_parameter_editor_metadata(self):
        rows = describe_parameters('vg4', H, THETA, {'theta_s': {'fixed': .45}})
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]['name'], 'theta_s')
        self.assertEqual(rows[0]['initial'], .45)
        self.assertTrue(rows[0]['fixed'])
        self.assertTrue(rows[2]['unit'])

    def test_aicc_counts_only_free_parameters(self):
        r = fit_model('vg4', H, THETA + 1e-4*np.sin(np.arange(len(H))),
                      parameter_settings={'theta_s': {'fixed': .45}})
        self.assertEqual(r.metrics['n_params'], 3)
        k = 4  # includes estimated variance
        n = len(H)
        expected = n*np.log(r.metrics['SSE']/n) + 2*k + 2*k*(k+1)/(n-k-1)
        self.assertAlmostEqual(r.metrics['AICc'], expected, places=8)

    def test_initial_values_for_coupled_models(self):
        for model_id, name, value in [
            ('vg4', 'theta_r', .65),
            ('durner', 'alpha2', 10.),
            ('seki', 'h_m2', .01),
            ('rn', 'h_0', 1e5),
        ]:
            with self.subTest(model=model_id):
                space = build_parameter_space(registry.get(model_id), H, THETA,
                                              {name: {'initial': value}})
                p = space.decode(space.x0)
                self.assertTrue(np.isclose(p[name], value, rtol=1e-10, atol=1e-12))

    def test_comparison_parameter_settings(self):
        try:
            from core.data_io import load_swrc_data
        except ModuleNotFoundError as exc:
            if exc.name == 'core.data_io':
                self.skipTest('data_io.py not included in parameter source archive')
            raise
        from core.comparison import compare_models
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.csv'
            np.savetxt(path, np.column_stack((H, THETA * 100 / 1.5)), delimiter=',',
                       header='suction,water', comments='')
            data = load_swrc_data(path, 'suction', 'water',
                                  suction_type='total', suction_unit='kPa',
                                  water_content_kind='gravimetric_percent',
                                  dry_density=1.5)
            comparison = compare_models(data, ['vg4', 'vg5'], n_starts=4,
                parameter_settings={'vg4': {'theta_s': {'fixed': .45}}})
            self.assertEqual(comparison.n_successful, 2)
            self.assertEqual(comparison.entries[0].result.metrics['n_params'], 3)
            self.assertEqual(comparison.entries[0].result.parameters['theta_s'], .45)
            self.assertEqual(comparison.entries[1].result.metrics['n_params'], 5)
            bad = compare_models(data, ['vg4', 'vg5'], n_starts=2,
                parameter_settings={'vg4': {'theta_s': {'fixed': 1.2}}})
            self.assertEqual(bad.n_failed, 1)
            self.assertTrue(bad.entries[1].success)
            with self.assertRaises(ValueError):
                compare_models(data, ['vg4'], parameter_settings={'vg5': {}})


if __name__ == '__main__':
    unittest.main()
