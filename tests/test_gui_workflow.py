import unittest
from gui.workflow import parse_settings, fmt


class WorkflowTests(unittest.TestCase):
    def test_parse_blank_and_zero(self):
        raw = {'vg4':{'theta_r':{'fixed':'0','upper':'','initial':None}},
               'vg5':{'n':{'initial':'2'}}}
        self.assertEqual(parse_settings(raw,['vg4']), {'vg4':{'theta_r':{'fixed':0.0}}})

    def test_parse_rejects_nonfinite(self):
        for invalid in ['not a number','nan','inf','-inf']:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_settings({'vg4':{'n':{'initial':invalid}}},['vg4'])

    def test_format(self):
        self.assertEqual(fmt(None), '—')
        self.assertEqual(fmt(float('nan')), '—')
        self.assertEqual(fmt(0.0), '0')
        self.assertEqual(fmt(True), '成功')
