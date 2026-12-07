"""Every row of the rule table (D43-D44) on hand-made evidence records. Needs config/thresholds.toml (cadeval.calibrate)."""
import copy
import random
import unittest

from cadcheck.classify import ABSENT, NOT_VISIBLE, PRESENT, UNCERTAIN, decide
from cadcheck.config import load_config

CFG = load_config()
THR_P, THR_A = vars(CFG.thr.pres), vars(CFG.thr.abs)


def ev(**kw):
    e = {"visible": True, "surface": True, "m2_reason": "", "align_boundary": False, "align_prom": 0.5, "inhom": 0.1, "sat": 0.0,
         "cues": {"dL": 6.0, "log_grad_ratio": 1.5, "dark_frac": 0.0, "hist_dist": 0.4, "dChroma": 0.5},
         "p": 0.024, "shift_norm": 1.0, "r_win": 10.0, "hist_change": 0.05, "theta": 0.0, "gain": 0.0}
    e.update(kw)
    return e


def cues(**kw):
    c = ev()["cues"]; c.update(kw); return c


class NoReference(unittest.TestCase):
    def test_not_visible(self):
        self.assertEqual(decide({"visible": False}, "noref", CFG)["status"], NOT_VISIBLE)

    def test_gates(self):
        for kw, code in ((dict(surface=False), "NO_SURFACE_REFERENCE"), (dict(m2_reason="CORE_TOO_SMALL"), "TINY_ROI"),
                         (dict(align_boundary=True), "WEAK_ALIGNMENT"), (dict(align_prom=0.0), "WEAK_ALIGNMENT"),
                         (dict(inhom=0.99), "ANNULUS_INHOMOGENEOUS"), (dict(sat=0.9), "SATURATED")):
            d = decide(ev(**kw), "noref", CFG)
            self.assertEqual(d["status"], UNCERTAIN); self.assertIn(code, d["reasons"])

    def test_null_unavailable_is_uncertain_not_absent(self):
        # D31/D49: surface reference exists but the M3 null could not be built (p = nan): no M3 evidence, never ABSENT.
        for path in ("noref", "reference"):
            d = decide(ev(p=float("nan"), cues=cues(log_grad_ratio=-0.30)), path, CFG)
            self.assertEqual(d["status"], UNCERTAIN); self.assertIn("NULL_UNAVAILABLE", d["reasons"])
        d = decide(ev(surface=False, p=float("nan")), "noref", CFG)
        self.assertNotIn("NULL_UNAVAILABLE", d["reasons"])  # no surface => NO_SURFACE_REFERENCE only

    def test_rule2_present(self):
        d = decide(ev(), "noref", CFG)
        self.assertEqual((d["status"], d["trace"][-1]), (PRESENT, "rule 2"))

    def test_rule3_window_edge_blocks_present_only(self):
        d = decide(ev(shift_norm=9.5), "noref", CFG)
        self.assertEqual((d["status"], d["reasons"]), (UNCERTAIN, ["WINDOW_EDGE"]))
        gone = decide(ev(shift_norm=9.5, p=0.5, cues=cues(log_grad_ratio=THR_A["log_grad_ratio"] - 1)), "noref", CFG)
        self.assertEqual(gone["status"], ABSENT)          # window edge does not block ABSENT

    def test_rule4_support_contradicted_d39(self):
        d = decide(ev(cues=cues(dL=THR_P["dL"] - 1)), "noref", CFG)
        self.assertEqual(d["status"], UNCERTAIN); self.assertIn("dL", d["reasons"])

    def test_rule5_anomaly_uncertain_never_absent_d41(self):
        d = decide(ev(p=0.5, cues=cues(hist_dist=THR_P["hist_dist"] + 0.1)), "noref", CFG)
        self.assertEqual((d["status"], d["trace"][-1]), (UNCERTAIN, "rule 5"))

    def test_rule6_absent(self):
        d = decide(ev(p=0.5, cues=cues(log_grad_ratio=THR_A["log_grad_ratio"] - 1)), "noref", CFG)
        self.assertEqual((d["status"], d["trace"][-1]), (ABSENT, "rule 6"))

    def test_rule7_inconclusive(self):
        d = decide(ev(p=0.5), "noref", CFG)
        self.assertEqual((d["status"], d["trace"][-1]), (UNCERTAIN, "rule 7"))

    def test_never_overwritten_and_four_statuses(self):
        rng = random.Random(1)
        for _ in range(500):
            e = ev(p=rng.choice([0.024, 0.2, 0.9]), shift_norm=rng.uniform(0, 12), hist_change=rng.random(),
                   cues={"dL": rng.uniform(-20, 20), "log_grad_ratio": rng.uniform(-4, 4), "dark_frac": rng.random(),
                         "hist_dist": rng.random(), "dChroma": rng.uniform(-5, 40)})
            d = decide(e, "noref", CFG)
            self.assertIn(d["status"], (PRESENT, ABSENT, UNCERTAIN))
            self.assertNotIn("OVERWRITTEN", d["reasons"])
            self.assertNotIn("ORIENTATION_CHANGED", d["flags"])       # pose is a reference-path measurement


class Reference(unittest.TestCase):
    CH = CFG.thr.hist_change + 0.2

    def test_unchanged_present(self):
        d = decide(ev(), "reference", CFG)
        self.assertEqual((d["status"], d["trace"][-1]), (PRESENT, "ref rule 2"))

    def test_rotation_flag_from_pose_not_m3(self):
        d = decide(ev(theta=-20.0, gain=0.3), "reference", CFG)
        self.assertEqual(d["status"], PRESENT); self.assertIn("ORIENTATION_CHANGED", d["flags"])
        self.assertNotIn("ORIENTATION_CHANGED", decide(ev(theta=-3.0, gain=0.3), "reference", CFG)["flags"])

    def test_unchanged_but_surface_like_uncertain(self):
        d = decide(ev(p=0.5, cues=cues(log_grad_ratio=THR_A["log_grad_ratio"] - 1)), "reference", CFG)
        self.assertEqual((d["status"], d["trace"][-1]), (UNCERTAIN, "ref rule 3"))

    def test_changed_with_support_uncertain_r6(self):
        d = decide(ev(hist_change=self.CH), "reference", CFG)
        self.assertEqual((d["status"], d["trace"][-1]), (UNCERTAIN, "ref rule 4"))

    def test_overwritten_only_in_reference_path(self):
        d = decide(ev(hist_change=self.CH, p=0.5, cues=cues(hist_dist=THR_P["hist_dist"] + 0.1)), "reference", CFG)
        self.assertEqual((d["status"], d["reasons"][0]), (ABSENT, "OVERWRITTEN"))

    def test_replaced_by_surface(self):
        d = decide(ev(hist_change=self.CH, p=0.5, cues=cues(log_grad_ratio=THR_A["log_grad_ratio"] - 1)), "reference", CFG)
        self.assertEqual((d["status"], d["reasons"][0]), (ABSENT, "REPLACED_BY_SURFACE"))

    def test_changed_inconclusive(self):
        d = decide(ev(hist_change=self.CH, p=0.5), "reference", CFG)
        self.assertEqual((d["status"], d["trace"][-1]), (UNCERTAIN, "ref rule 7"))


if __name__ == "__main__":
    unittest.main()
