"""CPU checks for appearance patience, guarded checkpoints, and LR floors."""
import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uni3r.v3_appearance_policy import (APPEARANCE_POLICY_CONTRACT, new_state,
    restored_appearance_state, update_state, reduced_learning_rates)
from uni3r.v3_selection import CAMERA_RAYS_CONTRACT


def baseline():
    view = dict(geometry=dict(median_aligned=dict(AbsRel=.1, **{"delta_1.25": .9})),
                semantics=dict(mIoU=.5))
    return dict(observed=copy.deepcopy(view), target=copy.deepcopy(view),
                target_rgb={"PSNR": 19., "SSIM": .64, "LPIPS-VGG": .33, "LPIPS-Alex": .24},
                aligned_pointcloud={"observed_reconstruction": {"CD_m": .1},
                                    "target": {"CD_m": .1}})


class AppearancePolicyTests(unittest.TestCase):
    def test_semantic_drop_does_not_decay_appearance(self):
        result = baseline()
        result["target_rgb"]["PSNR"] += 1
        result["target"]["semantics"]["mIoU"] -= .03
        state = new_state(baseline())
        before = copy.deepcopy(state)
        updated, action = update_state(state, result, 500)
        self.assertEqual(state, before)
        self.assertTrue(action["improved"])
        self.assertFalse(action["eligible"])
        self.assertFalse(action["save_best_appearance"])
        self.assertFalse(action["reduce_lr"])
        self.assertFalse(action["stop"])
        self.assertGreater(updated["best_appearance"], state["best_appearance"])
        self.assertEqual(updated["best_eligible_step"], 0)

    def test_geometry_gains_do_not_hide_appearance_plateau(self):
        state = new_state(baseline(), 21000)
        for i in range(1, 5):
            result = baseline()
            result["target"]["geometry"]["median_aligned"]["AbsRel"] -= i * .005
            result["target"]["semantics"]["mIoU"] += i * .005
            state, action = update_state(state, result, 21000 + i * 500)
            self.assertEqual(action["counters"]["appearance"], i)
            self.assertEqual(action["counters"]["geometry"], 0)
            self.assertEqual(action["counters"]["semantic"], 0)
            self.assertEqual(action["reduce_lr"], i == 2)
            self.assertEqual(action["stop"], i == 4)

    def test_small_gains_accumulate_against_significant_best(self):
        state = new_state(baseline())
        result = baseline()
        result["target_rgb"]["PSNR"] += .04
        state, action = update_state(state, result, 500)
        self.assertFalse(action["improved"])
        self.assertTrue(action["save_best_appearance"])
        result["target_rgb"]["PSNR"] += .06
        state, action = update_state(state, result, 1000)
        self.assertTrue(action["improved"])
        self.assertEqual(state["counters"]["appearance"], 0)

    def test_each_view_and_geometry_guardrails(self):
        for view in ("observed", "target"):
            for metric in ("mIoU", "AbsRel", "CD_m"):
                with self.subTest(view=view, metric=metric):
                    result = baseline()
                    result["target_rgb"]["PSNR"] += 1
                    if metric == "mIoU": result[view]["semantics"][metric] = .479
                    elif metric == "AbsRel": result[view]["geometry"]["median_aligned"][metric] = .111
                    else:
                        key = "observed_reconstruction" if view == "observed" else "target"
                        result["aligned_pointcloud"][key][metric] = .111
                    _, action = update_state(new_state(baseline()), result, 500)
                    self.assertFalse(action["eligible"])
                    self.assertFalse(action["save_best_appearance"])
        without_cd = baseline()
        without_cd["aligned_pointcloud"] = None
        _, action = update_state(new_state(without_cd), without_cd, 500)
        self.assertTrue(action["eligible"])
        _, action = update_state(new_state(baseline()), without_cd, 500)
        self.assertFalse(action["eligible"])

    def test_contract_and_resume_preserve_patience(self):
        state, _ = update_state(new_state(baseline()), baseline(), 500)
        saved = dict(appearance_policy_contract=APPEARANCE_POLICY_CONTRACT,
                     camera_rays_contract=CAMERA_RAYS_CONTRACT, appearance_policy_state=state)
        restored, reset = restored_appearance_state(saved)
        self.assertFalse(reset)
        self.assertEqual(restored, state)
        restored["counters"]["appearance"] = 90
        self.assertEqual(state["counters"]["appearance"], 1)
        saved["appearance_policy_contract"] = "old"
        self.assertEqual(restored_appearance_state(saved), (None, True))
        saved["appearance_policy_contract"] = APPEARANCE_POLICY_CONTRACT
        del saved["appearance_policy_state"]["baseline"]
        with self.assertRaises(ValueError): restored_appearance_state(saved)

    def test_invalid_inputs_and_duplicate_validation(self):
        result = baseline()
        result["target_rgb"]["PSNR"] = float("nan")
        with self.assertRaises(ValueError): new_state(result)
        state = new_state(baseline(), 500)
        with self.assertRaises(ValueError): update_state(state, baseline(), 500)
        with self.assertRaises(ValueError): update_state(state, baseline(), 1000, min_delta=-1)

    def test_lr_floor_never_increases_lr(self):
        self.assertEqual(reduced_learning_rates([2.5e-5, 2.5e-6], [6.25e-6, 6.25e-7]),
                         [1.25e-5, 1.25e-6])
        self.assertEqual(reduced_learning_rates([6.25e-6, 1e-8], [6.25e-6, 6.25e-7]),
                         [6.25e-6, 1e-8])
        with self.assertRaises(ValueError): reduced_learning_rates([1e-5], [])
        with self.assertRaises(ValueError): reduced_learning_rates([float("inf")], [1e-6])


if __name__ == "__main__":
    unittest.main()
