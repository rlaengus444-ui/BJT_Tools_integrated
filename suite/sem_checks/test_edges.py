"""Limits for a possible exterior that cannot be cropped with confidence."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from semkit.evidence import dark_edge_note
from semkit.preview import PreviewControls
from semkit.workers import _review_best


class EdgeContact(unittest.TestCase):
    def test_continuous_dark_strip_follows_displayed_edge(self):
        image = np.full((960, 1280), 130, np.uint8)
        image[400:520, :6] = 50
        original = image.copy()
        for k, side in enumerate(("왼쪽", "아래", "오른쪽", "위")):
            field = np.rot90(image, k)
            self.assertIn(side + " 가장자리", dark_edge_note(field, 60))
            self.assertFalse(dark_edge_note(field, 50))
        self.assertTrue(np.array_equal(image, original))

    def test_pores_line_and_disconnected_grains_are_not_a_strip(self):
        image = np.full((960, 1280), 120, np.uint8)
        image[10:60, :18] = 20
        image[200:500, 1:18] = 10
        image[-2:, 450:850] = 0
        image[:25, 200:650:2] = 12
        image[:25, 201:650:4] = 12
        self.assertEqual(dark_edge_note(image, 45), "")
        self.assertEqual(dark_edge_note(image[:32, :], 45), "")
        self.assertEqual(dark_edge_note(image, None), "")

    def test_single_and_batch_show_the_same_review(self):
        image = np.full((960, 1280), 150, np.uint8)
        image[:8, 700:900] = 5
        note = dark_edge_note(image, 60)
        best = {
            "edge_contact": note,
            "balance": {},
            "reference_source": "",
            "recovery": {"applied": False, "width": 1.5, "bounds": (60, 160)},
        }
        self.assertEqual(_review_best(best, (20, 120, 200), 0), [note])
        preview = SimpleNamespace(
            image_data=None,
            _phase_active=lambda: True,
            _selection_failed=False,
            _recovery_state=lambda: "",
            _balance_state=lambda: "",
            _processing_used=True,
            _reports={"best": best},
            _winner="best",
        )
        self.assertEqual(PreviewControls._phase_advice(preview), "검토 필요 · " + note)
