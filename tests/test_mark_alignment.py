"""Synthetic display alignment independent of Blender, Pillow and external data."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/agent_sculpt_workflow_addon"))
from mark_alignment import align


class MarkAlignmentTest(unittest.TestCase):
    def test_letterbox_and_crop(self):
        board = np.random.default_rng(42).integers(0, 256, (96, 120, 3), dtype=np.uint8)
        chat = np.zeros_like(board)
        chat[8:72, 16:96] = board[16:80, 24:104]
        content = [16, 8, 80, 64]
        aligned = align(board, chat, content)
        self.assertTrue(aligned["ok"], aligned)
        self.assertEqual(aligned["crop"], [24, 16, 80, 64])
        self.assertFalse(align(board, chat, content, [16, 16, 80, 64])["ok"])
        self.assertFalse(align(board, chat, content, [24, 16, 72, 64])["ok"])

    def test_missing_texture_and_invalid_padding(self):
        blank = np.full((64, 96, 3), 128, dtype=np.uint8)
        self.assertEqual(align(blank, blank, [0, 0, 96, 64])["reason"], "insufficient_texture")
        self.assertEqual(align(blank, blank, [1, 0, 96, 64])["reason"], "invalid_content_or_crop")
