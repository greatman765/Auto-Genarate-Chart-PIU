import os
import unittest
import numpy as np
import torch

from src.musical_brain_v3 import (
    MusicalBrainV3Advisor,
    PIUMusicalBrainV3,
    V3_ENDGAME_FEAT_DIM,
    V3_FEAT_DIM,
    assemble_endgame_grid_from_frames,
    compute_endgame_audio_frames_from_pcm,
)
from src.timing import PiecewiseTimingMap


class TestMusicalBrainV3(unittest.TestCase):
    def test_legacy_48d_forward_shapes(self):
        net = PIUMusicalBrainV3(
            feat_dim=V3_FEAT_DIM,
            d_model=224,
            gru_layers=2,
            bar_layers=2,
            bar_heads=4,
            bar_ffn_dim=448,
            conv_dilations=(1, 2, 4, 8),
            use_bar_pos_emb=False,
            has_impact_head=False,
            dropout=0.0,
        ).eval()
        x = torch.randn(1, 64, V3_FEAT_DIM)
        with torch.no_grad():
            ev, on, br, imp = net(x)
        self.assertEqual(tuple(ev.shape), (1, 64, 7))
        self.assertEqual(tuple(on.shape), (1, 64))
        self.assertEqual(tuple(br.shape), (1, 4, 6))
        self.assertIsNone(imp)

    def test_endgame_112d_forward_shapes(self):
        net = PIUMusicalBrainV3(
            feat_dim=V3_ENDGAME_FEAT_DIM,
            d_model=128,
            gru_layers=2,
            bar_layers=2,
            bar_heads=4,
            bar_ffn_dim=512,
            conv_dilations=(1, 2, 4, 8, 16, 1),
            use_bar_pos_emb=True,
            has_impact_head=True,
            dropout=0.0,
        ).eval()
        x = torch.randn(1, 80, V3_ENDGAME_FEAT_DIM)
        with torch.no_grad():
            ev, on, br, imp = net(x)
        self.assertEqual(tuple(ev.shape), (1, 80, 7))
        self.assertEqual(tuple(on.shape), (1, 80))
        self.assertEqual(tuple(br.shape), (1, 5, 6))
        self.assertEqual(tuple(imp.shape), (1, 80))

    def test_endgame_112d_hpss_extractor_clean(self):
        sr = 22050
        t = np.linspace(0.0, 8.0, sr * 8, dtype=np.float32)
        y = 0.4 * np.sin(2.0 * np.pi * 440.0 * t) + 0.3 * np.sin(2.0 * np.pi * 80.0 * t)
        y[:: sr // 2] += 0.9
        ff100, sim_u, fr = compute_endgame_audio_frames_from_pcm(y, sr=sr)
        self.assertEqual(ff100.shape[1], 100)
        self.assertFalse(np.isnan(ff100).any())
        tmap = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 120.0)])
        grid = assemble_endgame_grid_from_frames(ff100, sim_u, fr, 8.0, tmap, selected_meter=20, n_16th=64)
        self.assertEqual(grid.shape, (64, V3_ENDGAME_FEAT_DIM))
        self.assertFalse(np.isnan(grid).any())

    def test_installed_advisor_loads(self):
        if os.path.exists(MusicalBrainV3Advisor.DEFAULT_PATH) or os.path.exists(MusicalBrainV3Advisor.ENDGAME_PATH):
            adv = MusicalBrainV3Advisor()
            self.assertTrue(adv.is_ready)


if __name__ == "__main__":
    unittest.main()
