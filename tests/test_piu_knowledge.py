import unittest
from src.piu_knowledge import (
    load_piu_knowledge,
    get_tier_profile,
    is_anatomical_bracket,
    build_ai_knowledge_block,
)


class TestPIUKnowledge(unittest.TestCase):
    def test_knowledge_loaded(self):
        data = load_piu_knowledge()
        self.assertIn("difficulty_tiers", data)
        self.assertIn("pattern_taxonomy", data)
        self.assertIn("anti_patterns", data)

    def test_anatomical_brackets(self):
        # 4 cặp chạm góc qua nút tâm hợp giải phẫu thảm Pump It Up thật
        for a, b in [(0, 2), (1, 2), (2, 3), (2, 4)]:
            self.assertTrue(is_anatomical_bracket(a, b))
            self.assertTrue(is_anatomical_bracket(b, a))
        # Cặp dọc cùng bên (0,1)/(3,4) bị ngăn bởi tấm inox ~28cm & cặp chéo xa KHÔNG phải bracket 1 chân!
        for a, b in [(0, 1), (3, 4), (0, 3), (0, 4), (1, 3), (1, 4), (2, 2)]:
            self.assertFalse(is_anatomical_bracket(a, b))

    def test_tier_progression(self):
        t5 = get_tier_profile(5)
        self.assertFalse(t5["allow_16th_stream"])
        self.assertFalse(t5["allow_brackets"])

        t11 = get_tier_profile(11)
        self.assertTrue(t11["allow_crossovers"])
        self.assertFalse(t11["allow_brackets"])

        t15 = get_tier_profile(15)
        self.assertTrue(t15["allow_16th_stream"])
        self.assertTrue(t15["allow_brackets"])
        self.assertFalse(t15["allow_footswitches"])

        t19 = get_tier_profile(19)
        self.assertTrue(t19["allow_brackets"])
        self.assertTrue(t19["allow_footswitches"])

    def test_prompt_generation(self):
        p_maker = build_ai_knowledge_block(18, for_judge=False)
        p_judge = build_ai_knowledge_block(18, for_judge=True)
        self.assertIn("M-Run", p_maker)
        self.assertIn("Neutral Center Bridge", p_maker)
        self.assertIn("S18", p_judge)


if __name__ == "__main__":
    unittest.main()
