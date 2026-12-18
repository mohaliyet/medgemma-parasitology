"""CPU-only tests; no model dependencies or downloads."""
import unittest
from model_check import parse_boxes, iou, EXPECTED, e4b_device_map, normalize_response, budget_exercised, attention_implementation

class ParsingTests(unittest.TestCase):
    def test_nonsquare_conversion(self):
        boxes = parse_boxes('[{"label":"red rectangle","box_2d":[300,150,700,550]}]')
        self.assertEqual(boxes, [EXPECTED])
        self.assertEqual(iou(boxes[0], EXPECTED), 1)

    def test_empty(self):
        self.assertEqual(parse_boxes("[]"), [])

    def test_invalid(self):
        for box in ("[0,0,0,1]", "[0,-1,2,4]", "[0,0,2,1001]",
                    "[false,0,2,4]", "[0,0,2.5,4]"):
            with self.subTest(box=box), self.assertRaises(ValueError):
                parse_boxes(' [{"label":"red rectangle","box_2d":' + box + '}]')
        for text in ("{}", "not json", '[{"label":"wrong","box_2d":[0,0,1,1]}]'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_boxes(text)

    def test_observed_fenced_prediction(self):
        raw = '```json\n[{"box_2d":[301,136,714,564],"label":"red rectangle"}]\n```'
        payload, wrapper = normalize_response(raw)
        self.assertEqual(wrapper, "markdown_fence")
        boxes = parse_boxes(payload)
        for actual, expected in zip(boxes[0], [108.8, 180.6, 451.2, 428.4]):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(iou(boxes[0], EXPECTED), 76608 / 85038.72)

    def test_bare_and_fenced_empty(self):
        self.assertEqual(normalize_response(" [] "), ("[]", "bare"))
        self.assertEqual(normalize_response("```JSON\r\n[]\r\n```"), ("[]", "markdown_fence"))

    def test_reject_extraneous_or_malformed_output(self):
        for raw in ("prefix\n```json\n[]\n```", "```json\n[]\n```\nsuffix",
                    "```json\n[]", "```json\n[\n```",
                    "```json\n[]\n```\n```json\n[]\n```",
                    "```json\n[{\"label\":\"wrong\",\"box_2d\":[0,0,1,1]}]\n```"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_boxes(normalize_response(raw)[0])

    def test_nonoverlap(self):
        self.assertEqual(iou([0,0,10,10], EXPECTED), 0)

class BudgetTests(unittest.TestCase):
    def test_budget_exercised(self):
        for budget, tokens, expected in (
            (280, 247, True), (280, 280, True), (280, 281, False),
            (1120, 280, False), (1120, 281, True), (1120, 1080, True),
            (1120, 1120, True), (1120, 1121, False), (1120, 0, False),
            (560, 500, False),
        ):
            with self.subTest(budget=budget, tokens=tokens):
                self.assertEqual(budget_exercised(budget, tokens), expected)

class AttentionTests(unittest.TestCase):
    def test_low_budget_unchanged(self):
        self.assertEqual(attention_implementation(280), "eager")

    def test_high_budget_vision_only(self):
        self.assertEqual(attention_implementation(1120),
                         {"": "eager", "vision_config": "sdpa",
                          "text_config": "eager", "audio_config": "eager"})

    def test_unsupported_budget(self):
        with self.assertRaises(ValueError):
            attention_implementation(560)

class PlacementTests(unittest.TestCase):
    def test_decoder_coverage(self):
        placement = e4b_device_map()
        keys = [key for key in placement
                if key.startswith("model.language_model.layers.")]
        self.assertEqual(len(keys), 42)
        for i in range(42):
            self.assertEqual(placement[f"model.language_model.layers.{i}"],
                             0 if i < 12 else 1)
        self.assertEqual(set(placement.values()), {0, 1})

    def test_input_path_colocation(self):
        placement = e4b_device_map()
        for key in ("model.vision_tower", "model.embed_vision", "lm_head",
                    "model.language_model.embed_tokens",
                    "model.language_model.embed_tokens_per_layer",
                    "model.language_model.per_layer_model_projection",
                    "model.language_model.per_layer_projection_norm",
                    "model.language_model.rotary_emb"):
            with self.subTest(key=key):
                self.assertEqual(placement[key], 0)

if __name__ == "__main__":
    unittest.main()
