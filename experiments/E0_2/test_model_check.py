"""CPU-only tests; no model dependencies or downloads."""
import unittest
from model_check import parse_boxes, iou, EXPECTED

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

    def test_nonoverlap(self):
        self.assertEqual(iou([0,0,10,10], EXPECTED), 0)

if __name__ == "__main__":
    unittest.main()
