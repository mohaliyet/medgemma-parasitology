"""Regression fixtures for parser, manifest and evaluation."""
import json
import tempfile
import unittest
from pathlib import Path
from evaluation import (CLASSES, Detection, Sample, parse_response, visible_box,
                        load_coco, optimal_matching, match_detections, evaluate)

class EvaluationTests(unittest.TestCase):
    def test_parser_and_fence(self):
        text = json.dumps([{"label": CLASSES[0], "box_2d":[100,200,500,600]}])
        boxes, wrapper, bare = parse_response("```json\n"+text+"\n```", 800,600)
        self.assertEqual(boxes, (Detection(0,(160,60,480,300)),))
        self.assertEqual((wrapper,bare),("markdown_fence",False))
        self.assertEqual(parse_response("[]",800,600),((),"bare",True))

    def test_invalid_parser(self):
        for text in ('[{"label":"unknown","box_2d":[0,0,1,1]}]',
                     '[{"label":"Hookworm","label":"Hookworm","box_2d":[0,0,1,1]}]',
                     '[{"label":"Hookworm","box_2d":[false,0,1,1]}]',
                     '[{"label":"Hookworm","box_2d":[0,0,1001,1]}]',
                     '[{"label":"Hookworm","box_2d":[0,0,0,1]}]', "prefix []", "[NaN]"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_response(text,100,100)

    def test_max_cardinality_before_iou(self):
        edges = [(0,0,.99),(0,1,.51),(1,0,.51)]
        self.assertEqual(optimal_matching(2,2,edges),[(0,1,.51),(1,0,.51)])

    def test_maximum_iou_and_ties(self):
        edges = [(0,0,.6),(0,1,.9),(1,0,.8),(1,1,.7)]
        self.assertEqual(optimal_matching(2,2,edges),[(0,1,.9),(1,0,.8)])
        tied = [(i,j,.5) for i in range(2) for j in range(2)]
        self.assertEqual(optimal_matching(2,2,tied),optimal_matching(2,2,list(reversed(tied))))

    def test_duplicate_and_wrong_class(self):
        g = Detection(0,(0,0,10,10))
        self.assertEqual(len(match_detections((g,),(g,g,Detection(1,g.box)))),1)

    def test_metrics_failures_and_negatives(self):
        g = Detection(0,(0,0,10,10))
        samples = (Sample(1,Path("a"),100,100,(g,),(g,)),
                   Sample(2,Path("b"),100,100,(g,),(g,)),
                   Sample(3,Path("c"),100,100,(),()))
        responses = {1:((g,g),True),2:((g,),False),3:((g,),True)}
        r = evaluate(samples,responses)
        self.assertEqual((r["micro"]["tp"],r["micro"]["fp"],r["micro"]["fn"]),(1,2,1))
        self.assertEqual(r["invalid_responses"],1)
        self.assertEqual(r["false_positives_per_negative"],1)
        self.assertEqual(r["total_count_mae"],1)
        with self.assertRaises(ValueError):
            evaluate(samples,{1:((g,),True)})

    def test_visible_and_raw_geometry(self):
        self.assertEqual(visible_box((-10,0,10,10),100,100),(0,0,10,10))
        with self.assertRaises(ValueError):
            visible_box((-10,0,-1,10),100,100)
        raw = Detection(0,(-20,0,10,10))
        vis = Detection(0,(0,0,10,10))
        s = Sample(1,Path("a"),100,100,(raw,),(vis,))
        self.assertEqual(evaluate((s,),{1:((vis,),True)})["micro"]["tp"],1)
        self.assertEqual(evaluate((s,),{1:((vis,),True)},raw_geometry=True)["micro"]["tp"],0)

    def test_coco_manifest_and_raw_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"images").mkdir()
            for name in ("a.jpg","b.jpg","extra.jpg"):
                (root/"images"/name).touch()
            data = {"images":[{"id":i,"file_name":name,"width":100,"height":100}
                              for i,name in enumerate(("a.jpg","b.jpg"))],
                    "categories":[{"id":i,"name":name} for i,name in enumerate(
                        ("A. lumbricoides","T. trichuria","Hookworm","S. mansoni"))],
                    "annotations":[{"id":1,"image_id":0,"category_id":1,"bbox":[-2,0,10,20]}]}
            p = root/"test.json"
            p.write_text(json.dumps(data))
            before = p.read_bytes()
            samples,digest = load_coco(root)
            self.assertEqual(len(samples),2)
            self.assertEqual(samples[0].raw[0].box,(-2,0,8,20))
            self.assertEqual(samples[0].visible[0].box,(0,0,8,20))
            self.assertEqual(samples[1].raw,())
            self.assertEqual(p.read_bytes(),before)
            self.assertEqual(len(digest),64)

if __name__ == "__main__":
    unittest.main()
