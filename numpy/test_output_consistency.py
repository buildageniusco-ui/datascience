"""Regression tests for NumPy mission output fidelity.

Run from this directory: python -m unittest test_output_consistency.py
Requires numpy, Pillow and matplotlib, the same packages as the browser runner.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from harness import run_mission

PROJECTS = json.loads(
    Path(__file__).with_name("projects.js").read_text(encoding="utf-8")
    .strip().removeprefix("const PROJECTS = ").removesuffix(";")
)


class OutputConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.old_cwd = os.getcwd()
        self.tmp = tempfile.TemporaryDirectory()
        os.chdir(self.tmp.name)
        pixels = np.random.default_rng(3).integers(0, 256, (16, 16, 3), dtype=np.uint8)
        Image.fromarray(pixels).save("your_picture.png")

    def tearDown(self):
        os.chdir(self.old_cwd)
        self.tmp.cleanup()

    def execute(self, project, mission, code=None):
        return run_mission(
            mission["solution"] if code is None else code,
            mission["validator"], project["data"], project["filename"], json.dumps(mission)
        )

    def test_all_model_answers_display_only_requested_results(self):
        self.assertEqual(sum(len(p["missions"]) for p in PROJECTS), 53)
        for project in PROJECTS:
            for mission in project["missions"]:
                with self.subTest(project=project["id"], mission=mission["title"]):
                    result = self.execute(project, mission)
                    self.assertTrue(result["passed"], result["feedback"])
                    self.assertFalse(result["images"], "Implicit image rendering is forbidden")
                    self.assertEqual(len(result["plots"]), len(mission.get("plotExpected", [])))
                    names = set(result["visualArrays"]) | set(result["visualScalars"])
                    self.assertLessEqual(names, set(mission["visual"]))
                    if project["image"]:
                        self.assertFalse(result["visualArrays"])
                    else:
                        for name in mission["visual"]:
                            if name in result["arrays"]:
                                self.assertIn(name, result["visualArrays"])
                            if name in result["scalars"]:
                                self.assertIn(name, result["visualScalars"])

    def test_expanded_curriculum_and_required_prints(self):
        intro = [p for p in PROJECTS if p["intro"]]
        assessment = next(p for p in PROJECTS if p["assessment"])
        self.assertEqual(len(intro), 4)
        self.assertEqual(len(assessment["missions"]), 4)
        for p in [*intro, assessment]:
            for m in p["missions"]:
                with self.subTest(project=p["id"], mission=m["title"]):
                    self.assertGreaterEqual(len(m["tasks"]), 8 if p["assessment"] else 4)
                    self.assertEqual({d["name"] for d in m["visualReport"]}, set(m["visual"]))
                    self.assertFalse(self.execute(p, m, m["starter"])["passed"])
                    # Remove all output from this stage only, leaving correct calculations.
                    prefix, _, stage = m["solution"].rpartition("# " + m["title"])
                    code = prefix + "# " + m["title"] + "\n" + "\n".join(
                        line for line in stage.splitlines() if not line.startswith("print(")
                    )
                    result = self.execute(p, m, code)
                    self.assertFalse(result["passed"])
                    self.assertIn("Print the requested results", result["feedback"])
                    self.assertFalse(result["visualArrays"])
                    self.assertFalse(result["visualScalars"])
        dimensions = next(p for p in intro if p["id"] == "dimensions")["missions"][0]
        self.assertEqual([dimensions["expected"][n]["value"] for n in ("day_dim", "week_dim", "cities_dim")], [1, 2, 3])
        # The final report must be a fair comparison derived from the previous classes.
        final = assessment["missions"][-1]["expected"]
        self.assertEqual(final["new_profit"]["value"] - final["total_profit"]["value"], final["extra_profit"]["value"])
        self.assertEqual(final["total_turned_away"]["value"] - final["new_turned_away"]["value"], final["extra_served"]["value"])

    def test_print_shape_never_displays_source_array(self):
        project = next(p for p in PROJECTS if p["id"] == "sports")
        mission = project["missions"][0]
        result = self.execute(project, mission, "import numpy as np\nscores=np.array([12,19,15,22,17,25])\nprint(scores.shape)")
        self.assertFalse(result["visualArrays"])
        self.assertFalse(result["plots"])
        self.assertEqual(result["stdout"].strip(), "(6,)")

    def test_visual_snapshot_matches_print_time(self):
        project = next(p for p in PROJECTS if p["id"] == "sports")
        mission = project["missions"][0]
        result = self.execute(project, mission, "import numpy as np\nscores=np.array([12,19,15,22,17,25])\nprint(scores)\nscores[0]=999")
        self.assertEqual(result["visualArrays"]["scores"]["values"][0], 12)

    def test_missing_plot_does_not_capture_model_plot(self):
        for project in (p for p in PROJECTS if p["image"]):
            for mission in (m for m in project["missions"] if m.get("plotExpected")):
                with self.subTest(mission=mission["title"]):
                    no_plot = "\n".join(line for line in mission["solution"].splitlines()
                                        if not line.startswith(("plt.imshow", "plt.show")))
                    result = self.execute(project, mission, no_plot)
                    self.assertFalse(result["passed"])
                    self.assertFalse(result["plots"])
                    self.assertFalse(result["images"])


if __name__ == "__main__":
    unittest.main()
