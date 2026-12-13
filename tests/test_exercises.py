import io
from contextlib import redirect_stdout
from pathlib import Path
import runpy
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LEETCODE = ROOT / "04-competitive-programming" / "daily-leetcode"
ML_EXERCISE = ROOT / "03-machine-learning" / "neural_network_from_scratch.py"


class CompetitiveProgrammingTests(unittest.TestCase):
    def test_two_sum_uses_two_distinct_indices(self):
        solution = runpy.run_path(str(LEETCODE / "0001_two_sum.py"))["Solution"]()
        self.assertEqual(solution.twoSum([3, 3], 6), [0, 1])

    def test_two_sum_ii_returns_one_based_indices(self):
        for filename in ("0167_two_sum_ii.py", "0167_two_sum_ii_redo.py"):
            with self.subTest(filename=filename):
                solution = runpy.run_path(str(LEETCODE / filename))["Solution"]()
                self.assertEqual(solution.twoSum([-3, 0, 4, 8, 12], 4), [2, 3])

    def test_contains_duplicate(self):
        solution = runpy.run_path(str(LEETCODE / "0217_contains_duplicate.py"))[
            "Solution"
        ]()
        self.assertTrue(solution.containsDuplicate([1, 2, 1]))
        self.assertFalse(solution.containsDuplicate([1, 2, 3]))

    def test_stone_removal_at_turn_boundaries(self):
        solution = runpy.run_path(str(LEETCODE / "3222_stone_removal_game.py"))[
            "Solution"
        ]()
        for stones, alice_wins in ((9, False), (10, True), (18, True), (19, False)):
            with self.subTest(stones=stones):
                self.assertEqual(solution.canAliceWin(stones), alice_wins)


class MachineLearningTests(unittest.TestCase):
    def test_loading_helpers_does_not_run_demo(self):
        output = io.StringIO()
        with redirect_stdout(output):
            runpy.run_path(str(ML_EXERCISE))
        self.assertEqual(output.getvalue(), "")

    def test_forward_pass(self):
        functions = runpy.run_path(str(ML_EXERCISE))
        inputs = np.array([2, 3])
        weights = np.array([[1, 2], [-1, -1]])
        biases = np.array([-4, 0])
        self.assertEqual(functions["neuron"](inputs, weights[0], biases[0]), 4)
        np.testing.assert_array_equal(
            functions["layer"](inputs, weights, biases), [4, 0]
        )
        np.testing.assert_array_equal(functions["relu"](np.array([-1, 0, 2])), [0, 0, 2])
        np.testing.assert_array_equal(functions["f"](np.array([1, 3, 5])), [0, 3, 6])

    def test_mean_squared_error(self):
        loss = runpy.run_path(str(ML_EXERCISE))["loss"]
        targets = np.array([0, 1])
        self.assertEqual(loss(targets, targets), 0)
        self.assertEqual(loss(np.array([1, 4]), targets), 5)
