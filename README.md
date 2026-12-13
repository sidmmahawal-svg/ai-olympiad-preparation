# AI Olympiad preparation

A practice repository for the International Olympiad in Artificial Intelligence (IOAI) and the International Artificial Intelligence Olympiad (IAIO). The exercises build skills in Python, algorithms, mathematics, and machine learning.

## Installation

Use Python 3.9 or newer. NumPy is the only third-party dependency for the current exercises and tests.

From the repository root on macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy
```

Run the NumPy demo and regression suite from the repository root.

```sh
python 03-machine-learning/neural_network_from_scratch.py
python -B -m unittest discover -s tests -v
```

## Repository structure

| Directory | Current work | Learning objective |
| --- | --- | --- |
| `01-python-fundamentals/` | Hello World script | Run small Python programs locally. |
| `02-classical-ai/` | Grid environment TODO | Define and reason about states and legal moves. |
| `03-machine-learning/` | NumPy ReLU, neuron, layer, MSE, and scalar gradient descent demo | Trace array shapes, compute loss by hand, and explain a weight update. |
| `04-competitive-programming/daily-leetcode/` | Two Sum, Two Sum II and its redo, Contains Duplicate, and Stone Removal Game | Explain hash lookups, two-pointer invariants, and simulation boundaries. |
| `tests/` | Standard-library regression tests | Check expected outputs and edge cases locally. |

The NumPy demo learns the slope for data of the form `y = 2x` with a fixed zero bias. The LeetCode files expose methods on `Solution` using the online judge's conventions.

## Study references

- [Official IOAI 2027 syllabus](https://ioai-official.org/wp-content/uploads/2026/11/IOAI_Syllabus.pdf)
- [Official IAIO syllabus](https://iaio-official.org/wp-content/uploads/2026/11/iaio_syllabus.pdf)

## AI assistance

The exercises predate this AI-assisted maintenance pass. This pass updated the standalone type hint, documented the grid TODO, moved the NumPy demo behind a main guard, organised the directories, and added documentation and tests.
