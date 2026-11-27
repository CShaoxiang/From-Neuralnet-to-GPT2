# From Neural Nets to GPT-2

A hands-on learning project documenting neural-network fundamentals and working
toward a small GPT-2-style language model. The implementations, experiments,
and explanations are being developed incrementally; this is a learning
repository, not a finished framework or a reproduction of OpenAI's GPT-2.

## Current progress

The first notebook explores derivatives, computation graphs, backpropagation,
and a simple neuron:

- [Backpropagation notebook](neural-nets-from-scratch/src/neuralnets/Backpropagation.ipynb)

The longer-term path is to build on these foundations with multilayer networks,
language modeling, and transformer components. Each step should include
readable explanations and runnable examples.

## Getting started

Use Python 3.10 or newer. From the repository root, create and activate a
virtual environment, then install the project dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

On macOS or Linux, activate the environment with:

```sh
source .venv/bin/activate
```

Launch the notebook from the repository root:

```sh
python -m jupyter notebook neural-nets-from-scratch/src/neuralnets/Backpropagation.ipynb
```

The notebook uses Graphviz to draw computation graphs. The Python dependency is
included in the project dependencies; install the Graphviz system application
and make sure its `dot` executable is available on your `PATH` for graph
rendering.

## Project layout

```text
From-Neuralnet-to-GPT2/
├── neural-nets-from-scratch/
│   └── src/neuralnets/
│       └── Backpropagation.ipynb
├── pyproject.toml
└── README.md
```

## Learning references

This project is inspired by Andrej Karpathy's
[Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)
course. The notebook is an independent learning implementation; consult the
original course and its materials for their own explanations and exercises.

