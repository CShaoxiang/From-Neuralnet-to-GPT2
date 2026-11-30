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

The editable install reads `pyproject.toml` and installs the project dependencies,
including PyTorch.

On macOS or Linux, activate the environment with:

```sh
source .venv/bin/activate
```

Launch Jupyter from the directory containing the notebooks and `value.py` so
that Python can import the shared class:

```sh
Set-Location neural-nets-from-scratch\src\neuralnets
python -m jupyter notebook
```

On macOS or Linux:

```sh
cd neural-nets-from-scratch/src/neuralnets
python -m jupyter notebook
```

The notebook uses Graphviz to draw computation graphs. The Python dependency is
included in the project dependencies; install the Graphviz system application
and make sure its `dot` executable is available on your `PATH` for graph
rendering.

## Reusing the `Value` class

The scalar autograd implementation lives in
`neural-nets-from-scratch/src/neuralnets/value.py` and is shared by the
notebooks. Import it with:

```python
from value import Value
```

For code that initializes values randomly, import Python's `random` module
separately:

```python
import random
from value import Value

weight = Value(random.uniform(-1, 1))
```

For example, the class can build a computation graph and calculate a gradient:

```python
x = Value(2.0)
y = (x * x + 3).tanh()
y.backward()
print(y.data, x.grad)
```

## Project layout

```text
From-Neuralnet-to-GPT2/
├── neural-nets-from-scratch/
│   └── src/neuralnets/
│       ├── Backpropagation.ipynb
│       ├── BackpropagationPytorch.ipynb
│       └── value.py
├── pyproject.toml
└── README.md
```

## Learning references

This project is inspired by Andrej Karpathy's
[Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)
course. The notebook is an independent learning implementation; consult the
original course and its materials for their own explanations and exercises.

