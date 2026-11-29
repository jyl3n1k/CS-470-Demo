# Sparse Top-k Gating in Mixture-of-Experts Networks

CS 470 proof of concept matching the group's routing presentation. This program
demonstrates conditional computation: score every expert, execute only selected
experts, and combine their outputs. It also demonstrates how repeated inputs can
overload experts. It is an inference-only numerical demonstration, not a trained
language model.

## Setup and execution

Requires Python 3.10 or newer. From this directory in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The browser app opens at http://localhost:8501. Use the sidebar to change the scenario, k, and capacity. Tabs show a token walkthrough, batch utilization, comparisons, and limitations. Stop the server with Ctrl+C.

For optional static chart exports, run `python demo.py`; add `--show` to open desktop charts.
The command-line exporter saves PNG charts, numerical NPZ files, and `results.txt` in
`sample_output/`. Use `--output another_directory` to change the destination.
The browser app offers a CSV download of the current layer outputs.

Run the tests:

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

## Implementation

- `moe.py`: `SparseMoE.forward` implements router scoring, deterministic top-k
  selection, numerically stable softmax over selected logits, capacity admission,
  selected expert execution, and weighted output accumulation.
- `app.py`: Streamlit interface with interactive scenarios, token traces, comparisons, and CSV output.
- `demo.py`: constructs inputs, executes five scenarios, and exports results.
- `test_moe.py`: checks the slide example, independently calculated outputs,
  skipped experts, complete and partial overflow, evaluation counts, and input errors.
- `VIDEO_GUIDE.md`: suggested five-minute recording sequence.

There are eight experts, input/output dimension d=8, and hidden dimension h=16.
Each expert computes `ReLU(x @ W1) @ W2`, without biases. Expert weights use a
fixed random seed. The router uses a fixed identity matrix, so each input's eight
coordinates equal its router logits. These are synthetic token embeddings, not
text tokens. This makes routing inspectable without training a router.

For each token, the router computes `x @ router_weights`, ranks the scores,
and normalizes just the top k with softmax. Only selected experts under capacity
execute. Ties favor the lower expert index. Capacity is a per-expert integer reset
each batch; tokens are admitted in input order. Dropped routes retain no contribution
and surviving weights are not renormalized, matching slide 7's pseudocode.

The core returns only the MoE layer output. The demo separately exports
`residual_outputs = tokens + outputs`. A fully dropped token has zero layer output
and retains its original input through this residual connection. Partial overflow
retains only accepted weighted contributions.

## Scenarios and expected results

| Scenario | Input | Expected behavior |
|---|---|---|
| Slide example | One vector with slide 8's logits | Experts 2 and 6; gates 0.622459 and 0.377541; two evaluations |
| Diverse Top-1 | Eight cyclic shifts of that vector | Eight evaluations; one token per expert |
| Diverse Top-2 | Same diverse batch | Sixteen evaluations; two tokens per expert |
| All experts | Same diverse batch, k=8 | Sixty-four evaluations; eight tokens per expert |
| Overflow | Eight identical vectors, k=2, capacity=2 | Sixteen requested routes, four executed, twelve dropped; final six tokens use only their residual |

Charts show gate weights **before capacity**, requested versus executed expert
load, and actual expert evaluations versus the all-expert baseline. Expert labels
in charts use 1–8; NumPy indices in code use 0–7. NPZ files include inputs, logits,
gates, accepted routes, layer and residual outputs, and load counts.

## Complexity and observations

Router matrix multiplication costs O(NdE); two-layer expert execution costs
O(Nkdh) without overflow. This educational implementation uses a full stable
sort for transparent tie behavior, adding O(NE log E) selection work. Therefore
its complete bound is O(NdE + NE log E + Nkdh), rather than claiming selection
is free. More efficient top-k selection is a possible improvement.

Parameters require O(Edh + dE) space: exactly `2*E*d*h + d*E = 2112`
float64 values, or 16,896 bytes for these weight arrays. This stays constant when
k changes. Runtime arrays and chart memory are additional; logits, gates, and
accepted routes each scale with N and E. Expert weights are included in parameter
storage, correcting the exclusion wording on slide 10.

The evaluation count demonstrates E/k fewer expert evaluations without overflow;
it is not a measured wall-clock speedup or accuracy improvement. All-expert
execution is an MoE baseline with k=E, not a claim that a conventional dense FFN
contains eight separate experts. Outputs may change with k because softmax weights
and contributing experts change.

## Authorship and libraries

Project code implements the routing pipeline, expert forward pass, admission
policy, residual demonstration, scenario generation, and tests. NumPy supplies
arrays, matrix multiplication, stable sorting, random initialization, and numerical
operations. Matplotlib supplies static plotting; Streamlit supplies the browser interface and charts, and pandas formats its tables. Python's standard library supplies the
CLI, filesystem operations, and test runner. No pretrained model or external MoE
implementation is used.

## Limitations and possible improvements

Weights are untrained; outputs have no learned semantic meaning. This does not
measure classification accuracy, language quality, learned specialization, or
distributed communication. It does not implement Gaussian training noise,
backpropagation, task loss, or load-balancing optimization. Showing imbalance
does not fix it. Top-1 here is k=1 in this same gate, not a full Switch Transformer.
Capacity is supplied explicitly rather than inferred from a capacity factor;
for a top-k extension, a common assignment-based budget is ceil(alpha*N*k/E).
The slides' N/E formula reflects a top-1 budget convention.

With more time, train the router and experts on a small supervised task, implement
a documented balancing objective, and batch expert execution. A recorded video
must still be created and submitted by the group; see the recording guide.

## Research connection

The pipeline follows the mechanisms discussed in the presentation: Shazeer et al.,
*Outrageously Large Neural Networks* (2017), with capacity-related discussion
in GShard (2021) and Switch Transformers (2022). This demo intentionally isolates
the deterministic forward pass rather than reproducing any complete research model.
