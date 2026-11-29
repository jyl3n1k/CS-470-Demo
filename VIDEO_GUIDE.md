# Five-minute recording guide

Before recording, install dependencies and run `python -m unittest -v`.
Then run `python -m streamlit run app.py`. Open http://localhost:8501 and increase browser zoom until labels are readable. Record actual program execution.

## 0:00–0:45 — Introduction

“Our algorithm is Sparse Top-k Gating in Mixture-of-Experts networks. A router
scores every expert, but each token runs only k experts. Our proof of concept
shows the routing calculation, actual expert execution, and capacity overflow.”

Explain that inputs are small synthetic embedding vectors and weights are fixed,
so this demonstrates inference mechanics without training a language model.

## 0:45–1:30 — Implementation

Open `moe.py` at `forward`. Point out scoring, selection, softmax, the capacity
check, the two-layer ReLU expert, and weighted accumulation. Explain that NumPy
provides numerical operations and Matplotlib draws the charts; routing logic is
implemented in the project. Mention the fixed identity router and seeded experts.

## 1:30–2:15 — Test case one: the presentation example

Show the running browser app on camera. Choose Presentation example with k=2 and capacity disabled. Open Token walkthrough. Compare logits with slide 8: experts 2 and 6 win, with weights
about 0.62 and 0.38. Point to the numerical output from the actual expert networks.
Only two experts executed instead of eight.

## 2:15–3:00 — Change k

Choose Diverse batch with eight tokens and open Compare k. The same eight inputs produce
8, 16, and 64 expert evaluations. All 2112 parameters remain stored for every k.
Explain that these are evaluation counts, not measured runtime speedups.

## 3:00–3:45 — Test case two: overflow

Choose Repeated inputs / overflow, eight tokens, k=2, and enable capacity=2. Open Batch utilization. Eight repeated inputs request experts 2 and 6, but each
accepts only two tokens. Four routes execute and twelve drop. In Token walkthrough, select the final token and show its zero layer output and unchanged residual output.
Explain that gate weights shown in the heatmap precede the capacity check.

## 3:45–5:00 — Results and limitations

The results match the worked example and show the trade-off between expert
participation and computation. Repetition creates load imbalance, and capacity
limits reduce accepted work by dropping routes. The router still scores every
expert. Fixed weights do not demonstrate quality or learned specialization.

State the simplified scope: no training, balancing optimization, or distributed
communication. Explain that the readable implementation fully sorts logits;
optimized selection and batched expert execution are future improvements.
Finish by showing the passing tests and identifying the README's reproduction
commands and the generated sample outputs.
