"""Interactive Streamlit demonstration of the project's sparse MoE layer."""

import numpy as np
import pandas as pd
import streamlit as st

from demo import SLIDE_LOGITS
from moe import SparseMoE


st.set_page_config(page_title="Sparse MoE Routing Lab", page_icon="🔀", layout="wide")
st.title("Sparse MoE Routing Lab")
st.write("Score every expert. Run only the selected few. Explore the computation and capacity trade-offs.")
st.caption("CS 470 · Sparse Top-k Gating · Inference-only proof of concept")

with st.sidebar:
    st.header("Experiment")
    scenario = st.selectbox("Input scenario", ["Presentation example", "Diverse batch", "Repeated inputs / overflow"])
    k = st.slider("Experts selected per token (k)", 1, 8, 2)
    token_count = 1 if scenario == "Presentation example" else st.slider("Tokens in batch", 2, 32, 8)
    limited = st.checkbox("Limit expert capacity", value=scenario == "Repeated inputs / overflow", key=f"capacity_{scenario}")
    capacity = st.slider("Capacity per expert", 0, 32, 2) if limited else None
    st.caption("All controls rerun the actual Python forward pass. Capacity resets each run.")

model = SparseMoE.create()
if scenario == "Diverse batch":
    tokens = np.stack([np.roll(SLIDE_LOGITS, shift % 8) for shift in range(token_count)])
else:
    tokens = np.tile(SLIDE_LOGITS, (token_count, 1))
result = model.forward(tokens, k=k, capacity=capacity)
requested = token_count * k
dropped = requested - result.expert_evaluations
columns = st.columns(4)
columns[0].metric("Expert evaluations", result.expert_evaluations)
columns[1].metric("All-expert baseline", token_count * 8)
columns[2].metric("Dropped routes", dropped)
columns[3].metric("Stored parameters", f"{model.parameter_count:,}")
st.caption("Evaluation counts are actual token–expert executions, not measured runtime speedups. Parameter storage does not change with k.")

trace, batch, comparison, explanation = st.tabs(["Token walkthrough", "Batch utilization", "Compare k", "Implementation & limitations"])
expert_names = [f"Expert {index + 1}" for index in range(8)]
with trace:
    token_index = st.selectbox("Inspect token", range(token_count), format_func=lambda index: f"Token {index + 1}", key="inspected_token")
    st.subheader("1 · Input and router scores")
    st.write("The fixed identity router makes the input coordinates equal to the logits: x @ W_router.")
    st.dataframe(pd.DataFrame({"Input coordinate / logit": result.logits[token_index]}, index=expert_names))
    st.subheader("2 · Select top-k and normalize")
    selected = result.gates[token_index] > 0
    details = pd.DataFrame({"Logit": result.logits[token_index],
                            "Selected": selected,
                            "Gate weight": result.gates[token_index],
                            "Executed": result.accepted[token_index]}, index=expert_names)
    st.dataframe(details, width="stretch")
    st.bar_chart(pd.DataFrame({"Gate weight": result.gates[token_index]}, index=expert_names))
    st.caption("Softmax is applied only to the selected logits. Gate weights shown here precede capacity admission.")
    st.subheader("3 · Execute selected experts and combine")
    contributions = {}
    for expert_index in np.flatnonzero(result.accepted[token_index]):
        expert_output = np.maximum(0, tokens[token_index] @ model.input_weights[expert_index]) @ model.output_weights[expert_index]
        contributions[f"Expert {expert_index + 1} × {result.gates[token_index, expert_index]:.4f}"] = result.gates[token_index, expert_index] * expert_output
    if contributions:
        st.dataframe(pd.DataFrame(contributions, index=[f"Dimension {index + 1}" for index in range(8)]))
    else:
        st.info("All selected routes were dropped. The MoE layer contributes zero.")
    st.dataframe(pd.DataFrame({"Input": tokens[token_index], "MoE output": result.outputs[token_index],
                               "Residual: input + MoE": tokens[token_index] + result.outputs[token_index]}))
    if scenario == "Presentation example" and k == 2:
        st.success("Matches slide 8: experts 2 and 6, with gate weights approximately 0.622459 and 0.377541.")

with batch:
    st.subheader("Requested versus executed work")
    st.bar_chart(pd.DataFrame({"Requested": result.requested_load, "Executed": result.executed_load}, index=expert_names))
    st.write(f"Expert capacity: {'unlimited' if capacity is None else capacity}. Requested routes: {requested}. Dropped routes: {dropped}.")
    st.subheader("Accepted routes by token")
    st.dataframe(pd.DataFrame(result.accepted, columns=expert_names, index=[f"Token {i+1}" for i in range(token_count)]))
    if dropped:
        st.warning("Overloaded experts skip routes. Surviving gate weights are not renormalized; fully dropped tokens retain their input through the residual path.")

with comparison:
    st.subheader("Same inputs, different k")
    st.caption("This comparison disables capacity limits to isolate the effect of k.")
    counts = []
    for comparison_k in (1, 2, 8):
        compared = model.forward(tokens, k=comparison_k)
        counts.append({"k": comparison_k, "Expert evaluations": compared.expert_evaluations,
                       "Parameters": model.parameter_count, "Weight bytes (float64)": model.parameter_count * 8})
    comparison_table = pd.DataFrame(counts).set_index("k")
    st.dataframe(comparison_table)
    st.bar_chart(comparison_table[["Expert evaluations"]])
    st.write("Increasing k changes the contributing experts and normalized weights. It does not guarantee better output quality.")

with explanation:
    st.markdown("""
### What this demonstrates
Conditional expert execution and the impact of load imbalance on limited capacity.
Use the presentation example and repeated-input scenario as the two recorded test cases.

### Architecture and authorship
`moe.py` implements scoring, top-k routing, stable softmax, capacity admission,
two-layer ReLU experts, and weighted combination. `app.py` supplies this interface.
NumPy performs numerical operations; pandas formats tables; Streamlit supplies
widgets and browser charts. The optional command-line exporter uses Matplotlib.

### Complexity
Router scoring: O(NdE). Expert execution: O(Nkdh). This readable implementation
fully sorts scores, adding O(NE log E). Parameter storage: O(Edh + dE), including
all expert weights. Runtime buffers add memory beyond the stored parameters.

### Limitations
Eight untrained experts, d=8, h=16, and a fixed identity router operate on synthetic
embedding vectors. Outputs have no learned semantic meaning. There is no training,
Gaussian routing noise, balancing optimization, or distributed communication.
Capacity admits tokens in input order. Top-1 is a configuration of this layer,
not a complete Switch Transformer. An all-expert baseline is k=8 in this same layer.
""")

st.download_button("Download this run's outputs (CSV)",
                   pd.DataFrame(result.outputs).to_csv(index=False), "moe_outputs.csv", "text/csv")
