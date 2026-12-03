# Technical report

Use the IEEE conference two-column template and aim for 4–6 pages.

- Abstract (up to 200 words). State the problem, design, test set, and measured results.
- I. Introduction. Explain what makes project defenses hard to prepare.
- II. Related Work. Cover retrieval-augmented generation, verification, and local models.
- III. System Design. Draw the StateGraph and describe its three routes, memory, RAG, and citation retry.
- IV. Experimental Setup. List the 15 cases, criteria, selected Ollama model, hardware, and parameter values.
- V. Results. Present the measured E1, E2, and E3 tables and citation accuracy.
- VI. Discussion. Include the failing input, node trace, cause, repair, and limitations.
- VII. Conclusions and Future Work. Summarize what the measurements support.
- References. Use IEEE style.
- Appendix. Include the AI-usage log.

## Parameter rationale

| Nodes | Temperature | Top-p | Top-k | Initial rationale |
|---|---:|---:|---:|---|
| Router and repair | 0.1 | 0.90 | 20 | Stabilize route labels and literal citations. |
| Review and comparison | 0.2 | 0.90 | 30 | Favor consistency while phrasing feedback. |
| Mock defense | 0.6 | 0.90 | 40 | Allow variation in practice questions. |

The retrieval and verification nodes use Python. Record the actual model tag, package versions and hardware used. Treat the settings as starting choices until the experiments are run.
