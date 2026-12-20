---
layout: page
title: Paper
permalink: /paper/
---

**Structural Entropy: A Decade Survey of Theory, Algorithms, Learning Paradigms, and Applications**
Dingli Su, Hao Peng, Yicheng Pan, Angsheng Li.
*Transactions on Graph Intelligence and Network Applications*, 2026, online first (18 December 2026).
Open access, CC BY 4.0.

- **Version of record:** [doi.org/10.53941/tgina.2027.100006](https://doi.org/10.53941/tgina.2027.100006)
- **PDF (published text):** [journal/main.pdf](https://github.com/SuuTTT/structural-entropy-benchmark/blob/main/paper/journal/main.pdf) · [LaTeX source](https://github.com/SuuTTT/structural-entropy-benchmark/tree/main/paper/journal)
- **Extended version** (material shortened during review restored, kept up to date): [paper/extended](https://github.com/SuuTTT/structural-entropy-benchmark/tree/main/paper/extended)
- **Code and results:** [benchmark repository](https://github.com/SuuTTT/structural-entropy-benchmark) · [survey corpus (84 papers)](https://github.com/SuuTTT/structural-entropy-benchmark/tree/main/corpus) · [selib library](https://github.com/SuuTTT/selib)

## Abstract

Graphs and networks are now a common language for artificial intelligence, from social and biological systems to knowledge graphs, retrieval pipelines, and autonomous-agent workflows; a central challenge is to identify meaningful organization across scales rather than only local interactions. Structural entropy (SE) addresses this by extending information-theoretic reasoning from pairwise uncertainty to hierarchical structure, measuring how efficiently a graph can be encoded by a multilevel partition and, through minimization, revealing candidate structural abstractions. Over the past decade, SE has developed from a community-detection principle into a broader framework spanning graph clustering, graph pooling, graph structure learning, reinforcement learning, bioinformatics, social-network analysis, pattern recognition, and large language models. This survey reviews that development, summarizing the mathematical foundations of SE, organizing the literature into methodological families, comparing SE with neighboring objectives such as modularity and flow-based compression, and examining how the field is evaluated. Distinctively, we ground the survey in an empirical reappraisal that re-runs the original published code of representative SE methods across eight task families against strong non-SE baselines, releasing all code and per-run artifacts as an open benchmark. The evidence is regime-dependent: SE excels where a hierarchy or an entropy value is itself the deliverable and complements classical objectives elsewhere. Building on this harness we contribute `selib`, a standardized SE library whose four validated optimizers match or improve on published methods on their own objectives, together with single-file, clean-RL-style reference implementations of the major SE learning methods.

## Cite

```bibtex
@article{su2026sesurvey,
  title   = {Structural Entropy: A Decade Survey of Theory, Algorithms, Learning Paradigms, and Applications},
  author  = {Su, Dingli and Peng, Hao and Pan, Yicheng and Li, Angsheng},
  journal = {Transactions on Graph Intelligence and Network Applications},
  year    = {2026},
  note    = {Online first},
  doi     = {10.53941/tgina.2027.100006}
}
```
