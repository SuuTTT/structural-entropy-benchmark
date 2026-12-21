# Paper: Structural Entropy: A Decade Survey

**Structural Entropy: A Decade Survey of Theory, Algorithms, Learning Paradigms, and Applications**
Dingli Su, Hao Peng, Yicheng Pan, Angsheng Li.
*Transactions on Graph Intelligence and Network Applications*, 2026 (online first, 18 December 2026).
Version of record: https://doi.org/10.53941/tgina.2027.100007 (open access, CC BY 4.0).

This benchmark repository is the paper's companion: the corpus (`corpus/`), the harness and the
per-run results that every number in the paper comes from.

| Folder | What it is |
|---|---|
| [`journal/`](journal/) | LaTeX source of the published article and its PDF ([`journal/main.pdf`](journal/main.pdf)). |
| [`extended/`](extended/) | Extended version: the published article plus material shortened during review (39 pages, 162 references). Updated as new work appears. |
| [`after-journal/`](after-journal/) | New SE papers that appeared after the journal version, collected for the next update. |

Build either version with `latexmk -pdf main.tex` inside its folder.

Note on `journal/`: the source was rebuilt from our proof files and matches the published text word for
word, except one correction sent to the journal on 18 December 2026 (Table 9, "infrared enhancement"
row: Graph W, Repr. 2D, Optim. Ga). For citation, use the version of record above.

## Cite

```bibtex
@article{su2026sesurvey,
  title   = {Structural Entropy: A Decade Survey of Theory, Algorithms, Learning Paradigms, and Applications},
  author  = {Su, Dingli and Peng, Hao and Pan, Yicheng and Li, Angsheng},
  journal = {Transactions on Graph Intelligence and Network Applications},
  year    = {2026},
  note    = {Online first},
  doi     = {10.53941/tgina.2027.100007}
}
```
