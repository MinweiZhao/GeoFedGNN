# GeoFedGNN

**GeoFedGNN: Unifying Urban Graph Federation through Ownership-Conditioned Transfer**  
Accepted to the **AAAI 2027 Main Track**.

Minwei Zhao, Guangyu Xiang, Zhecheng Shi, Dailuo Zhang, Filip Biljecki, Weiming Zhuang, Qiming Liu, and Cai Wu.

Urban graph data can be split across agencies that hold different features and jurisdictions that cover different places. GeoFedGNN studies how these two forms of ownership determine what a graph neural network can share when predicting outcomes for urban areas.

<p align="center">
  <a href="docs/figures/london-ownership.png"><img src="docs/figures/london-ownership.png" width="600" alt="Three views of London. Vertical ownership splits features on aligned areas. Horizontal ownership splits borough subgraphs. Hybrid ownership combines both restrictions."></a>
</p>

*Figure 1 from the paper.* The lower row zooms in on Lambeth and Southwark. Empty sectors mark missing feature owners. Crossed links mark edges that cross the borough boundary and are unavailable locally. Map © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

| Setting | What the participants share |
| --- | --- |
| Vertical | Agencies holding different features for the same areas send node embeddings to the label holder. |
| Horizontal | Jurisdictions train on their own subgraphs. OCA-II groups jurisdictions for model sharing. |
| Hybrid | COCA shares encoders among jurisdictions where the same agency type is present. Fusion heads can stay local. |

### Try the ownership example

The four synthetic areas in this example form a chain, `A — B — C — D`. North owns A and B. South owns C and D. Both jurisdictions have census features, and only North has an environmental feature. Run the example from the repository root with Python 3.

```bash
python3 examples/ownership_demo.py
```

The output shows each jurisdiction’s internal edge and visible feature values. The boundary edge B–C drops out of both local graphs. [Example source](examples/ownership_demo.py)

## London health results

The paper evaluates London health, Shenzhen heat and India poverty prediction. The London health graph contains 4,994 areas across 33 boroughs. The table gives the paper’s mean test R² and sample standard deviation over five seeds for each protocol.

| London protocol | Test R² |
| --- | ---: |
| Vertical, 10 feature owners, concatenation | 0.818 ± 0.021 |
| Matched cut-gradient VFL | 0.814 ± 0.027 |
| Horizontal, OCA-II summary, 16 groups | 0.790 ± 0.011 |
| Horizontal, OCA-II transfer, 16 groups | 0.816 ± 0.016 |
| Hybrid, COCA, two agencies and local heads | 0.835 ± 0.013 |

[![Four maps of London showing the observed prescription rate, absolute error for component FedAvg and local-head COCA, and the difference between their errors.](docs/figures/london-spatial-errors.png)](docs/figures/london-spatial-errors.png)

*Figure 5 from the paper.* Each polygon is a London small area. In the rightmost map, blue marks areas where COCA reduced absolute error relative to component FedAvg. Orange marks areas where the error increased.

## Citation

```bibtex
@inproceedings{zhao2027geofedgnn,
  title     = {{GeoFedGNN}: Unifying Urban Graph Federation through Ownership-Conditioned Transfer},
  author    = {Zhao, Minwei and Xiang, Guangyu and Shi, Zhecheng and Zhang, Dailuo
               and Biljecki, Filip and Zhuang, Weiming and Liu, Qiming and Wu, Cai},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
