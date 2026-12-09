# GeoFedGNN

**GeoFedGNN: Unifying Urban Graph Federation through Ownership-Conditioned Transfer**  
Accepted to the **AAAI 2027 Main Track**.

> **Extended version with supplementary material** · [arXiv:2612.13178](https://arxiv.org/abs/2612.13178) · [Read the PDF](https://arxiv.org/pdf/2612.13178)
>
> The AAAI camera-ready version contains the main paper. The arXiv PDF also includes the supplementary evaluation protocols, implementation details, and additional experiments.

Minwei Zhao<sup>1</sup>, Guangyu Xiang<sup>1</sup>, Zhecheng Shi<sup>1</sup>, Dailuo Zhang<sup>1</sup>, Filip Biljecki<sup>2</sup>, Weiming Zhuang<sup>3</sup>, Qiming Liu<sup>4</sup>, and Cai Wu<sup>1</sup>.

<sup>1</sup> The Hong Kong University of Science and Technology (Guangzhou), Guangzhou, China<br>
<sup>2</sup> National University of Singapore, Singapore<br>
<sup>3</sup> Sony AI, Singapore<br>
<sup>4</sup> Renmin University of China, Beijing, China

**Project contact** · Minwei Zhao · [m.zhao@connect.hkust-gz.edu.cn](mailto:m.zhao@connect.hkust-gz.edu.cn)

[Package usage](#use-the-training-package)

Suppose you want to predict a prescription rate for each neighbourhood. A census office knows who lives there, an environmental agency measures air quality, and each borough holds records for its own neighbourhoods. GeoFedGNN asks two questions before training: **Who owns each feature? Who owns each area?** Those answers determine which parts of a model the participants can train together.

<p align="center">
  <a href="docs/figures/london-ownership.png"><img src="docs/figures/london-ownership.png" width="600" alt="Three views of London. Vertical ownership splits features on aligned areas. Horizontal ownership splits borough subgraphs. Hybrid ownership combines both restrictions."></a>
</p>

*Figure 1 from the paper.* The lower row zooms in on Lambeth and Southwark. Empty sectors mark missing feature owners. Crossed links mark edges that cross the borough boundary and are unavailable locally. Map © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

## How the pipeline works

[![Figure 2. A shows areas and their edges. B combines different agencies’ information about the same areas. C groups jurisdictions for model sharing. D shares a matching agency’s encoder across jurisdictions.](docs/figures/geofedgnn-pipeline.png)](docs/figures/geofedgnn-pipeline.png)

*Figure 2 from the paper.* Start at **A** with a graph: a node is an area, an edge connects two areas, and each column in the feature table is a measurement. Then choose **one** of the three routes below. Click the figure to read the labels at full size.

| If your data look like this… | Use | What happens during training |
| --- | --- | --- |
| Different agencies have different columns for the **same areas**. | **B · Vertical (V)** | Each agency turns its columns into a short vector for each area. The holder of the target values combines those vectors, makes a prediction and sends feedback to each agency. |
| Boroughs have **different areas** but collect the **same columns**. | **C · Horizontal (H)** | Each borough trains on its own areas and internal edges. OCA-II chooses partner boroughs, then averages model parameters within each group. To choose partners, the summary option compares local data summaries. The transfer option measures how much training together helps on validation data. |
| Boroughs cover **different areas**, and the available **agencies also vary**. | **D · Hybrid (HV)** | COCA shares the part of the model that reads census data with eligible census peers, and likewise for other agency types. A borough with no environmental agency skips that part. Each borough can keep its own rule for combining the available signals. |

In C, each borough uses its own profile and produces its own prediction. In D, follow the agency identity when tracing the encoder connections. The training package simulates the participants in one Python process.

### Try the ownership example

The four synthetic areas in this example form a chain, `A — B — C — D`. North owns A and B. South owns C and D. Both jurisdictions have census features, and only North has an environmental feature. Run the example from the repository root with Python 3.

```bash
python3 examples/ownership_demo.py
```

The output shows each jurisdiction’s internal edge and visible feature values. The boundary edge B–C drops out of both local graphs. [Example source](examples/ownership_demo.py)

## Use the training package

The ownership example above runs from this public checkout with Python alone. The training library is being released separately. The API example below requires the `geofedgnn` package and Python 3.10 or newer. If you have the 0.1.0 wheel, open a terminal in the directory containing it and install it into your Python environment:

```bash
python -m pip install ./geofedgnn-0.1.0-py3-none-any.whl
```

If you have the full training source, run `python -m pip install -e .` from the directory containing its `pyproject.toml`. After either installation, `python -m geofedgnn.cli` runs V, H and HV on the bundled 64-area graph and prints their test scores.

This Python example runs the hybrid model on the mini graph. Its four jurisdictions each have two agencies.

```python
import torch
from geofedgnn import HVGeoFedGNN, load_dataset

torch.set_num_threads(1)
graph, ownership = load_dataset()        # Bundled graph and ownership records
model = HVGeoFedGNN(n_clusters=2, head_scope="local", rounds=20, v_rounds=2,
                    hidden_dim=8, embedding_dim=4, seed=27)
model.fit(graph, ownership)              # Train using the permitted local views
prediction = model.predict()            # One number per area, in input row order
print(prediction[graph.test_mask][:3])   # Predictions for three held-out areas
print(model.metrics("test"))             # R², RMSE and MAE on the test areas
```

For a side-by-side example of the three model calls, run `python examples/train_mini.py` in this checkout using the same environment. The example prints the split sizes and test results for each method. [Training example](examples/train_mini.py)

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

The machine-readable citation lists the paper as the preferred reference. [CITATION.cff](CITATION.cff)

```bibtex
@inproceedings{zhao2027geofedgnn,
  title     = {{GeoFedGNN}: Unifying Urban Graph Federation through Ownership-Conditioned Transfer},
  author    = {Zhao, Minwei and Xiang, Guangyu and Shi, Zhecheng and Zhang, Dailuo
               and Biljecki, Filip and Zhuang, Weiming and Liu, Qiming and Wu, Cai},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
