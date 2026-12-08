# GeoFedGNN

**GeoFedGNN: Unifying Urban Graph Federation through Ownership-Conditioned Transfer**  
Accepted to the **AAAI 2027 Main Track**.

Minwei Zhao, Guangyu Xiang, Zhecheng Shi, Dailuo Zhang, Filip Biljecki, Weiming Zhuang, Qiming Liu, and Cai Wu.

Urban graph data can be split across agencies that hold different features and jurisdictions that cover different places. GeoFedGNN studies how these two forms of ownership determine what a graph neural network can share when predicting outcomes for urban areas.

| Setting | What the participants share |
| --- | --- |
| Vertical | Agencies holding different features for the same areas send node embeddings to the label holder. |
| Horizontal | Jurisdictions train on their own subgraphs. OCA-II groups jurisdictions for model sharing. |
| Hybrid | COCA shares encoders among jurisdictions where the same agency type is present. Fusion heads can stay local. |

The paper evaluates these settings on London health, Shenzhen heat and India poverty prediction. This initial release provides the paper overview and citation.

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
