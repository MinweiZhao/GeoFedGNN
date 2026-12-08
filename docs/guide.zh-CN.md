# GeoFedGNN 中文使用指南

假设要预测每个街区的处方率。统计部门有人口数据，环保部门有空气质量数据，各区又分别管理自己辖内的街区。GeoFedGNN 先弄清楚谁掌握哪些数据，再决定训练时可以共享什么。

## 看懂论文的 pipeline

[![论文图 2。从街区图出发，根据数据所有权选择纵向、横向或混合训练。](figures/geofedgnn-pipeline.png)](figures/geofedgnn-pipeline.png)

图 A 里的每个点是一个街区，一条边表示两个街区相连，表格中的一列是一项特征。B、C、D 是三种可选的训练方式，一次实验选其中一种。

| 你的数据怎么分 | 选哪个模型 | 训练时发生什么 |
| --- | --- | --- |
| 面对同一批街区，统计部门和环保部门各有几列数据 | `VGeoFedGNN`（纵向） | 每个部门把自己的几列数值编码成一小组数。掌握目标值的一方把同一街区的这些数合起来做预测，再把训练反馈发回各部门。 |
| 各区管理不同街区，收集的指标相同 | `HGeoFedGNN`（横向） | 各区只用本地街区和本地连边训练。OCA-II 先选合作伙伴，再在组内平均模型参数。`summary` 按训练数据和图结构的摘要分组，`transfer` 先用验证集比较哪些区合练更有效。 |
| 各区管理不同街区，各区的部门也不齐全 | `HVGeoFedGNN`（混合） | COCA 让同组中都有人口数据的区共享人口编码器，都有环境数据的区共享环境编码器。缺少环境部门的区跳过环境编码器。`head_scope="local"` 让各区自己学习如何把已有信息合成最终预测。 |

## 现在就能运行的四街区示例

在公开仓库的根目录运行下面这条命令，只需要 Python 3。

```bash
python3 examples/ownership_demo.py
```

街区按 A—B—C—D 排成一线。北区有 A、B，南区有 C、D。输出中，北区只看到 A—B，南区只看到 C—D，中间的 B—C 是跨区边。两区都能看到本地人口特征，只有北区还能看到环境特征。这就是图 D 的数据可见范围。[示例源码](../examples/ownership_demo.py)

## 拿到训练包后，怎样预测

公开仓库目前提供论文图、方法说明和调用示例。下面的训练需要另行获得完整的 `geofedgnn` 包，以及 Python 3.10 或更新的版本。如果手上有 wheel，在文件所在目录运行下面的安装命令。

```bash
python -m pip install ./geofedgnn-0.1.0-py3-none-any.whl
```

如果拿到的是完整训练源码，则在含有它的 `pyproject.toml` 的目录运行 `python -m pip install -e .`。安装好后，直接运行 `python -m geofedgnn.cli` 就能用自带的 64 街区小图训练三种模型，无需下载城市数据。

在自己的 Python 程序中调用时，训练、预测、打分是三个独立步骤。

```python
import torch
from geofedgnn import HVGeoFedGNN, load_dataset

torch.set_num_threads(1)
graph, ownership = load_dataset()      # 小图，以及每个街区和每列特征归谁
model = HVGeoFedGNN(n_clusters=2, head_scope="local", rounds=20, v_rounds=2,
                    hidden_dim=8, embedding_dim=4, seed=27)
model.fit(graph, ownership)            # 在允许的本地数据上训练
prediction = model.predict()          # 每个街区一个预测值，顺序与输入一致
print(prediction[graph.test_mask][:3]) # 看前三个测试街区的预测
print(model.metrics("test"))           # 只在测试街区上算 R²、RMSE、MAE
```

想看同一批街区换成 V 或 H 后会怎样，在上述环境中回到公开仓库根目录，运行 `python examples/train_mini.py`。它会打印同一个测试街区的实际值、三种模型各自的预测，以及各模型在全部 12 个测试街区上的指标。这里用的是合成数据，伦敦论文结果见首页。[三种模型的完整调用示例](../examples/train_mini.py) · [伦敦结果](../README.md#london-health-results)

## 换成自己的城市

可以把城市图存成一个数值型 NPZ 文件，然后用 `graph, ownership = load_dataset("my_city.npz")` 代替无参数的加载语句。文件至少需要以下字段。

| 字段 | 如何填写 |
| --- | --- |
| `x`、`y` | `x` 每行是一个街区，每列是一项特征。`y` 是按同样顺序排列的目标值，每个街区一个。 |
| `edge_index` | 两行整数。第一行是边的起点，第二行是终点。若两个方向都相邻，则两个方向各写一条。 |
| `train_mask`、`val_mask`、`test_mask` | 三个长度等于街区数的布尔数组，分别标出训练、验证、测试街区，同一街区最多属于其中一组。 |
| `feature_owner`、`client_id` | 前者给每一列特征指定所属机构，后者给每一个街区指定所属辖区。两套编号分别从 0 开始并连续。 |
| `availability`（可选） | 行是辖区，列是机构。1 表示该机构在这个区可用，0 表示缺失。省略时默认所有机构在所有区都可用。 |

项目联系人为 Minwei Zhao。[m.zhao@connect.hkust-gz.edu.cn](mailto:m.zhao@connect.hkust-gz.edu.cn)
