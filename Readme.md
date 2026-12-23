# Is Meta-Path Attention an Explanation? Evidence of Alignment and Decoupling in Heterogeneous GNNs

## Introduction

This repository based on MetaXplain, implements several explainable graph neural network models, and applies them to heterogeneous GNNs.
We do fair comparison between different models and evaluate their performance on several benchmark datasets.

We also introduce MP-AEA (see example: align_gard_attention_HAN_GCN.py)

If you find this repository useful, please cite it (we will update it soon):

```bibtex
@article{
jiang2026is,
title={Is Meta-Path Attention an Explanation? Evidence of Alignment and Decoupling in Heterogeneous {GNN}s},
author={Maiqi Jiang and Noman Ali and Yiran Ding and Avinash Sahu and Yanfu Zhang},
journal={Transactions on Machine Learning Research},
issn={2835-8856},
year={2026},
url={https://openreview.net/forum?id=g9cnIFAYB3},
note={}
}
```

## Requirements

- Python 3.10
- Pytorch (developed with 2.3.0)
- Cuda 11 or higher (if you want to use GPU. Not sure about the lower version of Cuda)
- Numpy

Note: Pytorch seems to do a lot of changes in the sparse tensor (Compared to the previous version), and give
a better support for the sparse tensor, which we rely on. So the elder version of Pytorch may not work with this code.

Note: Currently, we not rely on other common libraries like `torch_geometric`, `dgl`, etc. We hope to make the code more
compatible with different environments. But if it is tough to implement the model without these libraries in the future,
we will use them.


## Dataset

### GTN Datasets

We use GTN datasets, including ACM, DBLP, IMDB, available at
[GTN](https://github.com/seongjunyun/Graph_Transformer_Networks).

### Create edge directions

We notice that many heterogeneous models require the edge direction. We provide an open API to create the edge
direction:

```python
from utils import edge_direction_creation

edge_direction_creation.process_node_classification_dataset_to_edge_directions(dataset_path={"Your dataset"},
                                                                               label_path={"Your labels.pkl file"})
```

## Run the code

To run the code, you can use the following command:

```bash
python main.py --dataset {dataset_name} --model {model_name} --explainer {explainer_name} --random_seed {seed}
```

You can do some customization by
changing `./dataset_configs/{dataset_name}.json`, `./model_configs/{model_name}_{dataset_name}.json`
and `./explainer_configs/{explainer_name}_{model_name}_{dataset_name}.json`.

Note: Although we recommend using `./explainer_configs/{explainer_name}_{model_name}_{dataset_name}.json` to set
the details for different models and datasets, you can just use `./explainer_configs/{explainer_name}.json` to set the
new model and dataset. You can just provide the `./explainer_configs/{explainer_name}.json` if you design a new
explainer.

More details can be found in the `python main.py -h`.

### Multi-run

You can run multiple experiments by using the following command:

```bash
python main_multiple_times.py --dataset {dataset_name} --model {model_name} --explainer {explainer_name} --random_seed {seeds}
```

Seeds should be a list of integers, e.g., `--random_seed 1 2 3 4 5`.

We also offer some customization settings in `python main_multiple_times.py -h`. For example, you can find setting that
allows you to run the experiments in different model settings, and then you do not need to give the random seeds.

## Explainer

Dataset: ACM, DBLP, IMDB, Amazon

Model: HAN (with GAT), HAN (with GCN), SeHGNN

Explainer: GNNExplainer, Grad, HENCEX, xPath, SubgraphX, GraphSVX, GNNShap, PGMExplainer

See configs for actual name in args.

Note: some explainers are not suitable for these datasets. We just leave them  


### Explainers:

Here are related explainers and you can cite them. 

#### Homogeneous Graph

GNNShap

```bibtex
@inproceedings{akkas2024gnnshap,
  title={Gnnshap: Scalable and accurate gnn explanation using shapley values},
  author={Akkas, Selahattin and Azad, Ariful},
  booktitle={Proceedings of the ACM web conference 2024},
  pages={827--838},
  year={2024}
}
```

GraphSVX

```bibtex
@inproceedings{duval2021graphsvx,
  title={Graphsvx: Shapley value explanations for graph neural networks},
  author={Duval, Alexandre and Malliaros, Fragkiskos D},
  booktitle={Joint European conference on machine learning and knowledge discovery in databases},
  pages={302--318},
  year={2021},
  organization={Springer}
}
```

PGMExplainer

```bibtex
@article{vu2020pgm,
  title={Pgm-explainer: Probabilistic graphical model explanations for graph neural networks},
  author={Vu, Minh and Thai, My T},
  journal={Advances in neural information processing systems},
  volume={33},
  pages={12225--12235},
  year={2020}
}
```

GNNExplainer

```bibtex
@article{Ying2019GNNExplainerGE,
    title = {GNNExplainer: Generating Explanations for Graph Neural Networks},
    author = {Rex Ying and Dylan Bourgeois and Jiaxuan You and Marinka Zitnik and Jure Leskovec},
    journal = {Advances in neural information processing systems},
    year = {2019},
    volume = {32},
    pages = {
    9240-9251
        },
    url = {https://api.semanticscholar.org/CorpusID:202572927}
}
```

SubgraphX

```bibtex
@inproceedings{Yuan2021OnEO,
    title = {On Explainability of Graph Neural Networks via Subgraph Explorations},
    author = {Hao Yuan and Haiyang Yu and Jie Wang and Kang Li and Shuiwang Ji},
    booktitle = {International Conference on Machine Learning},
    year = {2021},
    url = {https://api.semanticscholar.org/CorpusID:231861768}
}
```

Grad

```bibtex
@article{Selvaraju2016GradCAMVE,
    title = {Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization},
    author = {Ramprasaath R. Selvaraju and Abhishek Das and Ramakrishna Vedantam and Michael Cogswell and Devi Parikh and Dhruv Batra},
    journal = {International Journal of Computer Vision},
    year = {2016},
    volume = {128},
    pages = {336 - 359},
    url = {https://api.semanticscholar.org/CorpusID:15019293}
}
```

The applicable version for GNN is:

```bibtex
@INPROCEEDINGS{8954227,
    author = {Pope, Phillip E. and Kolouri, Soheil and Rostami, Mohammad and Martin, Charles E. and Hoffmann, Heiko},
    booktitle = {2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    title = {Explainability Methods for Graph Convolutional Neural Networks},
    year = {2019},
    volume = {},
    number = {},
    pages = {10764-10773},
    keywords = {Deep Learning;Deep Learning},
    doi = {10.1109/CVPR.2019.01103} }
```

#### Heterogeneous Graph

xPath

```bibtex
@inproceedings{li2023towards,
  title={Towards fine-grained explainability for heterogeneous graph neural network},
  author={Li, Tong and Deng, Jiale and Shen, Yanyan and Qiu, Luyu and Yongxiang, Huang and Cao, Caleb Chen},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={37},
  number={7},
  pages={8640--8647},
  year={2023}
}
```

CE-based

```bibtex
@article{Khler2024UtilizingDL,
  title={Utilizing Description Logics for Global Explanations of Heterogeneous Graph Neural Networks},
  author={Dominik K{\"o}hler and Stefan Heindorf},
  journal={ArXiv},
  year={2024},
  volume={abs/2405.12654},
  url={https://api.semanticscholar.org/CorpusID:269930057}
}
```

CF-HGExplainer

```bibtex
@article{Yang2023CounterfactualLO,
  title={Counterfactual Learning on Heterogeneous Graphs with Greedy Perturbation},
  author={Qiang Yang and Changsheng Ma and Qiannan Zhang and Xin Gao and Chuxu Zhang and Xiangliang Zhang},
  journal={Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year={2023},
  url={https://api.semanticscholar.org/CorpusID:260499632}
}
```

Will be implemented if the authors really provide the code. Currently, the author repository is empty.

```github
https://github.com/gitdevqiang/CF-HGExplainer
```

HENCE-X

```bibtex
@article{Lv2023HENCEXTH,
  title={HENCE-X: Toward Heterogeneity-agnostic Multi-level Explainability for Deep Graph Networks},
  author={Gengsi Lv and C. Zhang and Lei Chen},
  journal={Proc. VLDB Endow.},
  year={2023},
  volume={16},
  pages={2990-3003},
  url={https://api.semanticscholar.org/CorpusID:261197657}
}
```
