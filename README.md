# MC3WD-SEGBC

**English** · [简体中文](README.zh-CN.md)

**A High-Dimensional Feature Evaluation Framework for YOLO**

MC3WD-SEGBC (Manifold Collision 3WD Semantic-Entropy GBC) combines semantic entropy-driven granular-ball computing with three-way decisions based on cross-class manifold collisions. It analyzes the semantic organization and class boundaries of high-dimensional YOLO instance features. The framework introduces visual–semantic fidelity (VSF) to evaluate how well low-dimensional projections preserve geometric structure and maintain semantic consistency within neighborhoods.

This repository contains the method, algorithms, experimental results, CSV data, and figures.

## Motivation

Detection accuracy measures model performance, and two-dimensional scatterplots show how projected features are distributed. Visual separation in a t-SNE or UMAP projection gives limited insight into whether the projection preserves high-dimensional neighborhoods. It can also obscure boundary conflicts caused by long-tailed distributions, semantic entanglement, or manifold anisotropy.

The framework analyzes class boundaries using granular-ball coverage and cross-class collisions in the original high-dimensional space. It evaluates low-dimensional representations with a separate measure of projection quality.

## Core Methods

- **Semantic entropy-driven granulation.** The framework averages predicted class probabilities to compute the semantic entropy of each granular ball. Binary splits subject to an information gain criterion produce semantically coherent local representations.
- **Robust granular-ball coverage.** The 95th percentile of distances from the ball center defines its effective coverage radius, reducing the influence of tail samples and outliers.
- **Three-way partitioning via cross-class manifold collisions.** Collisions between granular balls with different dominant classes, together with which samples the balls actually cover, determine the positive (POS), boundary (BND), and negative (NEG) regions.
- **Visual–semantic fidelity (VSF).** VSF combines geometric-topological fidelity (GTF) and semantic neighborhood homogeneity (SNH). The framework can also integrate VSF across multiple neighborhood sizes.

## Workflow

```mermaid
flowchart TD
    A["Annotated object instances and a pretrained YOLO model"] --> B["Joint training and manifold alignment"]
    B --> C["Crop objects and extract backbone features"]
    C --> D["Apply global average pooling for features X and collect predicted probabilities P"]
    D --> E["Recursively construct granular balls using semantic entropy"]
    E --> F["Detect cross-class granular-ball collisions"]
    F --> G["Partition samples into POS, BND, and NEG"]
    D --> H["Compute low-dimensional projection Y"]
    D --> I["Evaluate GTF, SNH, and VSF"]
    H --> I
    G --> J["Visualize feature structure and boundaries"]
    H --> J
```

Training settings, feature extraction, and evaluation steps are detailed in the [experimental protocol](docs/reproducibility.md).

## Main Experimental Results

The experiments use 16,873 samples from nine COCO classes. They cover five model sizes (n, s, m, l, and x) for YOLO11, YOLOv12, and YOLO26. The detailed analysis of the framework focuses on YOLO11n, YOLO11x, and YOLO26x.

| Model | Silhouette ↑ | VSF ↑ | GTF ↑ | SNH ↑ | BND Rate (%) ↓ |
| --- | --- | --- | --- | --- | --- |
| YOLO11n | 0.425 | 0.829 | 0.735 | 0.916 | 10.05 |
| YOLO11x | 0.597 | 0.845 | 0.769 | 0.921 | 1.82 |
| YOLO26x | 0.654 | 0.865 | 0.769 | 0.961 | 0.30 |

Across these three models, YOLO26x had the highest silhouette score, VSF, and SNH and the lowest BND rate. Its GTF matched that of YOLO11x. Under this experimental setup, the results indicate greater semantic neighborhood homogeneity and fewer cross-class boundary conflicts. See the [experimental results and metric definitions](docs/experiments.md).

### Feature Distributions and Three-Way Boundaries

The figures show class projections, the three decision regions, and collision points.

| YOLO11n | YOLO11x | YOLO26x |
| --- | --- | --- |
| ![YOLO11n features and three-way boundaries](assets/figures/image1.jpeg) | ![YOLO11x features and three-way boundaries](assets/figures/image2.jpeg) | ![YOLO26x features and three-way boundaries](assets/figures/image3.jpeg) |

## Documentation and Data

- [Method, equations, and three algorithms](docs/method.md)
- [Experimental setup, five complete tables, and ablation figures](docs/experiments.md)
- [Experimental configuration and evaluation workflow](docs/reproducibility.md)
- [Paper details and 26 references](docs/references.md)
- [Experimental data in CSV format](results/README.md)
- [Experimental figures and figure index](assets/figures/README.md)

```text
.
├── README.md
├── README.zh-CN.md
├── docs/
│   ├── method.md
│   ├── experiments.md
│   ├── reproducibility.md
│   └── references.md
├── results/
│   ├── README.md
│   └── table*.csv
└── assets/figures/
    ├── README.md
    └── image1.jpeg … image19.jpeg
```

## Future Work

Future work includes extending the evaluation to other detection architectures and to segmentation, tracking, and multimodal tasks. It also includes assessing structure preservation and boundary analysis across different data distributions and projection settings.

## Authors

Junyi Wu, Weizheng Wang, Yi Jiang, Zitong Shen, Xiaoan Shi, and Liqin Tian. Author affiliations, funding, and correspondence details are listed in the [paper information](docs/references.md).
