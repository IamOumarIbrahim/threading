<div align="center">

# Object Recognition in Thread Art

**Oumar Ibrahim**, **Mohamad Khairy**, **Mir Umer Jarwar**, and **Anugrah Shaju**  
*University of Sharjah*

![Status](https://img.shields.io/badge/Status-Research-black)
![Python](https://img.shields.io/badge/Python-3.10%2B-black)
![C++](https://img.shields.io/badge/C%2B%2B-17-black)
![License](https://img.shields.io/badge/License-MIT-black)

<img src="paper/figs/grid_algorithms_10k.png" alt="Ten threading algorithms drawing one scene at 10,000 threads" width="800">

*Figure 1: One scene drawn by all ten threading algorithms at 10,000 threads, ordered from highest to lowest object retention.*

</div>

## Summary

Thread art redraws a photograph as thousands of straight colored lines. This study evaluates how much visual information humans and machine vision models can recognize from thread renderings across 1,000 Common Objects in Context (COCO) scenes. We benchmark ten threading algorithms across thread counts from 2,000 to 20,000 using a Vision-Language Model (VLM), a You Only Look Once (YOLO) detector, and human raters. The best algorithm retains 69.1% of recognizable objects for VLMs, whereas algorithm selection matters twice as much as a fivefold increase in thread count.

## Key results

Algorithm choice affects object retention twice as much as adding five times more threads, with thread painter retaining the highest percentage of recognizable objects.

| Algorithm | VLM Thread Recall / % | VLM Original Recall / % | VLM Retention / % | YOLO Retention / % | Notes |
|:---|---:|---:|---:|---:|:---|
| thread painter | **62.6** | 90.7 | **69.1** | **26.4** | Highest object retention across models |
| greedy residual | 47.7 | 84.4 | 56.5 | 25.6 | Strong candidate line placement |
| quadtree hatch | 26.3 | 88.3 | 29.8 | 7.4 | Hatches busy quadtree image cells |
| radon peel | 23.2 | 85.6 | 27.0 | 7.6 | Iteratively extracts linear density |
| greedy error | 21.6 | 85.9 | 25.2 | 3.0 | Extends rays from high-error points |
| flow streamlines | 19.6 | 90.4 | 21.7 | 3.9 | Follows edge vector fields |
| edge tangent | 18.0 | 89.4 | 20.1 | 2.5 | Fixed segments along strong edges |
| scanline dashes | 13.8 | 88.6 | 15.5 | 0.0 | Row-wise dash distribution |
| anchor web | 3.4 | 83.6 | 4.1 | 0.0 | Links keypoints with straight segments |
| stipple tour | 2.1 | 89.3 | 2.4 | 0.0 | Nearest-neighbor stipple path |

## Figures

<p align="center">
  <img src="paper/figs/grid_best_worst.png" alt="Comparison of best and worst algorithms" width="750"><br>
  <em>Figure 2: Visual comparison of the highest-retention algorithm (thread painter), the best balance of recall and efficiency, and the lowest-retention method (stipple tour) across thread counts.</em>
</p>

<p align="center">
  <img src="reports/figures/07_quality_vs_cost_pareto.png" alt="Pareto frontier of quality versus drawing cost" width="750"><br>
  <em>Figure 3: Pareto frontier comparing object detection quality against drawing computation time across threading algorithms.</em>
</p>

## Reproduce

Ensure you have Python 3.10 or newer and a C++17 compiler (GCC on Linux or MSVC on Windows). A CUDA-capable graphics processing unit (GPU) is recommended for YOLO benchmark runs.

```bash
# Clone the repository
git clone https://github.com/IamOumarIbrahim/threading.git
cd threading

# Install Python dependencies
pip install -r requirements.txt

# Download COCO val2017 validation dataset
python src/download_dataset.py -n 5000

# Build the native C++ threader
g++ -O2 -std=c++17 -I native native/threader.cpp -o build/threader

# Run the threading detection benchmark
python src/run_threaded_experiment.py

# Generate report graphs and paper data
python analysis/make_graphs.py
python analysis/plot_normalised.py
python paper/scripts/make_data.py
python paper/scripts/make_efficiency.py
```

<details>
<summary>Repository layout</summary>

```text
├── analysis/             # Graph generation scripts for benchmark reports
├── config/               # Benchmark and recognition study configurations
├── docs/                 # Algorithm documentation and experimental findings
├── IMAGE_DATASET/        # Manifests and labels for study round 1
├── IMAGE_DATASET_EXTRA/  # Manifests and labels for study round 2
├── models/               # YOLO nano detection model weights
├── native/               # Native C++ threader engine source code
├── paper/                # IEEE conference manuscript source, scripts, and figures
├── recognition/          # Human rater recognition study web app and scoring
├── reports/              # Benchmark evaluation reports and generated charts
├── src/                  # Python dataset downloading and evaluation pipeline
└── tests/                # Automated pytest test suites
```

</details>

## Citation

```bibtex
@article{ibrahim2026filography,
  author       = {Oumar Ibrahim and Mohamad Khairy and Mir Umer Jarwar and Anugrah Shaju},
  title        = {Object Recognition in Thread Art by Humans, Vision-Language Models and Object Detectors},
  institution  = {University of Sharjah},
  year         = {2026},
  howpublished = {\url{https://github.com/IamOumarIbrahim/threading}}
}
```

## Affiliation & License

Oumar Ibrahim, Mohamad Khairy, Mir Umer Jarwar, and Anugrah Shaju — University of Sharjah. Released under the [MIT License](LICENSE).
