# LUMA — Luminosity Machine-Learning Algorithm



**LUMA** is a modular, reproducible deep-learning pipeline for the automated detection and classification of strong gravitational lenses in astronomical FITS imaging.



## Key Features



- **Physical FITS Preprocessing:** Automated HDU validation, NaN/Inf sanitization, dynamic percentile clipping ($P_1$–$P_{99}$), non-linear contrast stretching ($\gamma = 0.5$ power-law and $\text{arcsinh}$), 2D median spatial filtering, CLAHE enhancement, and heuristic adaptive resizing ($60 \times 60$).

- **Compact Hierarchical CNN:** Three convolutional blocks with Batch Normalization, ReLU, Max Pooling, progressive Dropout, and Global Average Pooling (GAP) to maintain resolution independence.

- **Robust Training & Inference:** Class-weighted Cross-Entropy loss, AdamW optimizer with gradient clipping, One-Cycle learning rate scheduling, Early Stopping, and 8-fold geometric Test-Time Augmentation (TTA).

- **Post-Prediction Physical Diagnostics:** Automated FITS header metadata extraction coupled with tabular Machine Learning classifiers (Random Forest, XGBoost, Logistic Regression, SVC, KNN) to investigate false-negative regimes in parameter space.

- **Dual Interface:** Full-featured Command-Line Interface (`click` / `rich-click`) and a thread-safe desktop control panel (`tkinter` / `ttk`).



## Project Structure



```text

luma/

├── pyproject.toml           # Poetry build configuration and dependencies

├── settings.json            # Declarative runtime configuration

├── main.py                  # CLI entry point

├── version.py               # Semantic versioning helper

├── luma_pipeline.py         # Workflow orchestration and stage dispatching

├── luma_gui.py              # Tkinter graphical user interface

├── cli/                     # Click CLI subcommands

├── luma/                    # Core scientific package

│   ├── __init__.py

│   ├── luma_decorators.py   # Conditional profiling and debug decorators

│   ├── luma_data_utils.py   # FITS I/O, preprocessing, and PyTorch DataLoaders

│   ├── luma_model_utils.py  # CNN architecture, loss, and training loop

│   └── luma_stats_utils.py  # FITS metadata extraction and tabular ML analysis

└── tests/                   # Automated PyTest suite (~97% coverage)

```



## Installation



LUMA uses [Poetry](https://python-poetry.org/) for dependency management (Python $\ge 3.12, < 3.15$):



```bash

git clone https://github.com/gvdmetalachille/LUMA_AstroNN.git

cd LUMA_AstroNN

poetry install

```



## Usage



### Command-Line Interface (CLI)

```bash

# Run the full pipeline end-to-end

poetry run luma run



# Run individual stages

poetry run luma prepare

poetry run luma train

poetry run luma evaluate

poetry run luma predict

poetry run luma stats



# Inspect hardware/CUDA environment

poetry run luma diagnostic

```



### Graphical User Interface (GUI)

```bash

poetry run luma gui

```



## Testing



Run the full test suite with coverage reporting:



```bash

poetry run pytest tests -v --cov=. --cov-report=term-missing

```



## Citation



If you use LUMA in your research, please cite:



> G. V. Donatiello, A. A. Nucita, F. De Paolis, A. Franco, F. Strafella, *"LUMA: A CNN for strong gravitational lens searches in astronomical imaging"*, *Astronomy and Computing*, 2026, DOI: `10.1016/j.ascom.2026.101198`.



## License



This project is released under the MIT License. See the `LICENSE` file for details.
