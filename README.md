# Recognizing clothing under image degradation

Fashion-MNIST: a pruned decision tree, an MLP and a compact CNN compared on clean,
blurred and partly occluded test images, plus k-means clustering of image representations.

## Set up in PyCharm
1. **File > Open** and choose this folder.
2. **Settings > Project > Python Interpreter > Add Interpreter > Virtualenv** (Python 3.10+).
3. Open the PyCharm terminal and run `pip install -r requirements.txt`.
4. Get the data (below), then choose **run_all** in the run menu and press Run.

Without PyCharm: `pip install -r requirements.txt && python run_all.py`.

## Get the data
Kaggle dataset: <https://www.kaggle.com/datasets/zalando-research/fashionmnist>

With the Kaggle CLI (first create an API token in your Kaggle account settings and
follow the instructions Kaggle shows for storing it; never commit the token):

    kaggle datasets download -d zalando-research/fashionmnist -p data --unzip

Or download the ZIP in the browser and put `fashion-mnist_train.csv` and
`fashion-mnist_test.csv` in `data/`. The loader also accepts the four original `.gz`
files from <https://github.com/zalandoresearch/fashion-mnist>.

**Note:** the committed results were produced from the original `.gz` files. The Kaggle
CSVs hold the same dataset, but if their row order differs, the train/validation split
and therefore the numbers will differ slightly. Re-run and update the report if so.

## Files
| File | What it does |
|---|---|
| `config.py` | seeds, paths, stress-test candidates |
| `data.py` | loading, stratified split, duplicate removal |
| `corruptions.py`, `features.py`, `models.py` | transformations, tree descriptors, networks |
| `01_audit.py` | balance, duplicates, similar classes |
| `02_train_tree.py` | tree search and pruning |
| `03_train_networks.py` | MLP and CNN search; 3 seeds, with and without augmentation |
| `03b_calibrate_stress.py` | fixes corruption strengths on validation |
| `04_stress_test.py` | paired test evaluation and bootstrap |
| `05_clustering.py` | CNN embeddings vs PCA pixels |
| `06_figures.py` | all figures |

Outputs go to `results/` (JSON, including per-class recall and all confusion matrices),
`figures/` and `checkpoints/`.

The full run took roughly 1.5 hours on 2 CPU cores. Exact numbers can vary slightly
between machines and library versions.
