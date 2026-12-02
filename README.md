# Amazon Book Recommendation System


## Data source

Amazon-Book is a processed implicit-feedback dataset distributed with [LightGCN](https://github.com/kuandeng/LightGCN), derived from [Amazon reviews](https://jmcauley.ucsd.edu/data/amazon/). The format and full dataset counts are documented by [DHG](https://deephypergraph.readthedocs.io/en/latest/_modules/dhg/data/amazon.html).

The original reduction script retains user IDs 0–10000 and book IDs 0–20000; it is an ID-range subset, not a random sample. Each nonempty row starts with a user ID followed by book IDs. The data contains no book titles, explicit ratings, or timestamps. Training data is used to construct the graph; test data is reserved for later offline evaluation. Seven test users have no training history.

The data-loading, ID mapping, and CSR construction approach is adapted from `KNN/knn_sklearn.py` and `Project/dataset.py` in the prior group project.

## Run

From the folder containing `main.py`:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m pytest -q
```

On Linux, use `python3 -m venv .venv` and `.venv/bin/python` instead of `.venv\Scripts\python.exe`.


