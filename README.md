# Spectral Learning

A Python project for exploring wine-quality data and applying dimensionality reduction with PCA and SVD.

## Project Structure

- `main.py` — Entry point that validates the wine dataset and prepares it as a standardized matrix.
- `data/` — Red and white wine CSV files and the combined dataset.
- `models/` — PCA and SVD implementations.
- `utils/` — Data loading, matrix preparation, clustering, and visualization helpers.
- `requirements.text` — Python package dependencies.

## Requirements

- Python 3.10 or newer
- `pip`

## Installation

Open a terminal in the project directory:

```bash
cd /home/jbajady/Desktop/spectral-learning
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.text
```

## Run the Project

Start the application with:

```bash
python main.py
```

The program will:

1. Combine `winequality-red.csv` and `winequality-white.csv` if `wine_quality.csv` is missing.
2. Load and validate the combined dataset.
3. Check data types, missing values, distribution, and duplicate rows.
4. Standardize the data and print the resulting NumPy matrix.

For deactivated environments, exit the virtual environment with:

```bash
deactivate
```

## Notes

The dependency file is named `requirements.text` rather than the conventional `requirements.txt`, so use that exact filename when installing packages.