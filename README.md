# Customer Segmentation Dashboard

A complete internship-style customer segmentation dashboard built with Python, Streamlit, Pandas, NumPy, Scikit-Learn, and Plotly.

## Project Overview

This repository provides a self-contained customer analytics dashboard that:

- Loads customer data from a CSV file
- Generates a sample dataset automatically if `data/customers.csv` is missing
- Cleans and preprocesses customer data
- Trains a K-Means clustering model and saves it as `models/kmeans_model.pkl`
- Uses the Elbow Method to identify the optimal number of clusters
- Defines business segments: Premium, Loyal, Regular, and Budget Customers
- Displays interactive visualizations through a modern dark-themed Streamlit dashboard

## Structure

```
customer-segmentation/
├── assets/
│   └── screenshots/
│       └── .gitkeep
├── dashboard/
│   └── app.py
├── data/
│   └── .gitkeep
├── logs/
│   └── .gitkeep
├── models/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── modeling.py
│   └── prediction.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Setup

1. Create a Python virtual environment.

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Run the dashboard.

```bash
streamlit run dashboard/app.py
```

## 🚀 How to Run

### Prerequisites

Make sure you have the following installed:

* Python 3.10 or later
* Git (optional, only for cloning)

Verify installation:

```bash
python --version
```

---

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/customer-segmentation.git
cd customer-segmentation
```

Or download the ZIP file and extract it.

---

### 2. Install Required Packages

```bash
pip install -r requirements.txt
```

Wait until all dependencies are installed successfully.

---

### 3. Launch the Dashboard

```bash
python -m streamlit run dashboard/app.py
```

---

### 4. Open in Browser

After running the command, Streamlit will automatically open in your browser.

If it does not open automatically, visit:

```text
http://localhost:8501
```

---

## Troubleshooting

### Streamlit Command Not Found

Use:

```bash
python -m streamlit run dashboard/app.py
```

instead of:

```bash
streamlit run dashboard/app.py
```

---

### Missing Dependencies

Reinstall requirements:

```bash
pip install -r requirements.txt
```

---

### Reset Project

Delete the model file and rerun:

```text
models/kmeans_model.pkl
```

The application will automatically retrain the model on startup.

---

## Quick Start

```bash
git clone <repository-url>
cd customer-segmentation
pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```


## Features

- Overview metrics and dataset summary
- Customer analytics charts with Plotly
- Segmentation exploration using K-Means and the Elbow Method
- Live segment prediction form for new customer profiles
- Business recommendations for each customer segment

## Notes

- If `data/customers.csv` does not exist, the app generates a synthetic customer dataset automatically.
- The trained clustering model is saved to `models/kmeans_model.pkl` on first run.
- Application logs are written to `logs/app.log`.
- The project is designed to run without any external database.
