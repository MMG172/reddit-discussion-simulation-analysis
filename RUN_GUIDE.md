# Project Run Guide

This repository demonstrates the analytical and simulation workflow used in the Reddit Discussion Simulation and Analysis capstone.

Raw Reddit data is excluded from the public repository for privacy and ethical reasons. Running the complete pipeline therefore requires access to a locally stored cleaned dataset.

## Installation

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## Pipeline Order

### 1. Data Preprocessing

```bash
python data_preproc.py
```

Cleans and structures the raw Reddit discussion data.

### 2. Exploratory Data Analysis

```bash
python data_eda.py
```

Generates summary statistics and visualisations describing user activity, engagement and discussion structure.

### 3. Empirical Feature Extraction

```bash
python extract_real_features.py
```

Extracts aggregated behavioural and structural features from the real discussion data to inform the simulation settings.

### 4. Simulated Agent Initialisation

```bash
python agent_initialize.py
```

Creates simulated users using activity levels and persona settings informed by the real dataset.

### 5. Discussion Simulation

```bash
python simulate_trial_structure.py
```

Runs the AI-driven discussion simulation using rule-based interaction logic and language-model-generated responses.

### 6. Configuration Experiments

```bash
python compare_structure_configs.py
python compare_visibility_configs.py
python compare_root_saturation.py
python compare_seed_post_configs.py
python multi_seed_best_baseline.py
```

Tests alternative simulation settings and produces aggregated comparison results.

### 7. Distribution Evaluation

```bash
python compute_ks_visibility.py
```

Uses distribution-based testing to compare selected interaction patterns in the real and simulated discussions.

## Important Notes

- Raw Reddit data, usernames and identifiable post or comment information are not included in this public repository.
- Some scripts require local file paths or input filenames to be updated before execution.
- Detailed simulation logs and raw model outputs are excluded to keep the repository concise and privacy-conscious.
- Aggregated results and visualisations are included to demonstrate the analysis and evaluation workflow.