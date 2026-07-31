# Reddit Discussion Simulation and Analysis

An applied data science capstone exploring whether a data-informed, AI-driven simulation can reproduce key patterns observed in real Reddit discussions.

The project uses discussions surrounding the **2025 Met Gala** as a case study, combining exploratory data analysis, behavioural feature extraction, rule-based interaction logic and language-model-generated responses.

## Project Overview

The analysed dataset contained:

- **447 discussion records**
- **19 posts**
- **428 comments**
- **328 unique authors**

The project examined how online discussions form and evolve through patterns such as activity levels, engagement, reply behaviour and thread structure. These findings were then used to design and evaluate an initial conversation simulation prototype.

## Project Workflow

1. Collected and cleaned Reddit discussion data.
2. Explored activity, engagement and thread-level patterns.
3. Extracted empirical features from real discussions.
4. Created simulated users using data-informed activity and persona settings.
5. Combined rule-based interaction logic with language-model-generated replies.
6. Tested multiple simulation configurations.
7. Compared simulated discussion structures with real Reddit behaviour.

## Key Contributions

- Built a structured analytical dataset from raw Reddit discussions.
- Developed an exploratory analysis pipeline for user activity, engagement and reply structure.
- Extracted real-world behavioural features to inform simulation parameters.
- Developed an AI-driven discussion simulation prototype.
- Compared visibility, root-reply saturation, seed-post and multi-seed configurations.
- Evaluated simulation outputs using summary statistics, structural comparisons and distribution-based tests.

## Selected Results

The analysis identified a clear concentration of discussion activity around the main event date, with comments accounting for most activity.

![Daily Reddit activity](eda_daily_activity.png)

The initial simulation reproduced the overall distinction between posts, comments, top-level replies and nested replies, although it generated lower interaction volumes than the real dataset. This highlighted areas for further calibration and experimentation.

![Real versus simulated discussion structure](real_vs_sim_structure.png)

## Repository Structure

### Data preparation and analysis

- `data_preproc.py` — data cleaning and preprocessing
- `data_eda.py` — exploratory data analysis and visualisation
- `extract_real_features.py` — extraction of behavioural and structural features
- `derived_features/` — aggregated features and configuration suggestions

### Simulation components

- `agent_initialize.py` — simulated user-agent initialisation
- `personas.py` — persona definitions
- `prompt_template.py` — prompt construction
- `llm_reply_generator.py` — language-model reply generation
- `sim_config.py` — simulation settings
- `simulate_trial_structure.py` — discussion simulation execution

### Evaluation and experimentation

- `compare_structure_configs.py`
- `compare_visibility_configs.py`
- `compare_root_saturation.py`
- `compare_seed_post_configs.py`
- `multi_seed_best_baseline.py`
- `compute_ks_visibility.py`

The output folders contain aggregated experiment summaries and comparison results.

## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- SciPy
- PyTorch
- Hugging Face Transformers
- Natural Language Processing
- Large Language Models
- Exploratory Data Analysis
- Simulation and Experimental Evaluation

## Data and Privacy

Raw Reddit text, usernames and identifiable post or comment information are not included in this public repository.

The repository contains source code, aggregated features, summary outputs and visualisations sufficient to demonstrate the analytical and simulation workflow.

## Limitations

This is an initial research prototype rather than a production social simulation system. The dataset represents a limited event-specific case study, and the simulated discussion volume and behaviour require further calibration before broader conclusions can be drawn.

## Future Development

Potential extensions include:

- testing the framework across additional events and communities
- improving persona and activity modelling
- evaluating semantic similarity and sentiment alignment
- expanding multi-seed experiments
- testing larger or alternative language models
- improving reproducibility through a fully automated pipeline

## Author

**Miya Mariam George**  
Master of Data Science Candidate  
The University of Queensland