# AI-Based Product Recommendation System

## Overview

This project implements a machine-learning-based product recommendation system using:

- User clustering (K-Means)
- User-based collaborative filtering
- Cosine similarity

## Dataset

- Users: 200+
- Products: 20+
- Ratings matrix generated from user-product interactions

## Methodology

1. Data preprocessing
2. User clustering using K-Means
3. Similarity computation using cosine similarity
4. Personalized recommendation generation

## Output

- Cluster visualization of users
- Top-N product recommendations for a given user
- Recommendations saved as CSV

## Tech Stack

- Python
- Pandas
- Scikit-learn
- Matplotlib

## How to Run

```bash
pip install -r requirements.txt
python user_clustering.py
python recommendation_output.py
python model_evaluation.py
```

## Model Evaluation

The recommendation system was evaluated using a train-test split and three ranking metrics:

- Precision@3
- Recall@3
- F1-Score@3

Ratings of 4 or 5 were considered relevant.

### Performance Comparison

| Metric | Collaborative Filtering | Average-Rating Baseline |
|---|---:|---:|
| Precision@3 | 0.0513 | 0.0769 |
| Recall@3 | 0.1538 | 0.2308 |
| F1-Score@3 | 0.0769 | 0.1154 |

### Observations

The average-rating baseline performed better than collaborative filtering on the current dataset.

This highlights opportunities to improve the collaborative filtering algorithm and recommendation quality.

**Note:** Results are preliminary and based on a relatively small evaluation dataset.
