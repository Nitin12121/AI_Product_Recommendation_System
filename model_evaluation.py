
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Load ratings
ratings = pd.read_csv("data/ratings.csv")

# Handle duplicate user-product ratings
ratings = ratings.groupby(
    ["user_id", "product_id"],
    as_index=False
)["rating"].mean()

# Step 1: Split data into training and testing sets
train_data = []
test_data = []

for user_id, group in ratings.groupby("user_id"):

    if len(group) < 2:
        continue

    test_count = max(1, int(len(group) * 0.2))

    test_sample = group.sample(
        n=test_count,
        random_state=42
    )

    train_sample = group.drop(test_sample.index)

    train_data.append(train_sample)
    test_data.append(test_sample)

train_data = pd.concat(train_data)
test_data = pd.concat(test_data)

# Step 2: Calculate product popularity
product_popularity = (
    train_data.groupby("product_id")["rating"]
    .mean()
    .sort_values(ascending=False)
)

# Step 3: Create user-product matrix
user_product = train_data.pivot_table(
    index="user_id",
    columns="product_id",
    values="rating",
    fill_value=0
)

# Step 4: Calculate user similarity
similarity = cosine_similarity(user_product)

similarity_df = pd.DataFrame(
    similarity,
    index=user_product.index,
    columns=user_product.index
)

# Step 5: Generate collaborative filtering recommendations
def recommend(user_id, top_n=3):

    similar_users = (
        similarity_df[user_id]
        .drop(index=user_id)
        .sort_values(ascending=False)
    )

    similar_users = similar_users[similar_users > 0]

    weighted_scores = (
        user_product.loc[similar_users.index]
        .T.dot(similar_users)
    )

    rated_products = user_product.loc[user_id]
    rated_products = rated_products[rated_products > 0].index

    weighted_scores = weighted_scores.drop(
        labels=rated_products,
        errors="ignore"
    )

    return weighted_scores.sort_values(
        ascending=False
    ).head(top_n).index.tolist()


# Step 6: Evaluate both approaches
K = 3

precisions = []
recalls = []
f1_scores = []

baseline_precisions = []
baseline_recalls = []
baseline_f1_scores = []

for user_id, user_test in test_data.groupby("user_id"):

    actual_relevant = set(
        user_test[user_test["rating"] >= 4]["product_id"]
    )

    if not actual_relevant:
        continue

    # Collaborative filtering
    recommended = recommend(user_id, K)

    hits = len(set(recommended) & actual_relevant)

    precision = hits / K
    recall = hits / len(actual_relevant)

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0

    precisions.append(precision)
    recalls.append(recall)
    f1_scores.append(f1)

    # Popularity-based baseline
    user_rated = set(
        user_product.loc[user_id][
            user_product.loc[user_id] > 0
        ].index
    )

    baseline_recommended = [
        product_id
        for product_id in product_popularity.index
        if product_id not in user_rated
    ][:K]

    baseline_hits = len(
        set(baseline_recommended) & actual_relevant
    )

    baseline_precision = baseline_hits / K
    baseline_recall = baseline_hits / len(actual_relevant)

    if baseline_precision + baseline_recall > 0:
        baseline_f1 = (
            2 * baseline_precision * baseline_recall
            / (baseline_precision + baseline_recall)
        )
    else:
        baseline_f1 = 0

    baseline_precisions.append(baseline_precision)
    baseline_recalls.append(baseline_recall)
    baseline_f1_scores.append(baseline_f1)


# Step 7: Display results
if len(precisions) == 0:
    print("Not enough relevant test data for evaluation.")

else:
    print("\nRECOMMENDATION SYSTEM COMPARISON")
    print("--------------------------------")

    print("\nCollaborative Filtering:")
    print(f"Users evaluated: {len(precisions)}")
    print(f"Precision@3: {sum(precisions)/len(precisions):.4f}")
    print(f"Recall@3:    {sum(recalls)/len(recalls):.4f}")
    print(f"F1-Score@3:  {sum(f1_scores)/len(f1_scores):.4f}")

    print("\nPopularity-Based Baseline:")
    print(f"Precision@3: {sum(baseline_precisions)/len(baseline_precisions):.4f}")
    print(f"Recall@3:    {sum(baseline_recalls)/len(baseline_recalls):.4f}")
    print(f"F1-Score@3:  {sum(baseline_f1_scores)/len(baseline_f1_scores):.4f}")
