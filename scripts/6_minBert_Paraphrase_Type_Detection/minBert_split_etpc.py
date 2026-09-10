import ast
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

def create_binary_labels(dataset):

    # These lables will be dropped
    # These label IDs do not correspond to any valid paraphrase type according to the project specification,
    # so they must be ignored.
    labels_to_drop = [12, 19, 20, 23, 27]

    # Mapping from (1-31) label indices to new indices (0-25), we drop not needed labels
    # Create a mapping from the original label IDs (1-31) to new consecutive indices (0-25).
    # Example:
    # Original labels:
    #   1,2,3,...,11,13,...,31
    # become
    #   0,1,2,...,10,11,...,25
    label_mapping = {}
    current_label_idx = 0

    # Iterate through every possible original label.
    for original_label in range(1, 32):  # Original labels 1 through 31
            
        # Ignore labels that should be removed.
        if original_label not in labels_to_drop:
                
            # Store the new compact index.
            label_mapping[original_label] = current_label_idx
                
            # Move to the next available binary position.
            current_label_idx += 1

    # Convert str lists to actual lists
    # Dataset labels may already be Python lists or stored as strings
    # such as "[6, 25, 29]".
    # Convert string representations safely into actual Python lists.
    def parse_label(x):
        if isinstance(x, str):
            x = ast.literal_eval(x)
        return x

    # Apply parsing to every row in the dataset.
    label_lists = dataset["paraphrase_type_ids"].apply(parse_label)

    # Store binary vectors for every training example.
    labels = []

    # Process each sentence pair independently.
    for label_list in label_lists:

        # Remove duplicate labels using set().
        # Ignore label 0 (not a valid class).
        # Remove labels specified by the project instructions.
        indices = [i for i in set(label_list) if i != 0 and i not in labels_to_drop]

        # Initialize a binary vector of length 26.
        # Every position corresponds to one paraphrase type.
        # Initially all labels are absent.
        bin_vec = [0] * 26  # 26 dim binary vector for each sample

        # Mark every existing paraphrase type.
        for idx in indices:

            # Convert original label ID into compact index.
            mapped_idx = label_mapping[idx]  # Use our mapping to get the index of the label

            # Set the corresponding class to 1,
            # indicating that this paraphrase type exists.
            bin_vec[mapped_idx] = 1

        # Store this sample's multi-label binary representation.
        labels.append(bin_vec)

    return np.array(labels, dtype=np.int64)

# Input file
input_file = "data/etpc-paraphrase-train.csv"

# Output files
train_file = "data/etpc-paraphrase-minBert-split-train.csv"
dev_file = "data/etpc-paraphrase-minBert-split-dev.csv"

# Reproducibility
SEED = 11711

# ------------------------------------------------------------
# Load ETPC
# ------------------------------------------------------------

# Load ETPC training data
train_dataset = pd.read_csv("data/etpc-paraphrase-train.csv")

print(f"Loaded {len(train_dataset)} examples from {input_file}")

# Split 80% train / 20% dev
'''
train_df, dev_df = train_test_split(
    df,
    test_size=0.2,
    random_state=SEED,
    shuffle=True
)
'''

# ------------------------------------------------------------
# Create 26-dimensional multi-label targets for stratified split
# BEFORE splitting the data.
# ------------------------------------------------------------

labels = create_binary_labels(train_dataset)

print(f"Label matrix shape: {labels.shape}")

# ------------------------------------------------------------
# Multi-label stratified 80/20 train/dev split
# ------------------------------------------------------------

msss = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=SEED
)

train_idx, dev_idx = next(
    msss.split(train_dataset, labels)
)

# Keep the original dataframe intact
original_dataset = train_dataset

train_dataset = original_dataset.iloc[train_idx].copy()
dev_dataset = original_dataset.iloc[dev_idx].copy()

# Save both files
train_dataset.to_csv(train_file, index=False)
dev_dataset.to_csv(dev_file, index=False)

print(f"Training set: {len(train_dataset)} examples")
print(f"Dev set:      {len(dev_dataset)} examples")

print(f"\nSaved:")
print(f"  {train_file}")
print(f"  {dev_file}")