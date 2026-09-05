import argparse
import random
import os
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import AutoTokenizer, BartModel, get_linear_schedule_with_warmup
from sklearn.metrics import matthews_corrcoef
from optimizer import AdamW
import ast
from sklearn.model_selection import train_test_split
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from bart_detection_contrastive_learning import *
import spacy
from collections import Counter

TQDM_DISABLE = False

# ------------------------------------------------------------
# Linguistic feature extractor
# ------------------------------------------------------------

# Load spaCy English model.
nlp = spacy.load("en_core_web_sm")

class BartWithClassifier(nn.Module):
    def __init__(self, num_labels=26, dropout=0.2, pooling="mean", classifier_hidden_size=1024, linguistic_feature_size=6, use_linguistic_features=False):
        super(BartWithClassifier, self).__init__()

        self.bart = BartModel.from_pretrained("facebook/bart-large", local_files_only=True)

        # Pooling strategy:
        # "cls"  -> first/token-0 representation
        # "mean" -> masked mean over all real tokens
        # "max"  -> masked max over all real tokens
        # "eos"  -> last EOS-token representation
        self.pooling = pooling

        # ------------------------------------------------------------
        # Deeper classification head
        #
        # First linear layer: 1024 -> classifier_hidden_size
        # GELU: introduces non-linearity
        # Dropout: regularization
        # Final linear layer: classifier_hidden_size -> 26
        # ------------------------------------------------------------

        self.use_linguistic_features = use_linguistic_features

        hidden_size = self.bart.config.hidden_size

        if use_linguistic_features:

            self.linguistic_projection = nn.Sequential(
                nn.Linear(linguistic_feature_size, 32),
                nn.GELU(),
                nn.Dropout(dropout)
            )

            classifier_input_size = hidden_size + 32

        else:

            classifier_input_size = hidden_size

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_size, classifier_hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden_size, num_labels)
        )

    def forward(self, input_ids, attention_mask=None, linguistic_features=None):

        # Get the contextualized representation of every token.
        # Use the BartModel to obtain the last hidden state
        outputs = self.bart(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state

        # ------------------------------------------------------------
        # Pool the token representations
        # ------------------------------------------------------------

        # --------------------------------------------------
        # CLS / token-0 pooling
        # --------------------------------------------------

        if self.pooling == "cls":

            # Original baseline approach:
            # Take the representation of the first token
            pooled_output = last_hidden_state[:, 0, :]

        # --------------------------------------------------
        # Mean pooling
        # --------------------------------------------------

        elif self.pooling == "mean":

            # attention_mask:
            #   1 = real token
            #   0 = padding token
            mask = attention_mask.unsqueeze(-1).float()

            # Remove padding-token representations by multiplying
            # them by zero.
            masked_hidden_state = last_hidden_state * mask

            # Sum the hidden states of all real tokens.
            sum_hidden_states = masked_hidden_state.sum(dim=1)

            # Count how many real tokens each example contains.
            token_count = mask.sum(dim=1).clamp(min=1e-9)

            # Mean pooling: sum(hidden states) / number of real tokens
            pooled_output = sum_hidden_states / token_count

        # --------------------------------------------------
        # Max pooling
        # --------------------------------------------------

        elif self.pooling == "max":

            # Mask padding tokens with a very large negative number
            # so that they cannot become the maximum.
            mask = attention_mask.unsqueeze(-1).bool()

            masked_hidden_state = last_hidden_state.masked_fill(
                ~mask,
                torch.finfo(last_hidden_state.dtype).min
            )

            # Take the maximum value for every hidden dimension.
            pooled_output = masked_hidden_state.max(dim=1).values

        # --------------------------------------------------
        # EOS pooling
        # --------------------------------------------------

        elif self.pooling == "eos":

            # ------------------------------------------------------------
            # EOS-token pooling
            # Pool the EOS-token representation.
            # ------------------------------------------------------------
            # BART does not use a BERT-style [CLS] token.
            # Instead, use the last EOS-token representation as the
            # representation of the complete sentence pair.
            # ------------------------------------------------------------
            eos_mask = input_ids.eq(self.bart.config.eos_token_id).to(last_hidden_state.device)

            # Select hidden states at EOS positions, then take the LAST one
            # per sequence (in case of multiple EOS tokens, e.g. sentence pairs).
            pooled_output = last_hidden_state[eos_mask, :].view(
                last_hidden_state.size(0), -1, last_hidden_state.size(-1)
            )[:, -1, :]

        else:

            raise ValueError(
                f"Unknown pooling method: {self.pooling}. "
                f"Choose from 'cls', 'mean', 'max' or 'eos'."
            )

        # ------------------------------------------------------------
        # Optional linguistic features
        # ------------------------------------------------------------

        if self.use_linguistic_features:

            # Make sure the linguistic features have the same dtype
            # as the BART representation.
            linguistic_features = linguistic_features.to(
                dtype=pooled_output.dtype
            )

            linguistic_features = self.linguistic_projection(
                linguistic_features
            )

            # ------------------------------------------------------------
            # Combine BART representation with linguistic features
            # ------------------------------------------------------------

            pooled_output = torch.cat(
                [
                    pooled_output,
                    linguistic_features
                ],
                dim=1
            )

        # ------------------------------------------------------------
        # Classification head
        # ------------------------------------------------------------

        # Pass the pooled BART representation through the deeper nonlinear classification head
        logits = self.classifier(pooled_output)

        return logits

def calculate_linguistic_features(sentence1, sentence2):
    """
    Calculate explicit linguistic features for a pair of sentences.

    Returns:
        numpy array with 6 features:

        0. lexical overlap
        1. token difference
        2. length difference
        3. POS similarity
        4. NER overlap
        5. dependency relation similarity
    """

    # ------------------------------------------------------------
    # Parse both sentences with spaCy
    # ------------------------------------------------------------

    doc1 = nlp(sentence1)
    doc2 = nlp(sentence2)

    # ------------------------------------------------------------
    # 1. Lexical overlap
    # ------------------------------------------------------------

    # Use lowercase alphabetic tokens.
    tokens1 = [
        token.text.lower()
        for token in doc1
        if token.is_alpha
    ]

    tokens2 = [
        token.text.lower()
        for token in doc2
        if token.is_alpha
    ]

    set1 = set(tokens1)
    set2 = set(tokens2)

    union = set1 | set2

    if len(union) == 0:
        lexical_overlap = 0.0
    else:
        lexical_overlap = len(set1 & set2) / len(union)

    # ------------------------------------------------------------
    # 2. Token difference
    # ------------------------------------------------------------

    # Number of tokens that are not shared between the two
    # sentences.
    #
    # We normalize by the larger sentence length so that the
    # resulting feature is approximately between 0 and 1.
    max_length = max(len(tokens1), len(tokens2), 1)

    token_difference = (
        len(set1.symmetric_difference(set2))
        / max_length
    )

    token_difference = min(token_difference, 1.0)

    # ------------------------------------------------------------
    # 3. Length difference
    # ------------------------------------------------------------

    length_difference = (
        abs(len(tokens1) - len(tokens2))
        / max(len(tokens1), len(tokens2), 1)
    )

    # ------------------------------------------------------------
    # 4. POS similarity
    # ------------------------------------------------------------

    pos1 = [
        token.pos_
        for token in doc1
        if token.is_alpha
    ]

    pos2 = [
        token.pos_
        for token in doc2
        if token.is_alpha
    ]

    # Compare POS tag distributions using multiset intersection.
    pos_counter1 = Counter(pos1)
    pos_counter2 = Counter(pos2)

    all_pos = set(pos_counter1) | set(pos_counter2)

    if len(all_pos) == 0:
        pos_similarity = 0.0
    else:
        intersection = sum(
            min(pos_counter1[pos], pos_counter2[pos])
            for pos in all_pos
        )

        total = sum(
            max(pos_counter1[pos], pos_counter2[pos])
            for pos in all_pos
        )

        pos_similarity = intersection / max(total, 1)

    # ------------------------------------------------------------
    # 5. Named Entity overlap
    # ------------------------------------------------------------

    entities1 = set(
        (ent.text.lower(), ent.label_)
        for ent in doc1.ents
    )

    entities2 = set(
        (ent.text.lower(), ent.label_)
        for ent in doc2.ents
    )

    entity_union = entities1 | entities2

    if len(entity_union) == 0:
        # Neither sentence contains an entity.
        #
        # They therefore do not disagree on named entities.
        # We give this feature a value of 1.
        ner_overlap = 1.0
    else:
        ner_overlap = (
            len(entities1 & entities2)
            / len(entity_union)
        )

    # ------------------------------------------------------------
    # 6. Dependency relation similarity
    # ------------------------------------------------------------

    dependencies1 = [
        token.dep_
        for token in doc1
        if token.is_alpha
    ]

    dependencies2 = [
        token.dep_
        for token in doc2
        if token.is_alpha
    ]

    dep_counter1 = Counter(dependencies1)
    dep_counter2 = Counter(dependencies2)

    all_dependencies = (
        set(dep_counter1) | set(dep_counter2)
    )

    if len(all_dependencies) == 0:
        dependency_similarity = 0.0
    else:

        intersection = sum(
            min(
                dep_counter1[dep],
                dep_counter2[dep]
            )
            for dep in all_dependencies
        )

        total = sum(
            max(
                dep_counter1[dep],
                dep_counter2[dep]
            )
            for dep in all_dependencies
        )

        dependency_similarity = (
            intersection / max(total, 1)
        )

    # ------------------------------------------------------------
    # Return feature vector
    # ------------------------------------------------------------

    features = np.array(
        [
            lexical_overlap,
            token_difference,
            length_difference,
            pos_similarity,
            ner_overlap,
            dependency_similarity
        ],
        dtype=np.float32
    )

    return features

def calculate_pos_weights(dataset):
    """
    Calculate one positive-class weight for each of the 26 paraphrase types.

    pos_weight[class] =
        number_of_negative_examples /
        number_of_positive_examples

    The weights are calculated from the given dataset only.
    """

    # Convert the original labels into a 26-dimensional binary matrix.
    labels = create_binary_labels(dataset)

    # Count positive examples for each class.
    # Shape: [26]
    positive_counts = labels.sum(axis=0)

    # Total number of examples.
    total_examples = labels.shape[0]

    # Count negative examples for each class.
    negative_counts = total_examples - positive_counts

    # Calculate the positive weight for each class.
    #
    # If a class occurs rarely, positive_counts will be small,
    # resulting in a larger weight.
    # np.maximum prevents division by zero if a class happens
    # to have no positive examples.
    pos_weights = negative_counts / np.maximum(positive_counts, 1)
    pos_weights = np.sqrt(pos_weights)

    # Convert to a PyTorch tensor because BCEWithLogitsLoss
    # expects pos_weight to be a tensor.
    pos_weights = torch.tensor(
        pos_weights,
        dtype=torch.float
    )

    return pos_weights

def find_optimal_thresholds(model, train_data, device, num_labels=26, use_linguistic_features=False):
    """
    Find one prediction threshold for each class using the train set.

    The threshold for each class is chosen to maximize MCC on the train set.

    Returns:
        optimal_thresholds: numpy array of shape [26]
    """

    model.eval()

    all_probs = []
    all_labels = []

    # ------------------------------------------------------------
    # Collect model probabilities and true labels from train set
    # ------------------------------------------------------------

    with torch.no_grad():

        for batch in train_data:

            if use_linguistic_features:

                input_ids, attention_mask, linguistic_features, labels = batch

            else:

                input_ids, attention_mask, labels = batch

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            if use_linguistic_features:

                linguistic_features = linguistic_features.to(device)

            # Model outputs raw logits.
            if use_linguistic_features:

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    linguistic_features=linguistic_features
                )

            else:

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

            # Convert logits to probabilities.
            probs = torch.sigmoid(outputs)

            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())

    # Combine all train batches.
    all_probs = torch.cat(all_probs, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()

    # ------------------------------------------------------------
    # Search for the best threshold independently for each class
    # ------------------------------------------------------------

    optimal_thresholds = []

    # Find the best threshold independently for each of the 26 classes.
    for class_idx in range(num_labels):

        best_threshold = 0.5
        best_mcc = -1.0

        y_true = all_labels[:, class_idx]
        y_prob = all_probs[:, class_idx]

        # Candidate thresholds are the unique predicted probabilities.
        unique_probs = np.unique(y_prob)

        # Evaluate every threshold at which the binary predictions
        # can potentially change.
        candidate_thresholds = np.concatenate([
            [0.0],
            (unique_probs[:-1] + unique_probs[1:]) / 2,
            [1.0]
        ])

        # Try thresholds from Candidate thresholds
        for threshold in candidate_thresholds:

            predictions = (y_prob > threshold).astype(int)

            mcc = matthews_corrcoef(y_true, predictions)

            if mcc > best_mcc:

                best_mcc = mcc
                best_threshold = threshold

        optimal_thresholds.append(best_threshold)

    optimal_thresholds = np.array(
        optimal_thresholds,
        dtype=np.float32
    )

    return optimal_thresholds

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

def transform_data(dataset, max_length=512, use_linguistic_features=False):
    """
    dataset: pd.DataFrame

    Turn the data to the format you want to use.

    1. Extract the sentences from the dataset. We recommend using the already split
    sentences in the dataset.
    2. Use the AutoTokenizer from_pretrained to tokenize the sentences and obtain the
    input_ids and attention_mask.
    3. Currently, the labels are in the form of [6, 6, 6, 25, 25, 29]. This means that
    the sentence pair contains type 6, 25, and 29. Turn this into a binary form, where the
    label becomes [0, 0, 0, 0, 0, 1, ..., 1, 0, 0, 1, 0, 0].
    IMPORTANT: You will find that the dataset contains types up to 31, but some are not
    assigned. You need to drop 12, 19, 20, 23 and 27 when creating the binary labels.
    This way you should end up with a binary label of size 26.     
    Be careful that the test-student.csv does not
    have the paraphrase_types column. You should return a DataLoader without the labels.
    4. Use the input_ids, attention_mask, and binary labels to create a TensorDataset.
    Return a DataLoader with the TensorDataset. You can choose a batch size of your
    choice.
    """
    # raise NotImplementedError

    # Load the pretrained BART tokenizer.
    # local_files_only=True ensures that the tokenizer is loaded only from locally
    # cached files (useful on GPU clusters (GWDG) without internet access).
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large", local_files_only=True)

    # Keep shuffle disabled to preserve the original order of samples.
    # This is especially important during prediction so that generated
    # outputs correspond to the correct dataset IDs.
    shuffle = False

    # Number of sentence pairs processed simultaneously.
    # Small batch size to reduce GPU memory usage.
    batch_size = 4

    # Extract both sentences from the dataframe and convert them into Python lists.
    # Each element at the same index represents one sentence pair.
    sentence1 = dataset["sentence1"].tolist()
    sentence2 = dataset["sentence2"].tolist()

    # Tokenize as pairs. Tokenize sentence pairs together.
    # The tokenizer automatically inserts the required special tokens,
    # pads every sequence to max_length, truncates longer sequences,
    # and returns PyTorch tensors.
    encoding = tokenizer(
        sentence1,
        sentence2,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    # Tensor containing token ids that will be fed into BART.
    input_ids = encoding["input_ids"]

    # Attention mask indicates which tokens are real tokens (1) and which correspond to padding (0).
    attention_mask = encoding["attention_mask"]

    # ------------------------------------------------------------
    # Linguistic features
    # ------------------------------------------------------------

    linguistic_features = None

    if use_linguistic_features:

        print("Calculating linguistic features...")

        linguistic_features = []

        for s1, s2 in tqdm(
            zip(sentence1, sentence2),
            total=len(sentence1),
            desc="Linguistic features"
        ):

            features = calculate_linguistic_features(
                s1,
                s2
            )

            linguistic_features.append(features)

        linguistic_features = torch.tensor(
            np.array(linguistic_features),
            dtype=torch.float
        )

        print(
            "Linguistic feature shape:",
            linguistic_features.shape
        )

    # Handle cases with and without labels
    # Handle both training/validation datasets (with labels) and test datasets (without labels).
    if "paraphrase_type_ids" in dataset.columns:

        labels = create_binary_labels(dataset)

        # Convert the complete list of binary vectors into a PyTorch tensor.
        # Float datatype is required for BCEWithLogitsLoss.
        labels = torch.tensor(labels, dtype=torch.float)

        # Combine inputs and labels into one dataset object.
        if use_linguistic_features:

            tensor_dataset = TensorDataset(
                input_ids,
                attention_mask,
                linguistic_features,
                labels
            )

        else:

            tensor_dataset = TensorDataset(
                input_ids,
                attention_mask,
                labels
            )

    else:

        # Test dataset has no ground-truth labels.
        # Store only model inputs.
        if use_linguistic_features:

            tensor_dataset = TensorDataset(
                input_ids,
                attention_mask,
                linguistic_features
            )

        else:

            tensor_dataset = TensorDataset(
                input_ids,
                attention_mask
            )

    # Create the DataLoader that provides batches during training, validation, or inference.
    loader = DataLoader(tensor_dataset, batch_size=batch_size, shuffle=shuffle) 

    # Return the prepared DataLoader.
    return loader

def train_model(model, train_data, dev_data, device, pos_weight, use_linguistic_features=False):
    """
    Train the model with early stopping based on development Macro MCC.

    The model checkpoint with the highest development MCC is saved and restored before returning
    the trained model.
    """

    # Number of complete passes through the training dataset.
    epochs = 10

    # Initialize the AdamW optimizer.
    # AdamW is recommended for Transformer-based models because it decouples
    # weight decay from the gradient update, leading to better regularization.
    optimizer = AdamW(model.parameters(), lr=1.5e-5)

    # Total number of training steps
    total_steps = len(train_data) * epochs

    # Use warmup_ratio of the training steps for warm-up
    warmup_steps = int(0.10 * total_steps)

    # Linear warm-up followed by linear learning-rate decay
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight.to(device)
    )

    # Number of consecutive epochs without improvement
    # before training is stopped.
    patience = 2

    # Track the best development MCC seen so far
    best_dev_mcc = -float("inf")

    # Count epochs since the last improvement.
    epochs_without_improvement = 0

    # Path where the best model will be saved.
    slurm_job_id = os.environ.get("SLURM_JOB_ID", "local")
    best_model_path = f"best_paraphrase_detection_bart_model_job{slurm_job_id}.pt"

    # Put the model into training mode.
    # This enables training-specific layers such as Dropout.
    model.train()

    # Loop over all training epochs.
    for epoch in range(epochs):

        # Ensure the model is in training mode at the beginning of every epoch.
        model.train()

        # Variable used to accumulate the loss across all batches.
        total_loss = 0

        # Iterate through every mini-batch in the training dataset.
        # tqdm provides a progress bar during training.
        for batch in tqdm(train_data, desc=f"Epoch {epoch+1}/{epochs}", disable=TQDM_DISABLE):

            # Unpack the batch into input tensors and target labels.            
            if use_linguistic_features:

                input_ids, attention_mask, linguistic_features, labels = batch

            else:

                input_ids, attention_mask, labels = batch


            # Move all tensors from CPU to the selected device (GPU or CPU).
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            if use_linguistic_features:

                linguistic_features = linguistic_features.to(device)

            # Clear previously accumulated gradients.
            # PyTorch accumulates gradients by default, so this step is required
            # before every optimization step.
            optimizer.zero_grad()

            # Perform a forward pass through the BART model.
            # The model returns one raw logit for each of the 26 paraphrase types.
            if use_linguistic_features:

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    linguistic_features=linguistic_features
                )

            else:

                outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
                )

            # Compute Binary Cross Entropy loss directly from the raw logits
            # and the ground-truth binary label vectors.
            # BCEWithLogitsLoss applies the sigmoid internally.
            loss = criterion(outputs, labels)

            # Perform backpropagation.
            # Gradients of the loss with respect to every trainable parameter are computed automatically.
            loss.backward()

            # Clip gradients to prevent excessively large updates.
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            # Update the model parameters using the optimizer.
            optimizer.step()

            # Update the learning rate according to the scheduler.
            scheduler.step()

            # Accumulate the loss value for computing the average epoch loss.
            total_loss += loss.item()

        # Compute the average training loss over all batches.
        avg_loss = total_loss / len(train_data)

        # Evaluate model performance on the training dataset.
        # This provides an indication of how well the model has learned the training examples.
        train_acc, train_mcc = evaluate_model(model, train_data, device, use_linguistic_features=use_linguistic_features)

        # Calculate the thresholds
        optimal_thresholds = find_optimal_thresholds(
            model,
            train_data,
            device,
            num_labels=26,
            use_linguistic_features=use_linguistic_features
        )

        # Evaluate model performance on the validation (development) dataset.
        # The dev accuracy is useful for monitoring generalization and detecting overfitting during training.
        dev_acc, dev_mcc = evaluate_model(model, dev_data, device, thresholds=optimal_thresholds, use_linguistic_features=use_linguistic_features)

        # Display training statistics after each epoch.
        print(
            f"Epoch {epoch+1}: "
            f"Loss={avg_loss:.4f}, "
            f"Train Acc={train_acc:.4f}, "
            f"Train MCC={train_mcc:.4f}, "
            f"Dev Acc={dev_acc:.4f}, "
            f"Dev MCC={dev_mcc:.4f}"
        )

        # --------------------------------------------------
        # Check whether this is the best model so far
        # --------------------------------------------------

        if dev_mcc > best_dev_mcc:

            best_dev_mcc = dev_mcc
            epochs_without_improvement = 0

            # Save the model with the best development MCC.
            torch.save(
                model.state_dict(),
                best_model_path
            )

            print(
                f"  -> New best Dev MCC: {best_dev_mcc:.4f}"
            )

        else:

            epochs_without_improvement += 1

            print(
                f"  -> No improvement in Dev MCC "
                f"({epochs_without_improvement}/{patience})"
            )

        # --------------------------------------------------
        # Early stopping
        # --------------------------------------------------

        if epochs_without_improvement >= patience:

            print(
                f"Early stopping triggered after "
                f"{epoch + 1} epochs."
            )

            break

    # ------------------------------------------------------
    # Restore the best model
    # ------------------------------------------------------

    print(
        f"Restoring best model with Dev MCC={best_dev_mcc:.4f}"
    )

    model.load_state_dict(
        torch.load(
            best_model_path,
            map_location=device
        )
    )

    # Return the fully trained model so it can later be evaluated
    # or used to generate predictions on the test dataset.
    return model

def test_model(model, test_data, test_ids, device, thresholds, use_linguistic_features=False):
    """
    Test the model. Predict the paraphrase types for the given sentences and return the results in form of
    a Pandas dataframe with the columns 'id' and 'Predicted_Paraphrase_Types'.
    The 'Predicted_Paraphrase_Types' column should contain the binary array of your model predictions.
    Return this dataframe.
    """
    ### TODO

    # raise NotImplementedError

    # Switch the model to evaluation mode.
    # This disables training-specific operations such as Dropout and BatchNorm updates,
    # ensuring deterministic predictions during inference.
    model.eval()

    # Store the predicted binary vectors for every sentence pair.
    predictions = []

    # Disable gradient computation during inference.
    # This reduces memory consumption and speeds up prediction since
    # gradients are not needed when the model is only making predictions.
    with torch.no_grad():

        # Iterate through every batch in the test dataset.
        # tqdm displays a progress bar while processing the batches.
        for batch in tqdm(test_data, desc="Testing", disable=TQDM_DISABLE):
            
            # Each batch from the test set contains only the model inputs.
            # Unlike the training set, no labels are available.
            if use_linguistic_features:

                input_ids, attention_mask, linguistic_features = batch

            else:

                input_ids, attention_mask = batch

            # Move the input tensors to the selected device (GPU or CPU).
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            if use_linguistic_features:

                linguistic_features = linguistic_features.to(device)

            # Perform a forward pass through the trained model.
            # The model returns a raw logit for each of the 26 paraphrase types.
            if use_linguistic_features:

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    linguistic_features=linguistic_features
                )

            else:

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

            # Convert predicted probabilities into binary predictions.
            # Apply the class-specific optimized thresholds:
            # probability > threshold[class] -> 1
            # probability <= threshold[class] -> 0
            #
            # The resulting tensor is converted to integers,
            # moved back to the CPU, transformed into a NumPy array,
            # and finally converted into a Python list.

            # Convert logits to probabilities.
            probs = torch.sigmoid(outputs)

            # Convert the 26 thresholds into a tensor.
            threshold_tensor = torch.tensor(
                thresholds,
                dtype=probs.dtype,
                device=probs.device
            )

            # Apply a different threshold to each class.
            preds = (probs > threshold_tensor).int()

            # Append the predictions from the current batch to the
            # overall prediction list while preserving the original order.
            predictions.extend(preds.tolist())

    # Create the final submission DataFrame.
    #
    # The "id" column contains the original example identifiers from the test set.
    # The "Predicted_Paraphrase_Types" column contains a binary vector of length 26
    # representing the predicted paraphrase types for each sentence pair.
    df = pd.DataFrame({
        "id": test_ids,
        "Predicted_Paraphrase_Types": predictions
    })

    # Return the DataFrame so it can be saved as a CSV file
    return df

def evaluate_model(model, test_data, device, thresholds=None, use_linguistic_features=False):
    """
    This function measures the accuracy of our model's prediction on a given train/validation set
    We measure how many of the 26 paraphrase types the model has predicted correctly for each data point..
    """
    all_pred = []
    all_labels = []
    model.eval()

    with torch.no_grad():
        for batch in test_data:

            if use_linguistic_features:

                input_ids, attention_mask, linguistic_features, labels = batch

            else:

                input_ids, attention_mask, labels = batch

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            if use_linguistic_features:

                linguistic_features = linguistic_features.to(device)

            if use_linguistic_features:

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    linguistic_features=linguistic_features
                )

            else:

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

            probs = torch.sigmoid(outputs)

            # --------------------------------------------------
            # Prediction threshold
            # --------------------------------------------------

            if thresholds is None:

                # Original baseline behaviour:
                # every class uses threshold 0.5
                predicted_labels = (
                    probs > 0.5
                ).int()

            else:

                # Convert thresholds to a PyTorch tensor.
                threshold_tensor = torch.tensor(
                    thresholds,
                    dtype=probs.dtype,
                    device=probs.device
                )

                # Each class gets its own threshold.
                predicted_labels = (
                    probs > threshold_tensor
                ).int()

            all_pred.append(predicted_labels)
            all_labels.append(labels)

    all_predictions = torch.cat(all_pred, dim=0)
    all_true_labels = torch.cat(all_labels, dim=0)

    true_labels_np = all_true_labels.cpu().numpy()
    predicted_labels_np = all_predictions.cpu().numpy()

    # Compute the accuracy for each label
    accuracies = []
    matthews_coefficients = []
    for label_idx in range(true_labels_np.shape[1]):
        correct_predictions = np.sum(true_labels_np[:, label_idx] == predicted_labels_np[:, label_idx])
        total_predictions = true_labels_np.shape[0]
        label_accuracy = correct_predictions / total_predictions
        accuracies.append(label_accuracy)

        # compute Matthwes Correlation Coefficient for each paraphrase type
        matth_coef = matthews_corrcoef(true_labels_np[:, label_idx], predicted_labels_np[:, label_idx])
        matthews_coefficients.append(matth_coef)

    # Calculate the average accuracy over all labels
    accuracy = np.mean(accuracies)
    matthews_coefficient = np.mean(matthews_coefficients)
    model.train()
    return accuracy, matthews_coefficient


def seed_everything(seed=11711):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=11711)
    parser.add_argument("--use_gpu", action="store_true")

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout probability for the classification head"
    )

    parser.add_argument(
        "--pooling",
        type=str,
        default="mean",
        choices=["cls", "mean", "max", "eos"],
        help="Pooling strategy for the classification head"
    )

    parser.add_argument(
        "--contrastive",
        action="store_true",
        help="Enable contrastive pretraining before classification training"
    )

    parser.add_argument(
        "--linguistic_features",
        action="store_true",
        help="Add explicit linguistic features to the BART representation"
    )

    parser.add_argument(
        "--classifier_hidden_size",
        type=int,
        default=1024,
        help="Hidden size of the additional classification layer"
    )

    args = parser.parse_args()
    return args


def finetune_paraphrase_detection(args):

    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")

    # ------------------------------------------------------------
    # Load ETPC
    # ------------------------------------------------------------

    train_dataset = pd.read_csv("data/etpc-paraphrase-train.csv")
    test_dataset = pd.read_csv("data/etpc-paraphrase-detection-test-student.csv")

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
        random_state=args.seed
    )

    train_idx, dev_idx = next(
        msss.split(train_dataset, labels)
    )

    # Keep the original dataframe intact
    train_df = train_dataset

    train_dataset = train_df.iloc[train_idx].copy()
    dev_dataset = train_df.iloc[dev_idx].copy()

    print(f"Train samples: {len(train_dataset)}")
    print(f"Dev samples: {len(dev_dataset)}")

    # Create BART classifier.
    model = BartWithClassifier(
        dropout=args.dropout, 
        pooling=args.pooling,
        classifier_hidden_size=args.classifier_hidden_size,
        use_linguistic_features=args.linguistic_features
    )
    model.to(device)

    if args.contrastive:

        # ============================================================
        # STAGE 1: CONTRASTIVE PRETRAINING
        # ============================================================

        print("\n" + "=" * 60)
        print("STAGE 1: CONTRASTIVE PRETRAINING")
        print("=" * 60)

        contrastive_model = BartSentenceEncoder(projection_dim=256, pooling=args.pooling)

        contrastive_model.to(device)

        # Use ONLY the training split.
        #
        # Do not contrastively train on dev data, because that would
        # leak development information into the model.
        contrastive_data = transform_contrastive_data(
            train_dataset,
            max_length=256
        )

        contrastive_model = train_contrastive(
            model=contrastive_model,
            train_data=contrastive_data,
            device=device,
            epochs=3,
            lr=1e-5,
            temperature=0.05
        )

        # ------------------------------------------------------------
        # Transfer contrastively pretrained BART weights
        # ------------------------------------------------------------

        model.bart.load_state_dict(
            contrastive_model.bart.state_dict()
        )

        print("Transferred contrastively pretrained BART weights to the ETPC classifier.")

        # ============================================================
        # STAGE 2: ETPC CLASSIFICATION
        # ============================================================

        print("\n" + "=" * 60)
        print("STAGE 2: ETPC CLASSIFICATION")
        print("=" * 60)

    # ------------------------------------------------------------
    # Class weights
    # ------------------------------------------------------------

    # Calculate class weights from Training Data ONLY
    pos_weight = calculate_pos_weights(train_dataset)

    # TODO You might do a split of the train data into train/validation set here
    # (or in the csv files directly)

    # ------------------------------------------------------------
    # Method 2: Split train into train/dev (80/20)
    # ------------------------------------------------------------
    # Split the original training dataset into:
    #   - 80% training data
    #   - 20% development (validation) data
    #
    # random_state ensures that the split is reproducible,
    # producing exactly the same train/dev partition every run.
    """
    train_dataset, dev_dataset = train_test_split(
        train_dataset,
        test_size=0.2,
        random_state=args.seed
    )
    """

    # ------------------------------------------------------------
    # Method 3 (Alternative)
    # ------------------------------------------------------------
    # Randomly sample 80% of the dataset for training,
    # then use the remaining 20% as validation.
    #train_dataset = train_dataset.sample(frac=0.8, random_state=args.seed)
    #dev_dataset = train_dataset.drop(train_split.index)

    # ------------------------------------------------------------
    # Method 4 (Alternative)
    # ------------------------------------------------------------
    # Shuffle the dataset first, then manually split it
    # according to an 80/20 ratio.
    #split_idx = int(0.8 * len(train_dataset))
    #train_df = train_dataset.sample(frac=1, random_state=args.seed).reset_index(drop=True) # Shuffle
    #dev_dataset = train_df.iloc[split_idx:]
    #train_dataset = train_df.iloc[:split_idx]

    # ------------------------------------------------------------
    # Tokenize
    # ------------------------------------------------------------   

    train_data = transform_data(train_dataset, use_linguistic_features=args.linguistic_features)
    dev_data = transform_data(dev_dataset, use_linguistic_features=args.linguistic_features)
    test_data = transform_data(test_dataset, use_linguistic_features=args.linguistic_features)

    print(f"Loaded {len(train_dataset)} training samples.")

    # ------------------------------------------------------------
    # Train
    # ------------------------------------------------------------

    model = train_model(model, train_data, dev_data, device, pos_weight, use_linguistic_features=args.linguistic_features)

    print("Training finished.")

    # ------------------------------------------------------------
    # Find class-specific optimal thresholds using Train set
    # ------------------------------------------------------------

    optimal_thresholds = find_optimal_thresholds(
        model,
        train_data,
        device,
        num_labels=26,
        use_linguistic_features=args.linguistic_features
    )

    # ------------------------------------------------------------
    # Evaluate DEV using optimized thresholds obtained from Train set
    # ------------------------------------------------------------

    accuracy, matthews_corr = evaluate_model(model, dev_data, device, thresholds=optimal_thresholds, use_linguistic_features=args.linguistic_features)
    print(f"The accuracy of the model is: {accuracy:.3f}")
    print(f"Matthews Correlation Coefficient of the model is: {matthews_corr:.3f}")

    # ------------------------------------------------------------
    # Find class-specific optimal thresholds using Train + Dev set
    # ------------------------------------------------------------

    # Combine all labeled data
    combined_dataset = pd.concat(
        [train_dataset, dev_dataset],
        ignore_index=True
    )

    combined_train_dev_data = transform_data(combined_dataset, use_linguistic_features=args.linguistic_features)

    optimal_thresholds = find_optimal_thresholds(
        model,
        combined_train_dev_data,
        device,
        num_labels=26,
        use_linguistic_features=args.linguistic_features
    )

    # ------------------------------------------------------------
    # Test - Using optimized thresholds obtained from Train + Dev set
    # ------------------------------------------------------------

    test_ids = test_dataset["id"]
    test_results = test_model(model, test_data, test_ids, device, thresholds=optimal_thresholds, use_linguistic_features=args.linguistic_features)
    test_results.to_csv("predictions/bart/etpc-paraphrase-detection-test-output.csv", index=False)

if __name__ == "__main__":
    args = get_args()
    seed_everything(args.seed)
    finetune_paraphrase_detection(args)
