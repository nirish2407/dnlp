import argparse
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import AutoTokenizer, BartModel
from sklearn.metrics import matthews_corrcoef
from optimizer import AdamW
import ast
from sklearn.model_selection import train_test_split

TQDM_DISABLE = False


class BartWithClassifier(nn.Module):
    def __init__(self, num_labels=26):
        super(BartWithClassifier, self).__init__()

        self.bart = BartModel.from_pretrained("facebook/bart-large", local_files_only=True)
        self.classifier = nn.Linear(self.bart.config.hidden_size, num_labels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_ids, attention_mask=None):
        # Use the BartModel to obtain the last hidden state
        outputs = self.bart(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        cls_output = last_hidden_state[:, 0, :]

        # Add an additional fully connected layer to obtain the logits
        logits = self.classifier(cls_output)

        # Return the probabilities
        probabilities = self.sigmoid(logits)
        return probabilities


def transform_data(dataset, max_length=512):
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

    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large", local_files_only=True)
    sentence1 = dataset["sentence1"].tolist()
    sentence2 = dataset["sentence2"].tolist()

    # Tokenize as pairs
    encoding = tokenizer(
        sentence1,
        sentence2,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    input_ids = encoding["input_ids"]
    attention_mask = encoding["attention_mask"]

    # Handle cases with and without labels
    if "paraphrase_type_ids" in dataset.columns:
        # These lables will be dropped
        labels_to_drop = [12, 19, 20, 23, 27]

        # Mapping from (1-31) label indices to new indices (0-25), we drop not needed labels
        label_mapping = {}
        current_label_idx = 0
        for original_label in range(1, 32):  # Original labels 1 through 31
            if original_label not in labels_to_drop:
                label_mapping[original_label] = current_label_idx
                current_label_idx += 1

        # Convert str lists to actual lists
        def parse_label(x):
            if isinstance(x, str):
                x = ast.literal_eval(x)
            return x

        label_lists = dataset["paraphrase_type_ids"].apply(parse_label)
        labels = []
        for label_list in label_lists:
            indices = [i for i in set(label_list) if i != 0 and i not in labels_to_drop]
            bin_vec = [0] * 26  # 26 dim binary vector for each sample
            for idx in indices:
                mapped_idx = label_mapping[idx]  # Use our mapping to get the index of the label
                bin_vec[mapped_idx] = 1
            labels.append(bin_vec)

        labels = torch.tensor(labels, dtype=torch.float)
        tensor_dataset = TensorDataset(input_ids, attention_mask, labels)

    else:
        tensor_dataset = TensorDataset(input_ids, attention_mask)

    shuffle = False
    batch_size = 4
    loader = DataLoader(tensor_dataset, batch_size=batch_size, shuffle=shuffle) 

    return loader

def train_model(model, train_data, dev_data, device):
    """
    Train the model. You can use any training loop you want. We recommend starting with
    AdamW as your optimizer. You can take a look at the SST training loop for reference.
    Think about your loss function and the number of epochs you want to train for.
    You can also use the evaluate_model function to evaluate the
    model on the dev set. Print the training loss, training accuracy, and dev accuracy at
    the end of each epoch.

    Return the trained model.
    """
    ### TODO
    # raise NotImplementedError

    optimizer = AdamW(model.parameters(), lr=2e-5) #lr=1e-5
    
    # Using BCELoss because Sigmoid is already applied in the model
    criterion = nn.BCELoss()

    # Using 5 epochs as suggested by the project baseline instructions
    epochs = 3

    model.train()

    for epoch in range(epochs):

        model.train()

        total_loss = 0

        for batch in tqdm(train_data, desc=f"Epoch {epoch+1}/{epochs}", disable=TQDM_DISABLE):
            
            input_ids, attention_mask, labels = batch

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_data)

        train_acc, _ = evaluate_model(model, train_data, device)
        dev_acc, _ = evaluate_model(model, dev_data, device)

        print(
            f"Epoch {epoch+1}: "
            f"Loss={avg_loss:.4f}, "
            f"Train Acc={train_acc:.4f}, "
            f"Dev Acc={dev_acc:.4f}"
        )

    return model

def test_model(model, test_data, test_ids, device):
    """
    Test the model. Predict the paraphrase types for the given sentences and return the results in form of
    a Pandas dataframe with the columns 'id' and 'Predicted_Paraphrase_Types'.
    The 'Predicted_Paraphrase_Types' column should contain the binary array of your model predictions.
    Return this dataframe.
    """
    ### TODO

    # raise NotImplementedError

    model.eval()
    predictions = []

    with torch.no_grad():
        #for batch in test_data:
        for batch in tqdm(test_data, desc="Testing", disable=TQDM_DISABLE):
            
            input_ids, attention_mask = batch

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            preds = (outputs > 0.5).int().cpu().numpy()
            predictions.extend(preds.tolist())

    # Create DataFrame
    df = pd.DataFrame({
        "id": test_ids,
        "Predicted_Paraphrase_Types": predictions
    })

    return df


def evaluate_model(model, test_data, device):
    """
    This function measures the accuracy of our model's prediction on a given train/validation set
    We measure how many of the 26 paraphrase types the model has predicted correctly for each data point..
    """
    all_pred = []
    all_labels = []
    model.eval()

    with torch.no_grad():
        for batch in test_data:
            input_ids, attention_mask, labels = batch
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            predicted_labels = (outputs > 0.5).int()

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
    args = parser.parse_args()
    return args


def finetune_paraphrase_detection(args):
    model = BartWithClassifier()
    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")
    model.to(device)

    train_dataset = pd.read_csv("data/etpc-paraphrase-train.csv")
    test_dataset = pd.read_csv("data/etpc-paraphrase-detection-test-student.csv")

    # TODO You might do a split of the train data into train/validation set here
    # (or in the csv files directly)

    # Method 1: Split train into train/dev (80/20)
    train_dataset, dev_dataset = train_test_split(
        train_dataset,
        test_size=0.2,
        random_state=args.seed
    )

    # Method 2
    #train_dataset = train_dataset.sample(frac=0.8, random_state=args.seed)
    #dev_dataset = train_dataset.drop(train_split.index)

    # Method 3
    #split_idx = int(0.8 * len(train_dataset))
    #train_df = train_dataset.sample(frac=1, random_state=args.seed).reset_index(drop=True) # Shuffle
    #dev_dataset = train_df.iloc[split_idx:]
    #train_dataset = train_df.iloc[:split_idx]    

    train_data = transform_data(train_dataset)
    dev_data = transform_data(dev_dataset)
    test_data = transform_data(test_dataset)

    print(f"Loaded {len(train_dataset)} training samples.")

    model = train_model(model, train_data, dev_data, device)

    print("Training finished.")

    accuracy, matthews_corr = evaluate_model(model, dev_data, device)
    print(f"The accuracy of the model is: {accuracy:.3f}")
    print(f"Matthews Correlation Coefficient of the model is: {matthews_corr:.3f}")

    test_ids = test_dataset["id"]
    test_results = test_model(model, test_data, test_ids, device)
    test_results.to_csv("predictions/bart/etpc-paraphrase-detection-test-output.csv", index=False)


if __name__ == "__main__":
    args = get_args()
    seed_everything(args.seed)
    finetune_paraphrase_detection(args)
