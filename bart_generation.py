import argparse
import random

import numpy as np
import pandas as pd
import torch
from sacrebleu.metrics import BLEU
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import AutoTokenizer, BartForConditionalGeneration

from optimizer import AdamW
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neural_network import MLPClassifier
import torch.nn.functional as F
import re


TQDM_DISABLE = False


def transform_data(dataset, max_length=256, shuffle=False):
    """
    Turn the data to the format you want to use.
    Use AutoTokenizer to obtain encoding (input_ids and attention_mask).
    Tokenize the sentence pair in the following format:
    sentence_1 + SEP + sentence_1 segment location + SEP + paraphrase_type_ids.
    Return Data Loader.
    """
    ### TODO 
    # raise NotImplementedError

    # Load the pretrained BART tokenizer.
    # local_files_only=True ensures that the tokenizer is loaded from the local cache
    # instead of attempting to download it from Hugging Face.
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large", local_files_only=True)

    # Number of samples processed together in one training iteration.
    batch_size = 4
    
    # Stores the formatted input strings that will be fed into the tokenizer.
    input_texts = []

    # Stores the target sentences (sentence2) used for supervised training.
    labels = []
    
    # Iterate through every row in the input dataframe.
    for _, row in dataset.iterrows():

        # Extract the first sentence which acts as the source/input sentence.
        sent1 = row["sentence1"]

        # Handle segment location and type ids

        # Read the token segment location information.
        # If the column does not exist, use an empty string.
        # Convert everything to string since the tokenizer expects text.
        seg_loc = str(row.get("sentence1_segment_location", ""))

        # Read the paraphrase type IDs.
        # These represent the desired paraphrase operations that should guide generation.
        # If unavailable, use an empty string.
        type_ids = str(row.get("paraphrase_type_ids", ""))
        
        # Construct the final input sequence.
        # Format:
        # sentence1 <SEP> segment_locations <SEP> paraphrase_type_ids
        #
        # The separator token clearly distinguishes the three different pieces
        # of information so that the BART encoder can process them separately.
        # Format: sentence_1 + SEP + sentence_1 segment location + SEP + paraphrase_type_ids
        input_text = f"{sent1} {tokenizer.sep_token} {seg_loc} {tokenizer.sep_token} {type_ids}"

        # Store the formatted input.
        input_texts.append(input_text)
        
        # For training, target is sentence2
        # During training, sentence2 is the expected output that the model should learn to generate.
        # During inference/test datasets, sentence2 may not exist, therefore we first check its availability.
        if "sentence2" in row:
            labels.append(row["sentence2"])
    
    # Tokenize
    # Pads shorter sequences so that all examples in the batch have identical length.
    # Truncates sequences longer than max_length.
    # Returns PyTorch tensors instead of Python lists.
    encodings = tokenizer(
        input_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    # Numerical token IDs that represent each input sequence.    
    input_ids = encodings["input_ids"]

    # Attention mask indicating which tokens are real (1) and which are padding (0).
    attention_mask = encodings["attention_mask"]

    # If labels exist, this is the training/validation dataset.
    if labels:

        # Tokenize the target sentences.
        # These become the decoder targets during sequence generation.
        target_encodings = tokenizer(
            labels,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

        # Extract token IDs for the target sentences.
        target_ids = target_encodings["input_ids"]

        # Combine encoder inputs and decoder targets into one TensorDataset.
        # Each sample contains: input_ids, attention_mask, target_ids
        dataset = TensorDataset(input_ids, attention_mask, target_ids)
    
    else:
    
        # Test dataset has no target sentences.
        # Only encoder inputs are stored.
        dataset = TensorDataset(input_ids, attention_mask)

    # Create a PyTorch DataLoader.
    # - splits data into mini-batches
    # - optionally shuffles the data
    # - efficiently feeds batches during training/testing    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )

    # Return the prepared DataLoader ready for training or inference.    
    return dataloader

def train_model(model, train_data, dev_data, device, tokenizer):
    """
    Train the model. Return and save the model.
    """
    ### TODO
    # raise NotImplementedError

    # Initialize the AdamW optimizer.
    # model.parameters() gives the optimizer access to all trainable parameters.
    # lr=1e-5 is the baseline learning rate suggested in the project description.
    optimizer = AdamW(model.parameters(), lr=1e-5)

    # Put the model into training mode.
    # This enables training-specific layers such as dropout and ensures that
    # gradients will be computed during the forward pass.
    model.train()

    # Number of complete passes through the training dataset.
    num_epochs = 5  # As per baseline recommendation in document

    # Repeat the training process for the specified number of epochs.    
    for epoch in range(num_epochs):

        # Variable to accumulate the total training loss for the current epoch.
        total_loss = 0

        # Iterate over every mini-batch provided by the DataLoader.
        # tqdm displays a progress bar unless disabled by TQDM_DISABLE.
        for batch in tqdm(train_data, disable=TQDM_DISABLE):

            # Clear gradients from the previous optimization step.
            # Gradients accumulate by default in PyTorch, so they must be reset
            # before computing gradients for the current batch.
            optimizer.zero_grad()
            
            # Move encoder input token IDs to the selected device (CPU or GPU).
            input_ids = batch[0].to(device)

            # Move attention masks to the selected device.
            # The attention mask tells BART which tokens are actual input tokens
            # and which are padding tokens.
            attention_mask = batch[1].to(device)

            # Move the target output sequences to the selected device.
            # These serve as the decoder labels during supervised training.
            labels = batch[2].to(device)

            # Perform the forward pass.
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            # Extract the cross-entropy loss computed by the model.
            # This measures how different the generated token probabilities
            # are from the ground-truth target sequence.
            loss = outputs.loss

            # Compute gradients of the loss with respect to all trainable parameters.
            # This performs the backpropagation step.
            loss.backward()

            # Update the model parameters using the optimizer.
            # AdamW adjusts each parameter based on the computed gradients.
            optimizer.step()
            
            # Add the current batch loss to the running total.
            # loss.item() converts the tensor to a standard Python number.
            total_loss += loss.item()
        
        # Compute and display the average training loss for the current epoch.
        print(f"Epoch {epoch+1}/{num_epochs}, Avg Loss: {total_loss / len(train_data):.4f}")
        
        # Optional: evaluate on dev every epoch
        # This allows monitoring the model's generalization performance
        # and helps detect overfitting during training.
        if dev_data is not None:
            evaluate_model(model, dev_data, device, tokenizer)
    
    # Save model
    # state_dict() contains only the learned weights instead of the entire model,
    # making it the standard PyTorch format for saving trained models.
    torch.save(model.state_dict(), "bart_generation_model.pt")
    
    # Return the trained model so it can be used for testing,
    # prediction, or further fine-tuning.
    return model

def load_paranmt_training_data(seed=11711):
    etpc = pd.read_csv("data/etpc-paraphrase-train.csv")
    paranmt = pd.read_csv("analysis/5_Bart_Paraphrase_Generation/Data/paraNMT.csv")

    if "sentence1" not in paranmt.columns or "sentence2" not in paranmt.columns:
        paranmt = paranmt.rename(columns={"source": "sentence1", "target": "sentence2"})

    paranmt = paranmt[["sentence1", "sentence2"]].dropna().drop_duplicates()
    paranmt["sentence1"] = paranmt["sentence1"].astype(str)
    paranmt["sentence2"] = paranmt["sentence2"].astype(str)

    paranmt = paranmt[paranmt["sentence1"].str.split().str.len() >= 3]
    paranmt = paranmt[paranmt["sentence2"].str.split().str.len() >= 3]
    paranmt = paranmt[paranmt.apply(
        lambda row: row["sentence1"].strip().lower() != row["sentence2"].strip().lower(),
        axis=1
    )]

    paranmt = paranmt.sample(
        n=min(25000, len(paranmt)),
        random_state=seed
    ).reset_index(drop=True)

    etpc_train, dev_dataset = train_test_split(
        etpc,
        test_size=0.2,
        random_state=seed
    )

    train_dataset = pd.concat(
        [etpc_train, paranmt],
        ignore_index=True
    )

    train_dataset = train_dataset.sample(
        frac=1,
        random_state=seed
    ).reset_index(drop=True)

    print(f"ETPC training samples: {len(etpc_train)}")
    print(f"ParaNMT samples: {len(paranmt)}")
    print(f"Combined training samples: {len(train_dataset)}")
    print(f"ETPC development samples: {len(dev_dataset)}")

    return train_dataset, dev_dataset

def test_model(test_data, test_ids, device, model, tokenizer):
    """
    Test the model. Generate paraphrases for the given sentences (sentence1) and return the results
    in form of a Pandas dataframe with the columns 'id' and 'Generated_sentence2'.
    The data format in the columns should be the same as in the train dataset.
    Return this dataframe.
    """
    ### TODO
    # raise NotImplementedError

    # Switch the model to evaluation mode.
    # This disables training-specific behaviors such as dropout,
    # ensuring deterministic predictions during inference.
    model.eval()

    # List to store all generated paraphrases.
    predictions = []

    # Disable gradient computation.
    # Since we are only generating predictions (not training),
    # gradients are unnecessary and disabling them reduces both
    # memory consumption and computation time.    
    with torch.no_grad():

        # Iterate over each mini-batch from the test DataLoader.
        # tqdm displays a progress bar
        for batch in tqdm(test_data, disable=TQDM_DISABLE):

            # Move the input token IDs to the selected device
            # (CPU or GPU) for inference.
            input_ids = batch[0].to(device)

            # Move the attention masks to the selected device.
            # The attention mask indicates which tokens are actual
            # input tokens and which are padding tokens.
            attention_mask = batch[1].to(device)

            # Generate paraphrases using the trained BART model.
            # model.generate() performs autoregressive decoding,
            # generating one token at a time until the sequence is complete. 
            # max_length: Maximum number of tokens allowed in each generated sentence. Generation stops once this length is reached.
            # num_beams: Model explores n candidate sequences at each decoding step and keeps the most promising ones.
            # early_stopping: Stop generation immediately once all beams generate an end-of-sequence token, avoiding unnecessary computation.
            outputs = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_length=50,
                num_beams=5,
                early_stopping=True,
            )

            # Convert each generated token sequence back into readable text.
            # skip_special_tokens=True -> Removes tokens such as <pad>, <bos>, and <eos>.
            # clean_up_tokenization_spaces=True -> Cleans unnecessary spaces introduced during tokenization.            
            pred_text = [
                tokenizer.decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=True)
                for g in outputs
            ]

            # Append all generated paraphrases from the current batch
            # to the overall predictions list.
            predictions.extend(pred_text)

    # Create the final submission DataFrame.
    # "id" contains the UUID corresponding to each test example.
    # "Generated_sentence2" contains the paraphrase generated by BART.    
    results = pd.DataFrame({
        "id": test_ids,
        "Generated_sentence2": predictions
    })

    # Return the DataFrame containing all generated paraphrases.    
    return results

def evaluate_model(model, test_data, device, tokenizer):
    """
    You can use your train/validation set to evaluate models performance with the BLEU score.
    test_data is a Pandas Dataframe, the column "sentence1" contains all input sentence and 
    the column "sentence2" contains all target sentences
    """
    model.eval()
    bleu = BLEU()
    predictions = []

    dataloader = transform_data(test_data, shuffle=False)
    with torch.no_grad():
        for batch in dataloader: 
            input_ids, attention_mask, _ = batch
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            # Generate paraphrases
            outputs = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_length=50,
                num_beams=5,
                early_stopping=True,
            )
            
            pred_text = [
                tokenizer.decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=True)
                for g in outputs
            ]
            
            predictions.extend(pred_text)

    inputs = test_data["sentence1"].tolist()
    references = test_data["sentence2"].tolist()

    model.train()
    # Calculate BLEU score
    bleu_score_reference = bleu.corpus_score(references, [predictions]).score
    # Penalize BLEU score if its to close to the input
    bleu_score_inputs = 100 - bleu.corpus_score(inputs, [predictions]).score

    print(f"BLEU Score: {bleu_score_reference}", f"Negative BLEU Score with input: {bleu_score_inputs}")
    

    # Penalize BLEU and rescale it to 0-100
    # If you perfectly predict all the targets, you should get an penalized BLEU score of around 52
    penalized_bleu = bleu_score_reference * bleu_score_inputs / 52
    print(f"Penalized BLEU Score: {penalized_bleu}")

    return penalized_bleu

def normalize_text(text):
    # Lowercase the text and remove extra spaces.
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def word_tokens(text):
    # Split the sentence into individual words.
    return re.findall(r"\b\w+\b", normalize_text(text))


def semantic_similarity(source, target):
    # Use TF-IDF to measure how similar the two sentences are.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)

    try:
        vectors = vectorizer.fit_transform([normalize_text(source), normalize_text(target)])
        score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]

        # Keep the result between 0 and 1.
        return float(np.clip(score, 0.0, 1.0))
    except ValueError:
        return 0.0


def lexical_variation(source, target):
    source_words = word_tokens(source)
    target_words = word_tokens(target)

    if not source_words:
        return 0.0

    source_counts = {}
    target_counts = {}

    # Count how often each word occurs in the source and target.
    for word in source_words:
        source_counts[word] = source_counts.get(word, 0) + 1

    for word in target_words:
        target_counts[word] = target_counts.get(word, 0) + 1

    changed = 0

    # Count the source words that were changed in the paraphrase.
    for word, count in source_counts.items():
        changed += count - min(count, target_counts.get(word, 0))

    # Return the proportion of changed source words.
    return float(np.clip(changed / len(source_words), 0.0, 1.0))


def simple_pos_tag(word):
    word = word.lower()

    # A small rule-based POS tagger used for comparing sentence structure.
    if word in {"a", "an", "the"}:
        return "DET"
    if word in {"i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them"}:
        return "PRON"
    if word in {"and", "or", "but", "nor", "so", "yet"}:
        return "CONJ"
    if word in {"in", "on", "at", "by", "for", "from", "to", "with", "about", "into", "over", "under"}:
        return "PREP"
    if word in {"is", "am", "are", "was", "were", "be", "been", "being", "do", "does", "did", "have", "has", "had"}:
        return "AUX"
    if word.endswith("ly"):
        return "ADV"
    if word.endswith(("ing", "ed", "en")):
        return "VERB"
    if word.endswith(("ous", "ful", "able", "ible", "al", "ive", "ic")):
        return "ADJ"
    if word.isdigit():
        return "NUM"

    return "WORD"


def syntactic_variation(source, target):
    # Convert both sentences into simple POS sequences.
    source_pos = [simple_pos_tag(word) for word in word_tokens(source)]
    target_pos = [simple_pos_tag(word) for word in word_tokens(target)]

    if not source_pos or not target_pos:
        return 0.0

    # Calculate the edit distance between the two POS sequences.
    previous = list(range(len(target_pos) + 1))

    for i, token1 in enumerate(source_pos, start=1):
        current = [i]

        for j, token2 in enumerate(target_pos, start=1):
            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + (token1 != token2)
            ))

        previous = current

    distance = previous[-1]

    # Normalize the distance so the value stays between 0 and 1.
    return float(np.clip(
        distance / max(len(source_pos), len(target_pos), 1),
        0.0,
        1.0
    ))


def input_text_from_row(row, tokenizer):
    source = str(row["sentence1"])
    seg_loc = str(row.get("sentence1_segment_location", ""))
    type_ids = str(row.get("paraphrase_type_ids", ""))

    # Build the input used by BART.
    return f"{source} {tokenizer.sep_token} {seg_loc} {tokenizer.sep_token} {type_ids}"


def sentence_bleu_score(prediction, reference):
    # Calculate sentence-level BLEU and convert it to a 0-1 value.
    return BLEU(effective_order=True).sentence_score(
        prediction, [reference]
    ).score / 100.0


def penalized_bleu_reward(source, prediction, target):
    # Compare the generated sentence with the target and source.
    target_score = sentence_bleu_score(prediction, target)
    source_score = sentence_bleu_score(prediction, source)

    # Reward target similarity while reducing the reward for copied text.
    return target_score * (1.0 - source_score)


def quality_guided_reward(source, prediction, target):
    # Calculate the different quality signals used by the reward.
    reference_score = sentence_bleu_score(prediction, target)
    source_score = sentence_bleu_score(prediction, source)
    semantic_score = semantic_similarity(source, prediction)
    lexical_score = lexical_variation(source, prediction)
    syntactic_score = syntactic_variation(source, prediction)

    # Penalize outputs that are too close to the source sentence.
    copy_penalty = max(0.0, source_score - 0.15)

    # Combine all signals into one reward.
    return (
        0.20 * reference_score
        + 0.45 * semantic_score
        + 0.20 * lexical_score
        + 0.15 * syntactic_score
        - 0.40 * copy_penalty
    )
# ------------------------------------------------------------
# Reward Selection
# ------------------------------------------------------------

def reward_function(source, prediction, target, method):
    # Select the reward used for the current RL experiment.
    if method == "scst":
        return penalized_bleu_reward(source, prediction, target)

    if method == "quality":
        return quality_guided_reward(source, prediction, target)

    raise ValueError(f"Unknown reward method: {method}")


def sequence_log_probability(model, input_ids, attention_mask, generated_ids, tokenizer):
    # Get the model logits without asking BART to calculate the loss.
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask
    )

    # Shift the logits and generated tokens so each token
    # is compared with the token that follows it.
    logits = outputs.logits[:, :-1, :].contiguous()
    labels = generated_ids[:, 1:].contiguous()

    # Convert logits to log probabilities.
    log_probs = F.log_softmax(logits, dim=-1)

    # Get the log probability assigned to each generated token.
    token_log_probs = log_probs.gather(
        2,
        labels.unsqueeze(-1)
    ).squeeze(-1)

    # Ignore padding tokens.
    mask = (labels != tokenizer.pad_token_id).float()

    # Calculate the average log probability of the generated sequence.
    return (token_log_probs * mask).sum(1) / mask.sum(1).clamp_min(1.0)

def scst_train(model, train_dataset, tokenizer, device, reward_method, epochs=2, lr=5e-7):
    # Use a small learning rate because the starting model is already fine-tuned.
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()

    for epoch in range(epochs):
        total_loss = 0.0
        steps = 0

        # Process the training examples in batches of four.
        for start in range(0, len(train_dataset), 4):
            batch = train_dataset.iloc[start:start + 4]

            sources = batch["sentence1"].astype(str).tolist()
            targets = batch["sentence2"].astype(str).tolist()
            texts = [input_text_from_row(row, tokenizer) for _, row in batch.iterrows()]

            # Tokenize the input sentences.
            enc = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)

            # Generate a sampled sequence and a greedy sequence for comparison.
            with torch.no_grad():
                sampled = model.generate(**enc, max_length=50, do_sample=True, top_p=0.92, temperature=0.8, no_repeat_ngram_size=3)
                greedy = model.generate(**enc, max_length=50, num_beams=5, early_stopping=True)

            sampled_texts = tokenizer.batch_decode(sampled, skip_special_tokens=True)
            greedy_texts = tokenizer.batch_decode(greedy, skip_special_tokens=True)

            # Calculate how much better the sampled output is than the baseline output.
            advantages = []

            for source, target, sampled_text, greedy_text in zip(sources, targets, sampled_texts, greedy_texts):
                sampled_reward = reward_function(source, sampled_text, target, reward_method)
                greedy_reward = reward_function(source, greedy_text, target, reward_method)
                advantages.append(sampled_reward - greedy_reward)

            advantages = torch.tensor(advantages, dtype=torch.float32, device=device)

            # Normalize the rewards to make the update more stable.
            if advantages.numel() > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # Get the log probability of the sampled output.
            log_probability = sequence_log_probability(model, enc["input_ids"], enc["attention_mask"], sampled, tokenizer)

            # Encourage sampled sequences that have a better reward than the baseline.
            loss = -(advantages.detach() * log_probability).mean()

            optimizer.zero_grad()
            loss.backward()

            # Prevent very large gradient updates.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            total_loss += loss.item()
            steps += 1

        print(f"{reward_method.upper()} Epoch {epoch + 1}/{epochs}, Avg Loss: {total_loss / max(steps, 1):.6f}")

    return model

# ------------------------------------------------------------
#  SCST + Penalized BLEU
# ------------------------------------------------------------

# SCST with Penalized BLEU reward
def train_scst(model, train_dataset, tokenizer, device):
    print("\n===== SCST + Penalized BLEU Reward =====")
    return scst_train(model, train_dataset, tokenizer, device, "scst", epochs=2, lr=5e-7)

# ------------------------------------------------------------
#  SCST + Quality Conntrol paraphrase generation BLEU
# ------------------------------------------------------------

# SCST with the quality-guided reward
def train_quality_guided(model, train_dataset, tokenizer, device):
    print("\n===== SCST + Quality-Guided Reward =====")
    return scst_train(model, train_dataset, tokenizer, device, "quality", epochs=2, lr=5e-7)


# Train with two RL phases one after the other
def train_two_phase_rl(model, train_dataset, tokenizer, device):
    print("\n===== Two-Phase RL =====")

    # First reduce copying with the Penalized BLEU reward.
    print("Phase 1: SCST + Penalized BLEU")
    model = scst_train(model, train_dataset, tokenizer, device, "scst", epochs=1, lr=5e-7)

    # Then use the quality reward for broader paraphrase variation.
    print("Phase 2: Quality-Guided Reward")
    model = scst_train(model, train_dataset, tokenizer, device, "quality", epochs=1, lr=3e-7)

    return model


def seed_everything(seed=11711):
    # Set the random seeds so the experiments are repeatable.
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
    parser.add_argument("--method", type=str, choices=["all", "small", "baseline", "scst", "quality", "twophase"], default="all")
    parser.add_argument("--data", type=str, choices=["etpc", "paranmt", "both"], default="etpc")
    return parser.parse_args()


def run_single_experiment(method, dataset_name, seed, use_gpu):
    seed_everything(seed)

    # Use the GPU when it is available and requested.
    device = torch.device("cuda") if use_gpu and torch.cuda.is_available() else torch.device("cpu")

    model = BartForConditionalGeneration.from_pretrained("facebook/bart-large", local_files_only=True).to(device)
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large", local_files_only=True)
    test_dataset = pd.read_csv("data/etpc-paraphrase-generation-test-student.csv")

    # Prepare the training and development data.
    if dataset_name == "etpc":
        full_dataset = pd.read_csv("data/etpc-paraphrase-train.csv")
        train_dataset, dev_dataset = train_test_split(full_dataset, test_size=0.2, random_state=seed)
    else:
        train_dataset, dev_dataset = load_paranmt_training_data(seed)

    print()
    print("=" * 60)
    print(f"Method: {method}")
    print(f"Training data: {dataset_name}")
    print("=" * 60)
    print(f"Training samples: {len(train_dataset)}")
    print(f"Development samples: {len(dev_dataset)}")

    # Start with normal supervised BART training.
    train_data = transform_data(train_dataset, shuffle=True)
    model = train_model(model, train_data, dev_dataset, device, tokenizer)

    # Apply the selected RL method after supervised training.
    if method == "scst":
        model = train_scst(model, train_dataset, tokenizer, device)
    elif method == "quality":
        model = train_quality_guided(model, train_dataset, tokenizer, device)
    elif method == "twophase":
        model = train_two_phase_rl(model, train_dataset, tokenizer, device)

    print()
    print(f"Evaluation: {dataset_name} - {method}")

    # Evaluate the final model on the development set.
    dev_score = evaluate_model(model, dev_dataset, device, tokenizer)
    print(f"{dataset_name} {method} Penalized BLEU: {dev_score:.4f}")

    # Save the trained model.
    model_path = f"bart_generation_{dataset_name}_{method}.pt"
    torch.save(model.state_dict(), model_path)

    # Generate predictions for the test set.
    test_data = transform_data(test_dataset, shuffle=False)
    test_results = test_model(test_data, test_dataset["id"], device, model, tokenizer)

    if dataset_name == "etpc" and method == "scst":
        output_path = "predictions/bart/etpc-paraphrase-generation-test-output.csv"
    else:
        output_path = f"predictions/bart/etpc-paraphrase-generation-{dataset_name}-{method}.csv"

    test_results.to_csv(output_path, index=False)

    print(f"Saved model to {model_path}")
    print(f"Saved predictions to {output_path}")

    return dev_score
    
def run_small_improvements(train_dataset, dev_dataset, test_dataset, device):
    results = []

    # ============================================================
    # Type Auxiliary Loss
    # ============================================================
    print("\n===== Type Auxiliary Loss =====")

    model = BartForConditionalGeneration.from_pretrained("facebook/bart-large", local_files_only=True).to(device)
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large", local_files_only=True)

    # Create a mapping for all paraphrase types in the training data.
    types = sorted({
        x for value in train_dataset["paraphrase_type_ids"].fillna("")
        for x in re.findall(r"\d+", str(value))
    })
    type_to_idx = {x: i for i, x in enumerate(types)}

    # The extra classifier predicts which paraphrase types are present.
    type_classifier = torch.nn.Linear(model.config.d_model, len(type_to_idx)).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.parameters(), "lr": 3e-6},
        {"params": type_classifier.parameters(), "lr": 1e-5}
    ], weight_decay=0.01)

    # Keep the order fixed so the type labels match each batch.
    train_data = transform_data(train_dataset, shuffle=False)
    model.train()

    for epoch in range(5):
        total_loss = 0.0

        for start, batch in enumerate(tqdm(train_data, disable=TQDM_DISABLE)):
            input_ids = batch[0].to(device)
            attention_mask = batch[1].to(device)
            labels = batch[2].to(device)
            labels = labels.clone()
            labels[labels == tokenizer.pad_token_id] = -100

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            # Use the encoder representation to predict the paraphrase type.
            hidden = model.model.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            pooled = (hidden * attention_mask.unsqueeze(-1).float()).sum(1) / attention_mask.sum(1).clamp_min(1).unsqueeze(-1)

            type_targets = torch.zeros(input_ids.size(0), len(type_to_idx), device=device)
            rows = train_dataset.iloc[start * 4:start * 4 + input_ids.size(0)]

            for i, value in enumerate(rows["paraphrase_type_ids"].fillna("")):
                for type_id in re.findall(r"\d+", str(value)):
                    if type_id in type_to_idx:
                        type_targets[i, type_to_idx[type_id]] = 1.0

            type_loss = F.binary_cross_entropy_with_logits(type_classifier(pooled), type_targets)

            # Keep the type objective smaller than the main generation loss.
            loss = loss + 0.03 * type_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(type_classifier.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1}/5, Avg Loss: {total_loss / len(train_data):.4f}")

    score = evaluate_model(model, dev_dataset, device, tokenizer)
    results.append(("Type Auxiliary Loss", score))

    # ============================================================
    # Type-Aware Generation
    # ============================================================
    print("\n===== Type-Aware Generation =====")

    model = BartForConditionalGeneration.from_pretrained("facebook/bart-large", local_files_only=True).to(device)
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large", local_files_only=True)

    # Add special tokens so the model can see the paraphrase types explicitly.
    type_tokens = sorted({
        f"TYPE_{x}"
        for value in train_dataset["paraphrase_type_ids"].fillna("")
        for x in re.findall(r"\d+", str(value))
    })
    tokenizer.add_special_tokens({"additional_special_tokens": type_tokens})
    model.resize_token_embeddings(len(tokenizer))

    input_texts = []
    targets = []

    for _, row in train_dataset.iterrows():
        type_ids = " ".join(
            f"TYPE_{x}" for x in re.findall(r"\d+", str(row.get("paraphrase_type_ids", "")))
        )
        input_texts.append(
            f"{row['sentence1']} {tokenizer.sep_token} {row.get('sentence1_segment_location', '')} {tokenizer.sep_token} {type_ids}"
        )
        targets.append(str(row["sentence2"]))

    encodings = tokenizer(input_texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    target_encodings = tokenizer(targets, padding=True, truncation=True, max_length=256, return_tensors="pt")
    train_tensor = TensorDataset(encodings["input_ids"], encodings["attention_mask"], target_encodings["input_ids"])
    train_data = DataLoader(train_tensor, batch_size=4, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-6, weight_decay=0.01)

    model.train()

    for epoch in range(5):
        total_loss = 0.0

        for batch in tqdm(train_data, disable=TQDM_DISABLE):
            input_ids, attention_mask, labels = [x.to(device) for x in batch]
            labels = labels.clone()
            labels[labels == tokenizer.pad_token_id] = -100

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

            optimizer.zero_grad()
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += outputs.loss.item()

        print(f"Epoch {epoch + 1}/5, Avg Loss: {total_loss / len(train_data):.4f}")

    # Evaluate with the same type-aware input format used for training.
    model.eval()
    predictions = []

    dev_texts = []

    for _, row in dev_dataset.iterrows():
        type_ids = " ".join(
            f"TYPE_{x}" for x in re.findall(r"\d+", str(row.get("paraphrase_type_ids", "")))
        )
        dev_texts.append(
            f"{row['sentence1']} {tokenizer.sep_token} {row.get('sentence1_segment_location', '')} {tokenizer.sep_token} {type_ids}"
        )

    dev_encodings = tokenizer(dev_texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    dev_data = DataLoader(TensorDataset(dev_encodings["input_ids"], dev_encodings["attention_mask"]), batch_size=4)

    with torch.no_grad():
        for batch in dev_data:
            input_ids, attention_mask = [x.to(device) for x in batch]
            outputs = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_length=50, num_beams=5, early_stopping=True)
            predictions.extend(tokenizer.batch_decode(outputs, skip_special_tokens=True))

    bleu = BLEU()
    references = dev_dataset["sentence2"].astype(str).tolist()
    inputs = dev_dataset["sentence1"].astype(str).tolist()
    bleu_score = bleu.corpus_score(references, [predictions]).score
    negative_bleu = 100 - bleu.corpus_score(inputs, [predictions]).score
    score = bleu_score * negative_bleu / 52

    print(f"BLEU Score: {bleu_score}")
    print(f"Penalized BLEU Score: {score}")
    results.append(("Type-Aware Generation", score))

    # ============================================================
    # Reverse Generation
    # ============================================================
    print("\n===== Reverse Generation =====")

    model = BartForConditionalGeneration.from_pretrained("facebook/bart-large", local_files_only=True).to(device)
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large", local_files_only=True)

    # Add reversed sentence pairs to the normal training pairs.
    reverse_train = train_dataset.copy()
    reverse_train["sentence1"], reverse_train["sentence2"] = train_dataset["sentence2"].values, train_dataset["sentence1"].values
    reverse_train = pd.concat([train_dataset, reverse_train], ignore_index=True)

    train_data = transform_data(reverse_train, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-6, weight_decay=0.01)
    model.train()

    for epoch in range(5):
        total_loss = 0.0

        for batch in tqdm(train_data, disable=TQDM_DISABLE):
            input_ids, attention_mask, labels = [x.to(device) for x in batch]
            labels = labels.clone()
            labels[labels == tokenizer.pad_token_id] = -100

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

            optimizer.zero_grad()
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += outputs.loss.item()

        print(f"Epoch {epoch + 1}/5, Avg Loss: {total_loss / len(train_data):.4f}")

    score = evaluate_model(model, dev_dataset, device, tokenizer)
    results.append(("Reverse Generation", score))
    # Generate predictions for the official ETPC test set.
    test_data = transform_data(test_dataset, shuffle=False)
    test_results = test_model(test_data, test_dataset["id"], device, model, tokenizer)

    # Save the final predictions in the required course format.
    test_results.to_csv(
        "predictions/bart/etpc-paraphrase-generation-test-output.csv",
        index=False
    )

    print("Saved ETPC test predictions to predictions/bart/etpc-paraphrase-generation-test-output.csv")

    # ============================================================
    # Regularization
    # ============================================================
    print("\n===== Regularization =====")

    model = BartForConditionalGeneration.from_pretrained("facebook/bart-large", local_files_only=True).to(device)
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large", local_files_only=True)

    train_data = transform_data(train_dataset, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-6, weight_decay=0.01)
    model.train()

    for epoch in range(5):
        total_loss = 0.0

        for batch in tqdm(train_data, disable=TQDM_DISABLE):
            input_ids, attention_mask, labels = [x.to(device) for x in batch]
            labels = labels.clone()
            labels[labels == tokenizer.pad_token_id] = -100

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

            # Label smoothing makes the model less over-confident.
            loss = F.cross_entropy(
                outputs.logits.view(-1, outputs.logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
                label_smoothing=0.05
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1}/5, Avg Loss: {total_loss / len(train_data):.4f}")

    score = evaluate_model(model, dev_dataset, device, tokenizer)
    results.append(("Regularization", score))

    # ============================================================
    # Reranking
    # ============================================================
    print("\n===== Reranking =====")

    model = BartForConditionalGeneration.from_pretrained("facebook/bart-large", local_files_only=True).to(device)
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large", local_files_only=True)

    train_data = transform_data(train_dataset, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-6, weight_decay=0.01)
    model.train()

    for epoch in range(5):
        total_loss = 0.0

        for batch in tqdm(train_data, disable=TQDM_DISABLE):
            input_ids, attention_mask, labels = [x.to(device) for x in batch]
            labels = labels.clone()
            labels[labels == tokenizer.pad_token_id] = -100

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

            optimizer.zero_grad()
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += outputs.loss.item()

        print(f"Epoch {epoch + 1}/5, Avg Loss: {total_loss / len(train_data):.4f}")

    # Generate five candidates and choose the one with the best quality score.
    model.eval()
    predictions = []

    for start in range(0, len(dev_dataset), 4):
        rows = dev_dataset.iloc[start:start + 4]
        texts = [input_text_from_row(row, tokenizer) for _, row in rows.iterrows()]

        enc = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **enc,
                max_length=50,
                num_beams=5,
                num_return_sequences=5,
                early_stopping=True
            )

        candidates = tokenizer.batch_decode(outputs, skip_special_tokens=True)

        for i, (_, row) in enumerate(rows.iterrows()):
            source = str(row["sentence1"])
            group = candidates[i * 5:(i + 1) * 5]
            scores = []

            for candidate in group:
                semantic = semantic_similarity(source, candidate)
                lexical = lexical_variation(source, candidate)
                syntactic = syntactic_variation(source, candidate)
                source_words = set(word_tokens(source))
                target_words = set(word_tokens(candidate))
                copying = len(source_words & target_words) / len(source_words) if source_words else 0.0

                # Prefer semantic similarity and variation, while reducing copying.
                scores.append(
                    0.45 * semantic
                    + 0.25 * lexical
                    + 0.20 * syntactic
                    - 0.10 * copying
                )

            predictions.append(group[int(np.argmax(scores))])

    references = dev_dataset["sentence2"].astype(str).tolist()
    inputs = dev_dataset["sentence1"].astype(str).tolist()
    bleu = BLEU()
    bleu_score = bleu.corpus_score(references, [predictions]).score
    negative_bleu = 100 - bleu.corpus_score(inputs, [predictions]).score
    score = bleu_score * negative_bleu / 52

    print(f"BLEU Score: {bleu_score}")
    print(f"Penalized BLEU Score: {score}")
    results.append(("Reranking", score))

    print("\n===== Small Improvements Completed =====")
    return results
    
def finetune_paraphrase_generation(args):
    if args.data == "both":
        datasets = ["etpc", "paranmt"]
    else:
        datasets = [args.data]

    # Run all five small improvements together.
    if args.method == "small":
        for dataset_name in datasets:
            if dataset_name == "etpc":
                full_dataset = pd.read_csv("data/etpc-paraphrase-train.csv")
                train_dataset, dev_dataset = train_test_split(full_dataset, test_size=0.2, random_state=args.seed)
                test_dataset = pd.read_csv("data/etpc-paraphrase-generation-test-student.csv")
            else:
                train_dataset, dev_dataset = load_paranmt_training_data(args.seed)
                test_dataset = pd.read_csv("data/etpc-paraphrase-generation-test-student.csv")

            device = torch.device("cuda") if args.use_gpu and torch.cuda.is_available() else torch.device("cpu")
            run_small_improvements(train_dataset, dev_dataset, test_dataset, device)
        return
    if args.method == "all":
        methods = ["baseline", "scst", "quality", "twophase"]
    else:
        methods = [args.method]

    results = []

    for method in methods:
        for dataset_name in datasets:
            print()
            print("=" * 70)
            print(f"STARTING METHOD: {method}")
            print(f"TRAINING DATA: {dataset_name}")
            print("=" * 70)

            dev_score = run_single_experiment(method, dataset_name, args.seed, args.use_gpu)

            results.append({
                "method": method,
                "dataset": dataset_name,
                "penalized_bleu": dev_score
            })

    results_df = pd.DataFrame(results)

    print()
    print("=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(results_df.to_string(index=False))

    results_df.to_csv("predictions/bart/bart_experiment_summary.csv", index=False)

    print("\nSaved summary to predictions/bart/bart_experiment_summary.csv")

if __name__ == "__main__":
    args = get_args()
    seed_everything(args.seed)
    finetune_paraphrase_generation(args)
    
