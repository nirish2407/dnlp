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


def finetune_paraphrase_generation(args):
    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")
    model = BartForConditionalGeneration.from_pretrained("facebook/bart-large", local_files_only=True)
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large", local_files_only=True)

    train_dataset = pd.read_csv("data/etpc-paraphrase-train.csv")
    test_dataset = pd.read_csv("data/etpc-paraphrase-generation-test-student.csv")
    # dev_dataset = pd.read_csv("data/etpc-paraphrase-dev.csv")

    # You might do a split of the train data into train/validation set here
    # Split the training dataset into:
    #   - 80% training
    #   - 20% validation (development)
    train_dataset, dev_dataset = train_test_split(
        train_dataset,
        test_size=0.2,
        random_state=args.seed
    )

    train_data = transform_data(train_dataset)
    dev_data = transform_data(dev_dataset)
    test_data = transform_data(test_dataset)

    print(f"Loaded {len(train_dataset)} training samples.")

    model = train_model(model, train_data, dev_dataset, device, tokenizer)

    print("Training finished.")

    bleu_score = evaluate_model(model, dev_dataset, device, tokenizer)
    print(f"The penalized BLEU-score of the model is: {bleu_score:.3f}")

    test_ids = test_dataset["id"]
    test_results = test_model(test_data, test_ids, device, model, tokenizer)
    test_results.to_csv(
        "predictions/bart/etpc-paraphrase-generation-test-output.csv", index=False
    )


if __name__ == "__main__":
    args = get_args()
    seed_everything(args.seed)
    finetune_paraphrase_generation(args)
