import json
import random
import os

def split_data(input_file, train_file, test_file, train_ratio=0.9):
    """
    Splits a .jsonl file into training and testing sets.

    Args:
        input_file (str): Path to the input .jsonl file.
        train_file (str): Path to the output training .jsonl file.
        test_file (str): Path to the output testing .jsonl file.
        train_ratio (float): The proportion of the dataset to allocate to the training set.
    """
    lines = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            lines.append(line)

    # Shuffle the lines randomly
    random.shuffle(lines)

    # Calculate split index
    split_index = int(len(lines) * train_ratio)

    # Split the data
    train_lines = lines[:split_index]
    test_lines = lines[split_index:]

    # Write to train file
    with open(train_file, 'w', encoding='utf-8') as f:
        for line in train_lines:
            f.write(line)

    # Write to test file
    with open(test_file, 'w', encoding='utf-8') as f:
        for line in test_lines:
            f.write(line)

    print(f"Successfully created training set with {len(train_lines)} samples: {train_file}")
    print(f"Successfully created test set with {len(test_lines)} samples: {test_file}")

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))

    input_path = os.path.join(script_dir, "path/to/input.jsonl")
    train_path = os.path.join(script_dir, "train.jsonl")
    test_path = os.path.join(script_dir, "test.jsonl")

    split_data(input_path, train_path, test_path, train_ratio=0.9)
