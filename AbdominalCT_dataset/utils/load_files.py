import os

def load_files_from_list(file_path):
    """Load file identifiers from a text file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    with open(file_path, "r") as f:
        return [l.strip() for l in f.readlines()]