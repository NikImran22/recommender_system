"""PyTorch data loaders for the sliding-window sequences (see data_preparation.py).

Each example is: the 5 movies a user watched (oldest first) -> the movie they watched next.
Movies are given as row numbers into movie_embeddings.pkl, so the model can look up their
description embeddings with nn.Embedding.from_pretrained(info['movie_embeddings']).
"""

import pickle
from pathlib import Path

import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'


class SequenceDataset(Dataset):
    """One example per window: input_movies (window_size movie indexes) and target (one movie index)."""

    def __init__(self, sequences: pl.DataFrame) -> None:
        self.inputs = torch.tensor(sequences['input_idx'].to_numpy(), dtype=torch.long)   # shape (examples, window_size)
        self.targets = torch.tensor(sequences['target_idx'].to_numpy(), dtype=torch.long)  # shape (examples,)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {'input_movies': self.inputs[index], 'target': self.targets[index]}


def load_movie_embeddings(path: Path = DATA_DIR / 'movie_embeddings.pkl') -> tuple[list[int], torch.Tensor]:
    """Return the movieIds and their embeddings; row i of the tensor belongs to movieIds[i]."""
    with open(path, 'rb') as file:
        data = pickle.load(file)
    return data['movieId'], torch.tensor(data['embeddings'], dtype=torch.float32)


def split_by_time(sequences: pl.DataFrame, val_fraction: float = 0.2) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Hold out each user's most recent examples for validation.

    The model learns from what a user watched earlier and is tested on what they watched later.
    """
    sequences = sequences.with_columns(
        ((pl.int_range(pl.len()) + 1) / pl.len()).over('userId', order_by='target_rated_at').alias('position')
    )
    is_val = pl.col('position') > 1 - val_fraction
    return sequences.filter(~is_val).drop('position'), sequences.filter(is_val).drop('position')


def create_dataloaders(
    batch_size: int = 256,
    val_fraction: float = 0.2,
    min_target_rating: float | None = None,
    sequences_path: Path = DATA_DIR / 'sequences_window5.parquet',
) -> tuple[DataLoader, DataLoader, dict]:
    """Build the training and validation loaders.

    min_target_rating: keep only examples whose target was rated at least this much (e.g. 3.5).
    None keeps every example.

    Also returns info the model needs: the number of movies, the window size, the movie
    embeddings, and lookups between real movieIds and the indexes used here.
    """
    movie_ids, movie_embeddings = load_movie_embeddings()
    movie_to_idx = {movie_id: idx for idx, movie_id in enumerate(movie_ids)}

    sequences = pl.read_parquet(sequences_path)
    if min_target_rating is not None:
        sequences = sequences.filter(pl.col('target_rating') >= min_target_rating)

    window_size = sequences['input_movies'].list.len().max()

    # Swap real movieIds for row numbers in the embeddings table (0 to n_movies - 1)
    sequences = sequences.with_columns(
        pl.col('input_movies')
        .list.eval(pl.element().replace_strict(movie_to_idx, return_dtype=pl.Int64))
        .list.to_array(window_size)
        .alias('input_idx'),
        pl.col('target_movie').replace_strict(movie_to_idx, return_dtype=pl.Int64).alias('target_idx'),
    )

    train_sequences, val_sequences = split_by_time(sequences, val_fraction)

    train_loader = DataLoader(SequenceDataset(train_sequences), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(SequenceDataset(val_sequences), batch_size=batch_size, shuffle=False)

    info = {
        'n_movies': len(movie_ids),
        'window_size': window_size,
        'embedding_dim': movie_embeddings.shape[1],
        'movie_embeddings': movie_embeddings,
        'movie_to_idx': movie_to_idx,
        'idx_to_movie': movie_ids,  # idx_to_movie[i] is the real movieId of index i
    }
    return train_loader, val_loader, info


if __name__ == '__main__':
    train_loader, val_loader, info = create_dataloaders()

    print(f"movies: {info['n_movies']} | window size: {info['window_size']} | embedding size: {info['embedding_dim']}")
    print(f'training examples: {len(train_loader.dataset):,} | validation examples: {len(val_loader.dataset):,}')

    batch = next(iter(train_loader))
    print('\nOne training batch:')
    for name, values in batch.items():
        print(f'  {name}: shape {tuple(values.shape)}, type {values.dtype}')

    first_input = [info['idx_to_movie'][i] for i in batch['input_movies'][0].tolist()]
    first_target = info['idx_to_movie'][batch['target'][0].item()]
    print(f'\nFirst example as real movieIds: {first_input} -> {first_target}')
