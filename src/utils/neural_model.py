"""Next-movie model: given the last 5 movies a user watched, score every movie as the next one.

Skeleton to fill in. Shapes use B = batch size, W = window size (5), D = embedding size (384),
N = number of movies (9,742).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .data_loader import create_dataloaders


class NextMovieModel(nn.Module):
    def __init__(self, info: dict) -> None:
        super().__init__()

        # Looks up each movie's description embedding: row numbers (B, W) -> embeddings (B, W, D)
        # freeze=True keeps them fixed; try freeze=False later to let training adjust them
        self.movie_embedding = nn.Embedding.from_pretrained(info['movie_embeddings'], freeze=True)

        # TODO: define your layers here. The last layer must output one score per movie (N = info['n_movies'])
        # Ideas: average the W embeddings, then nn.Linear layers; or an nn.GRU / nn.LSTM over the W movies

    def forward(self, input_movies: torch.Tensor) -> torch.Tensor:
        """input_movies: (B, W) row numbers -> returns logits: (B, N), one score per movie."""
        movies = self.movie_embedding(input_movies)  # (B, W, D)

        # TODO: turn `movies` (B, W, D) into scores for every movie (B, N)
        raise NotImplementedError


if __name__ == '__main__':
    BATCH_SIZE = 256
    EPOCHS = 10
    LEARNING_RATE = 1e-3

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_loader, val_loader, info = create_dataloaders(batch_size=BATCH_SIZE)

    model = NextMovieModel(info).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f'device: {device} | training examples: {len(train_loader.dataset):,} | movies: {info["n_movies"]:,}')

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_hit_rate = evaluate(model, val_loader, device)
        print(f'epoch {epoch:>2} | train loss {train_loss:.3f} | val loss {val_loss:.3f} | val hit rate@10 {val_hit_rate:.1%}')

    # TODO (optional): save the trained model, e.g. torch.save(model.state_dict(), 'data/next_movie_model.pt')
