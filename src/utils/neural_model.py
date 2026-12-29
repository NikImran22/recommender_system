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


def hit_rate_at_k(logits: torch.Tensor, targets: torch.Tensor, k: int = 10) -> float:
    """Share of examples whose real next movie is in the model's top k."""
    top_k = logits.topk(k, dim=1).indices                # (B, k)
    hits = (top_k == targets.unsqueeze(1)).any(dim=1)    # (B,) True if the target is in the top k
    return hits.float().mean().item()


def train_one_epoch(model, loader, optimizer, device) -> float:
    """One pass over the training data. Returns the average loss."""
    model.train()
    total_loss = 0.0

    for batch in tqdm(loader, desc='Training', leave=False):
        input_movies = batch['input_movies'].to(device)  # (B, W)
        targets = batch['target'].to(device)             # (B,)

        # TODO: the four training steps
        # 1. clear the old gradients
        # 2. logits = model(input_movies)
        # 3. loss = F.cross_entropy(logits, targets)
        # 4. backpropagate and update the weights
        loss = ...

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, float]:
    """Average loss and hit rate@10 on the validation data (no weight updates)."""
    model.eval()
    total_loss, total_hits = 0.0, 0.0

    for batch in loader:
        input_movies = batch['input_movies'].to(device)
        targets = batch['target'].to(device)

        # TODO: get the logits and loss for this batch (same as training, minus the update steps)
        logits = ...
        loss = ...

        total_loss += loss.item()
        total_hits += hit_rate_at_k(logits, targets, k=10)

    return total_loss / len(loader), total_hits / len(loader)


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
