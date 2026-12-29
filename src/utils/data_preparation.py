"""Turn each user's rating history into sliding-window training examples.

For every user, ratings are sorted oldest first. Each window of WINDOW_SIZE movies becomes the
input, and the movie the user watched right after it becomes the target to predict.

Example with WINDOW_SIZE = 3 and a user who watched A, B, C, D, E:
    input [A, B, C] -> target D
    input [B, C, D] -> target E
"""

from pathlib import Path

import polars as pl

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
WINDOW_SIZE = 5  # how many past movies the model sees; change this to try other sizes


def make_sequences(ratings: pl.DataFrame, window_size: int = WINDOW_SIZE) -> pl.DataFrame:
    """Return one row per window: the user, the window's movieIds (oldest first) and the next movieId."""
    # Oldest first within each user; movieId breaks ties when two ratings share the same second
    ratings = ratings.sort('userId', 'rated_at', 'movieId')

    # For the movie at each position, look back at the window_size movies the same user watched before it.
    # shift(window_size) is the oldest of those, shift(1) the one just before.
    previous_movies = [
        pl.col('movieId').shift(steps_back).over('userId')
        for steps_back in range(window_size, 0, -1)
    ]

    return (
        ratings.with_columns(
            pl.concat_list(previous_movies).alias('input_movies'),
            pl.int_range(pl.len()).over('userId').alias('position'),
        )
        # The first window_size movies of each user don't have enough history before them
        .filter(pl.col('position') >= window_size)
        .select(
            'userId',
            'input_movies',
            pl.col('movieId').alias('target_movie'),
            pl.col('rating').alias('target_rating'),
            pl.col('rated_at').alias('target_rated_at'),
        )
    )


if __name__ == '__main__':
    ratings = pl.read_parquet(DATA_DIR / 'output.parquet', columns=['userId', 'movieId', 'rating', 'rated_at'])

    sequences = make_sequences(ratings, WINDOW_SIZE)

    save_path = DATA_DIR / f'sequences_window{WINDOW_SIZE}.parquet'
    sequences.write_parquet(save_path)

    print(f'{ratings.height:,} ratings from {ratings["userId"].n_unique()} users')
    print(f'-> {sequences.height:,} training examples (window of {WINDOW_SIZE} movies)')
    print(f'saved to {save_path}')
    print(sequences.head())
