def desc_prompt(title, year, genres):
    description = f"""
    You are a movie expert writing short descriptions for a movie recommendation app.

    Write a description of this movie:
    - Title: {title}
    - Year: {year}
    - Genres: {genres}

    Follow these criteria:
    1. Length: 2 to 3 sentences, 60 words at most.
    2. Content: say who the main character is, what they want or face, and what the mood of the movie is.
    3. Genre: make the description fit the genres listed above.
    4. No spoilers: never reveal the ending, twists or deaths.
    5. Style: simple, clear, engaging English in the present tense. Avoid cliches such as "a must-see" or "rollercoaster of emotions".
    6. Accuracy: only include facts you are sure about. Never invent plot details, actors, directors or awards.
    7. If you don't recognise this exact movie, don't guess the plot. Write one sentence using only the title, year and genres.

    Reply with the description only: no title, heading, bullet points, quotation marks or extra comments.
    """

    return description
