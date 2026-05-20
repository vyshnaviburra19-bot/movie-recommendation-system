import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("movies.csv")

# Fill missing values
movies['genres'] = movies['genres'].fillna('')

# Convert genres into vectors
cv = CountVectorizer(stop_words='english')
count_matrix = cv.fit_transform(movies['genres'])

# Calculate cosine similarity
cosine_sim = cosine_similarity(count_matrix)

# Create index mapping
indices = pd.Series(movies.index, index=movies['title']).drop_duplicates()

# Recommendation function
def recommend_movies(title):
    idx = indices[title]

    sim_scores = list(enumerate(cosine_sim[idx]))

    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    sim_scores = sim_scores[1:6]

    movie_indices = [i[0] for i in sim_scores]

    return movies['title'].iloc[movie_indices]

# Example
movie_name = "Toy Story (1995)"

print("Recommended Movies for:", movie_name)
print(recommend_movies(movie_name))