# Matrix Factorisation Recommender System (MovieLens 32M)

A movie recommender trained with **alternating least squares (ALS)**, implemented from scratch in Python with NumPy and Numba. These are practicals 1 to 5 of the Applied Machine Learning at Scale course at AIMS South Africa.

## Results

Test RMSE on a random 20% hold-out of the 32 million ratings (lower is better):

| Model | Train RMSE | Test RMSE |
|---|---|---|
| Biases and 20 latent factors | 0.6811 | 0.7757 |
| Plus genre features | 0.6789 | **0.7742** |

Genre features gave only a very small overall gain, and did **not** help on movies with no training ratings (see [Cold start](#cold-start)).

## Data

[MovieLens 32M](https://grouplens.org/datasets/movielens/32m/): 32,000,204 ratings from 200,948 users on 84,432 movies. The data is not included in this repository.

- The most common rating is 4.0 stars, followed by 3.0 and 5.0.
- Movie popularity is heavy-tailed and roughly follows a power law. The pattern is less clear for users, each of whom rated at least 20 movies.

## Model

A rating by user $`m`$ of movie $`n`$ is predicted from a user bias, a movie bias and two latent vectors:

```math
\hat r_{mn} = u_m^T v_n + b^{(u)}_m + b^{(i)}_n
```

ALS minimises the negative log joint density (up to a constant):

```math
\begin{aligned}
-\mathcal{L} = \ & \frac{\lambda}{2}\sum_{m=1}^{M}\sum_{n\in\Omega(m)} \left(r_{mn} - \hat r_{mn}\right)^2 \\
& + \frac{\tau}{2}\sum_{m=1}^{M} u_m^T u_m + \frac{\tau}{2}\sum_{n=1}^{N} v_n^T v_n \\
& + \frac{\gamma}{2}\sum_{m=1}^{M} \left(b^{(u)}_m\right)^2 + \frac{\gamma}{2}\sum_{n=1}^{N} \left(b^{(i)}_n\right)^2
\end{aligned}
```

Here $`\Omega(m)`$ is the set of movies rated by user $`m`$, and $`\Omega(n)`$ is the set of users who rated movie $`n`$.

Each iteration updates the user biases, user vectors, movie biases and movie vectors in turn. The user updates are:

```math
b^{(u)}_m = \frac{\lambda \sum_{n\in\Omega(m)} \left(r_{mn} - u_m^T v_n - b^{(i)}_n\right)}{\lambda |\Omega(m)| + \gamma}
```

```math
u_m = \left(\sum_{n\in\Omega(m)} v_n v_n^T + \frac{\tau}{\lambda} I\right)^{-1} \sum_{n\in\Omega(m)} v_n \left(r_{mn} - b^{(u)}_m - b^{(i)}_n\right)
```

The movie updates have the same form. Users (and movies) are independent of each other within a step, so they are updated in parallel with Numba.

## Choosing hyperparameters

I ran a grid search on the first 1 million ratings, with γ = 0.02 and 15 iterations. I then checked larger values of τ, and a wider range of K, with the best λ.

| Hyperparameter | Values tried | Best |
|---|---|---|
| Latent factors K | 0, 2, 4, 8, 10, 16, 20, 32 | **20** |
| λ | 0.5, 1.8 | **0.5** |
| τ | 0.05, 1, 10, 20, 40 | **10** |

The best setting reached a **train RMSE of 0.7108** and a **test RMSE of 0.8247**.

- With weak regularisation, K = 20 overfits more than K = 10.
- Test error was much higher for users with few training ratings.
- The test set was also used to choose the hyperparameters (there is no separate validation set), so the reported test RMSE may be optimistic.
- Larger values of τ did worse: test RMSE was 0.8473 at τ = 20 and 0.8726 at τ = 40.
- Gains from more latent factors levelled off at about K = 16 (test RMSE 0.8253, against 0.8252 at K = 32).
- The final models use 10 iterations: the last one improved test RMSE by only 0.0008.

## Recommendations

For the final recommender, the model is trained on all ratings (train RMSE 0.6858). A new "dummy user" rates one film, only that user's vector is fitted, and movies are ranked with a down-weighted movie bias (0.05), keeping movies with at least 100 ratings.

After 5 stars for *The Fellowship of the Ring*, the top five are the other two *Lord of the Rings* films and the three *Hobbit* films.

The most polarising movies (longest latent vectors) include the *Lord of the Rings* trilogy, several *Star Wars* films, *Dumb & Dumber* and *Kill Bill: Vol. 1*.

## Genre features

Each of the 19 genres has a vector $`f_\iota`$. Each movie vector is pulled towards the scaled sum of its genre vectors, by replacing the movie vector penalty with:

```math
\frac{\tau}{2}\sum_{n=1}^{N} \left\lVert v_n - \frac{1}{\sqrt{F_n}} \sum_{\iota \in \text{features}(n)} f_\iota \right\rVert^2 + \frac{\tau}{2}\sum_{\iota} f_\iota^T f_\iota
```

where $`F_n`$ is the number of genres of movie $`n`$.

### Cold start

A movie with no training ratings gets its vector from its genres alone. On 4,685 test ratings of 4,135 such movies:

| Model | RMSE |
|---|---|
| Without genres | 1.0553 |
| With genres | 1.0582 |

Genres did not improve accuracy in this experiment.

## Running the notebook

1. Download MovieLens 32M and unzip it.
2. Install the dependencies: `pip install numpy numba scipy matplotlib jupyter`
3. Open `MLAS_practicals_1_to_5_Optimised.ipynb`.
4. The notebook was written in Google Colab. To run it locally, remove the Google Drive mounting cell and set `PATH` to your `ratings.csv`. Keep `movies.csv` in the same folder.
5. Run the cells in order.
