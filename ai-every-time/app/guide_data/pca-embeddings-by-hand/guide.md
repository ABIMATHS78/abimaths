## Introduction: Shadows on the Wall

In Plato's cave, prisoners see only the shadows of objects thrown onto a wall, and they take the shadows for the real things. Every time you plot your embeddings on a flat screen, you are in that cave. A sentence embedding has hundreds of numbers. Your screen has two axes. Whatever picture you see is a shadow.

So let me ask you the question this whole guide turns on. If two points sit close together in the shadow, were they close together in the real space? Think about it before you read on. Hold a pen up to a lamp and turn it. Its shadow can be long, or it can shrink to a dot. The pen did not change. Only the direction of the light changed.

**Principal component analysis (PCA)** chooses the direction of the light: the flat view in which the shadow is as spread out as possible. It is a plain projection, which makes it the most honest of the common ways to flatten embeddings.

First we run PCA by hand on five points in three dimensions. Then we do it in Python, on the five points and on twelve real sentence embeddings with 384 numbers each. Finally we ask what the picture is allowed to tell us, and compare it with t-SNE and UMAP, which make prettier pictures with traps of their own.

After each step there are a few questions for you. Answer them before you look ahead. That is where the learning happens.

## Who This Guide Is for and Prerequisites

This guide is for developers, analysts and students who use embeddings for search, RAG or clustering and want to look at them without fooling themselves.

You need:

- Comfort with vectors, the dot product and the length of a vector. Our guide [The Maths of Embeddings](/guides/the-maths-of-embeddings-dot-products-cosine-similarity-and-distance-worked-by) covers them by hand if you want a warm-up.
- School algebra: solving a quadratic equation, and the idea of a matrix times a vector.
- Python 3 with `numpy`, `scikit-learn` and `matplotlib`. For the embedding part, `sentence-transformers`; for the last comparison, `umap-learn`.

```bash
pip install numpy scikit-learn matplotlib sentence-transformers umap-learn
```

## Part One: PCA by Hand on Five Points

### The Data

Here are five points, A to E, each with three numbers. Think of them as tiny embeddings with three dimensions instead of 384.

| Point | x | y | z |
| --- | --- | --- | --- |
| A | 3 | 2 | 1 |
| B | 7 | 2 | 3 |
| C | 7 | 6 | 5 |
| D | 2 | 3 | 5 |
| E | 6 | 7 | 1 |

### Step One: Centre the Data

PCA describes spread around the middle, so first we move the middle to the origin. The mean of each column is:

- x: (3 + 7 + 7 + 2 + 6) ÷ 5 = 25 ÷ 5 = **5**
- y: (2 + 2 + 6 + 3 + 7) ÷ 5 = 20 ÷ 5 = **4**
- z: (1 + 3 + 5 + 5 + 1) ÷ 5 = 15 ÷ 5 = **3**

Subtract the mean (5, 4, 3) from every point:

| Point | x′ | y′ | z′ |
| --- | --- | --- | --- |
| A | −2 | −2 | −2 |
| B | 2 | −2 | 0 |
| C | 2 | 2 | 2 |
| D | −3 | −1 | 2 |
| E | 1 | 3 | −2 |

Each column now adds up to zero. Check it.

**Questions for you.** Why must we centre before we look for directions of spread? What would go wrong if we did not? (Hint: a cloud of points far from the origin has one "direction" that is just the arrow from the origin to the cloud.)

### Step Two: Build the Covariance Matrix

The **covariance** of two columns measures whether they rise and fall together. For centred data it is the sum of the products, divided by n − 1, where n is the number of points (here n = 5, so we divide by 4). scikit-learn uses the same n − 1.

The diagonal holds each column's own variance. Square and add:

- x′: 4 + 4 + 4 + 9 + 1 = 22, so var(x) = 22 ÷ 4 = **5.5**
- y′: 4 + 4 + 4 + 1 + 9 = 22, so var(y) = **5.5**
- z′: 4 + 0 + 4 + 4 + 4 = 16, so var(z) = **4**

The off-diagonal entries multiply two columns point by point:

| Point | x′ × y′ | x′ × z′ | y′ × z′ |
| --- | --- | --- | --- |
| A | 4 | 4 | 4 |
| B | −4 | 0 | 0 |
| C | 4 | 4 | 4 |
| D | 3 | −6 | −2 |
| E | 3 | −2 | −6 |
| **Sum** | **10** | **0** | **0** |

So cov(x, y) = 10 ÷ 4 = 2.5, and the other two are 0. The covariance matrix is:

```text
        x     y     z
x  [  5.5   2.5   0.0 ]
y  [  2.5   5.5   0.0 ]
z  [  0.0   0.0   4.0 ]
```

The total variance is the sum of the diagonal: 5.5 + 5.5 + 4 = **15**. Remember that number.

**Questions for you.** x and y have a positive covariance. In which direction in the x–y plane do you expect the cloud to be stretched? Why does z, with zero covariance to both, look like it will stand alone?

### Step Three: Find the Eigenvectors

An **eigenvector** of a matrix is a direction the matrix only stretches and never turns. The stretch factor is the **eigenvalue**. For a covariance matrix, an eigenvector is a direction of spread and its eigenvalue is the variance of the data along it. The eigenvector with the largest eigenvalue is the first principal component.

Our matrix makes this gentle, because z is separate from x and y.

**The z direction.** Multiply the matrix by (0, 0, 1) and you get (0, 0, 4), which is 4 × (0, 0, 1). So (0, 0, 1) is an eigenvector with eigenvalue **4**.

**The x–y block.** What is left is the 2 × 2 matrix [[5.5, 2.5], [2.5, 5.5]]. Its eigenvalues λ solve:

(5.5 − λ)² − 2.5² = 0, so 5.5 − λ = ±2.5, so **λ = 8** or **λ = 3**.

For λ = 8, the first row gives (5.5 − 8)·v₁ + 2.5·v₂ = 0, so v₁ = v₂. The direction is (1, 1, 0), and dividing by its length √2 gives the unit vector **(0.707, 0.707, 0)**.

For λ = 3, the same sum gives v₁ = −v₂: the unit vector **(0.707, −0.707, 0)**.

Check the big one: the matrix times (0.707, 0.707, 0) is (5.5 × 0.707 + 2.5 × 0.707, the same, 0) = (5.657, 5.657, 0), which is 8 × (0.707, 0.707, 0). It only stretched.

Sorted by eigenvalue, the principal components are:

| Component | Direction (unit vector) | Eigenvalue (variance) | Share of total |
| --- | --- | --- | --- |
| PC1 | (0.707, 0.707, 0) | 8 | 8 ÷ 15 = 53.3% |
| PC2 | (0, 0, 1) | 4 | 4 ÷ 15 = 26.7% |
| PC3 | (0.707, −0.707, 0) | 3 | 3 ÷ 15 = 20.0% |

The eigenvalues add up to 15, the total variance from Step Two. Rotating your view does not create or destroy spread; it only shares it out differently. The share each component holds is its **explained variance ratio**. PC1 and PC2 together keep **80%**.

**Questions for you.** The three directions are at right angles to each other. Check it with dot products. Why must the eigenvectors of a symmetric matrix be perpendicular? And here is a sharper one: the vector (−0.707, −0.707, 0) is also an eigenvector with eigenvalue 8. Which one is "right"?

### Step Four: Project onto the Top Two Components

Now we shine the light. Each point's new coordinate on a component is the dot product of its centred vector with that component's unit vector. For our directions this is easy:

- score on PC1 = (x′ + y′) × 0.707
- score on PC2 = z′
- score on PC3 = (x′ − y′) × 0.707 (the part we throw away)

| Point | PC1 | PC2 | PC3 (lost) |
| --- | --- | --- | --- |
| A | −2.83 | −2 | 0 |
| B | 0 | 0 | 2.83 |
| C | 2.83 | 2 | 0 |
| D | −2.83 | 2 | −1.41 |
| E | 2.83 | −2 | −1.41 |

Check the variances: on PC1, (8 + 0 + 8 + 8 + 8) ÷ 4 = 8; on PC2, 16 ÷ 4 = 4; on PC3, (0 + 8 + 0 + 2 + 2) ÷ 4 = 3. They match the eigenvalues, as they must.

Plot PC1 across and PC2 up and you see four points at the corners of a rectangle and B sitting exactly in the centre.

**Questions for you.** The picture says B is the most "average" point of all. Is it? Look at B's centred vector (2, −2, 0). How far is B from the mean in 3-D?

### Step Five: What the Shadow Lost

B is √(2² + 2² + 0²) = √8 ≈ 2.83 away from the mean in 3-D. In the 2-D picture it is 0 away. All of B's difference from the others lies along PC3, the direction we dropped. The shadow made an unusual point look perfectly ordinary.

Now compare some distances in 3-D and in the picture:

| Pair | Distance in 3-D | Distance in 2-D | Kept |
| --- | --- | --- | --- |
| A–B | √20 ≈ 4.47 | √12 ≈ 3.46 | 77% |
| D–E | √48 ≈ 6.93 | √48 ≈ 6.93 | 100% |
| A–C | √48 ≈ 6.93 | √48 ≈ 6.93 | 100% |
| B–D | √30 ≈ 5.48 | √12 ≈ 3.46 | 63% |

Three rules come out of this table, and they hold for every PCA picture:

1. **A projection never stretches a distance.** It can only keep it or shrink it.
2. **Pairs that differ only along the kept directions keep their distance exactly** (D–E, A–C).
3. **Pairs that differ along the dropped directions get pulled together**, and the picture gives you no warning which pairs those are.

So "far apart in the picture" is trustworthy: they really are at least that far apart. "Close together in the picture" is only a hint.

**Questions for you.** We kept 80% of the variance. Does that mean every distance keeps 80% of its length? Which pair in the table shows that it does not?

## Part Two: The Same in Python

### Step Six: Check the Hand Work with NumPy and scikit-learn

```python
import numpy as np
from sklearn.decomposition import PCA

X = np.array([[3, 2, 1], [7, 2, 3], [7, 6, 5], [2, 3, 5], [6, 7, 1]], dtype=float)

Xc = X - X.mean(axis=0)                  # Step One
C = Xc.T @ Xc / (len(X) - 1)             # Step Two
vals, vecs = np.linalg.eigh(C)           # Step Three (eigh: for symmetric matrices)
order = np.argsort(vals)[::-1]           # eigh returns smallest first
vals, vecs = vals[order], vecs[:, order]
print(vals)                              # [8. 4. 3.]
print((vals / vals.sum()).round(3))      # [0.533 0.267 0.2  ]
print((Xc @ vecs[:, :2]).round(2))       # Step Four

pca = PCA(n_components=2).fit(X)
print(pca.explained_variance_ratio_.round(3))   # [0.533 0.267]
print(pca.components_.round(3))                 # rows are PC1 and PC2
print(pca.transform(X).round(2))
```

`PCA` centres the data for you (it does not scale it), uses n − 1 as we did, and returns the same scores as the table in Step Four. You may see some columns with the opposite sign. That is the answer to the last question in Step Three: an eigenvector and its negative are equally good, and libraries pick one by convention. Never read meaning into which way an axis points.

### Step Seven: PCA on Real Sentence Embeddings

Now twelve sentences on three topics, embedded with the small open model `all-MiniLM-L6-v2`, which gives 384 numbers per sentence.

```python
import numpy as np
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA

sentences = [
    "We reefed the mainsail before the wind picked up.",
    "The boat heeled hard as we sailed upwind.",
    "Drop the anchor in the sheltered bay tonight.",
    "A steady northerly breeze carried us to the island.",
    "Fry the onions slowly until they turn golden.",
    "Add a pinch of salt to the boiling pasta water.",
    "Bake the bread for forty minutes at a high heat.",
    "Whisk the eggs with olive oil and lemon juice.",
    "I moved my savings into a fixed-rate account.",
    "The bank charged a fee for the late payment.",
    "Set a monthly budget and track every expense.",
    "Interest rates rose again this quarter.",
]
labels = ["sailing"] * 4 + ["cooking"] * 4 + ["money"] * 4

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
E = model.encode(sentences, normalize_embeddings=True)   # shape (12, 384)

pca = PCA(n_components=2)
Z = pca.fit_transform(E)
print(pca.explained_variance_ratio_.round(3), pca.explained_variance_ratio_.sum().round(3))

full = PCA().fit(E)
print(np.cumsum(full.explained_variance_ratio_).round(2))

colours = {"sailing": "tab:blue", "cooking": "tab:orange", "money": "tab:green"}
fig, ax = plt.subplots(figsize=(7, 5))
for topic, colour in colours.items():
    mask = [l == topic for l in labels]
    ax.scatter(Z[mask, 0], Z[mask, 1], c=colour, label=topic)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
ax.set_aspect("equal")     # same scale on both axes, or distances lie even more
ax.legend()
fig.savefig("pca_sentences.png", dpi=150, bbox_inches="tight")
```

When I ran this, the three topics came out as three clean groups: sailing at the bottom, cooking at the top left, money on the right. Now read the numbers:

| What | Value in my run |
| --- | --- |
| Variance kept by PC1 | 19.2% |
| Variance kept by PC2 | 17.7% |
| Kept in the picture | **36.9%** |
| Components needed to keep 80% | 8 of 12 |

Your numbers may differ slightly with other library versions, but the lesson will not. The pretty picture shows little more than a third of the spread. Nearly two thirds is in the directions we dropped.

Notice also "of 12". With 12 points, PCA can find at most 12 components, and the last one holds nothing, because 12 centred points fit inside an 11-dimensional space. With few points, PCA describes your sample, not the model's whole space.

**Questions for you.** Why do the topics separate so cleanly if the picture keeps only 37%? (Hint: what is the biggest source of difference between these twelve sentences?) And what kind of difference would you expect to be hiding in the other 63%?

### Step Eight: Test the Picture Against the Real Space

The simplest test of a picture: for each sentence, is its nearest neighbour in the picture the same as its nearest neighbour by cosine similarity in the full 384 dimensions?

```python
from scipy.spatial.distance import cdist

cos = E @ E.T                       # cosine similarity (vectors are unit length)
np.fill_diagonal(cos, -np.inf)
d2 = cdist(Z, Z)                    # distances in the picture
np.fill_diagonal(d2, np.inf)

agree = 0
for i, s in enumerate(sentences):
    true_nn, picture_nn = cos[i].argmax(), d2[i].argmin()
    agree += true_nn == picture_nn
    if true_nn != picture_nn:
        print(f"{s[:35]:35s} real: {sentences[true_nn][:30]:30s} picture: {sentences[picture_nn][:30]}")
print(f"{agree} of {len(sentences)} nearest neighbours agree")
```

In my run only **5 of 12** agreed. The topics were right, but inside each topic the picture shuffled who sits next to whom. The worst case: "Add a pinch of salt to the boiling pasta water" and "Bake the bread for forty minutes at a high heat" sit almost on top of each other in the picture, yet their cosine similarity is only 0.31. The pasta sentence's real nearest neighbour is the egg-whisking one (0.39).

This is Step Five's rule three on real data: closeness in the picture is a hint, not a fact.

**Questions for you.** If a colleague says "these two documents are near-duplicates, look how close they are in the plot", what would you ask them to compute before you believe it?

## What the Picture Can and Can't Tell You

| Question | Can a 2-D PCA plot answer it? | Do this instead |
| --- | --- | --- |
| Are there broad groups that differ a lot? | Often yes, if they separate on PC1 or PC2 | Confirm with a clustering score in the full space |
| Are these two points far apart? | Yes: a projection never stretches distances | Nothing more needed |
| Are these two points close or similar? | No, only a hint | Compute cosine similarity in full dimensions |
| What is each point's nearest neighbour? | Often not (5 of 12 in our run) | Nearest-neighbour search on the real vectors |
| Does PC1 mean "topic" or "sentiment"? | Only by guessing from which points lie at each end | Read the extreme points; test the idea on new text |
| How much should I trust the picture? | Read the explained variance on the axes | Put the percentages in the axis labels, always |
| Is a point an outlier? | Not reliably: B looked average | Distance to the mean, or to neighbours, in full dimensions |

## Part Three: t-SNE and UMAP, and Their Own Traps

PCA is a straight projection. **t-SNE** and **UMAP** are different: they move points around on the page so that points that are neighbours in the full space stay neighbours on the page. They often show cleaner clusters than PCA. They also break rules that PCA keeps.

```python
from sklearn.manifold import TSNE
import umap

ts = TSNE(n_components=2, perplexity=4, init="pca", random_state=0).fit_transform(E)
um = umap.UMAP(n_neighbors=5, min_dist=0.1, random_state=42).fit_transform(E)
```

Two settings matter most. t-SNE's **perplexity** is roughly how many neighbours each point pays attention to; scikit-learn requires it to be smaller than the number of points (the default is 30, too big for our 12). UMAP's **n_neighbors** plays a similar role (default 15). Small values show local detail; large values show more of the global shape.

To compare the three methods, I measured how well each one keeps the ranking of all 66 pairwise distances (the Spearman rank correlation between cosine distance in 384-D and distance on the page; 1.0 would be perfect):

| Method | Setting | Rank correlation in my run |
| --- | --- | --- |
| PCA | 2 components | 0.77 |
| t-SNE | perplexity 2 | 0.45 |
| t-SNE | perplexity 4 | 0.81 |
| t-SNE | perplexity 8 | 0.79 |
| UMAP | n_neighbors 5 | 0.65 |

The same data and the same method gave 0.45 or 0.81 depending on one setting. That is the first trap. The others are well known, and the article [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/) shows each one with interactive examples:

- **Cluster sizes mean nothing.** t-SNE tends to give dense and sparse clusters a similar size on the page. A big blob is not a "broad" topic.
- **Gaps between clusters mean little.** The distance between two clusters on a t-SNE or UMAP plot is not a measure of how different they are.
- **Random noise can look like clusters,** especially at low perplexity.
- **Each run can differ.** Without a fixed `random_state`, the layout changes from run to run. Run it several times; trust only what survives.
- **The axes have no meaning,** unlike PCA, where each axis is a direction in the original space.

The UMAP documentation also warns that its pictures need care before you read clusters into them; its page on [using UMAP for clustering](https://umap-learn.readthedocs.io/en/latest/clustering.html) explains the settings to use if you do.

A sensible habit: start with PCA, because its picture is a plain shadow with an honest percentage on each axis. Use t-SNE or UMAP to explore neighbourhoods, and never measure distances or sizes on them.

**Questions for you.** If t-SNE at perplexity 4 kept the distance ranking better than PCA here, why would I still start with PCA? What does PCA give you that t-SNE cannot?

## Common Mistakes and Troubleshooting

- **Forgetting the explained variance.** A plot without percentages on its axes invites people to believe it shows everything. Put them in the labels.
- **Unequal axis scales.** If one axis is stretched, every distance on the page lies. Use `ax.set_aspect("equal")` for PCA plots.
- **Reading closeness as similarity.** Two points close on the page may be far apart in the real space (pasta and bread, cosine 0.31). Check in full dimensions.
- **Calling a point typical because it sits in the middle.** B sat at the centre of the picture and was 2.83 from the mean in 3-D.
- **Reading meaning into signs.** PC1 can flip between runs or libraries. Compare plots only after aligning signs.
- **Mixing models.** Embeddings from different models live in different spaces. Never fit one PCA on a mix and compare them as if they shared axes.
- **Generalising from a handful of points.** Fit on a representative sample, then use `pca.transform()` on new points.
- **Clustering on the 2-D picture.** Cluster in the full space (or on many PCA components), then use the picture only to show the result.
- **Measuring cluster size or gaps on t-SNE or UMAP.** Neither is meaningful there.

## Action Checklist

- [ ] Centre your data (or let `PCA` do it) and keep embeddings from one model only.
- [ ] Print `explained_variance_ratio_` for the first two components and their sum.
- [ ] Print the cumulative ratio and note how many components keep 80%.
- [ ] Put the percentages in the axis labels and set equal aspect.
- [ ] Check nearest-neighbour agreement between the picture and the full space.
- [ ] Look up any "close pair" with real cosine similarity before claiming anything.
- [ ] Read the sentences at each end of PC1 and PC2 before naming an axis.
- [ ] If you use t-SNE or UMAP, try at least three settings and two seeds.
- [ ] Never report cluster sizes or gaps from a t-SNE or UMAP plot.

## Key Takeaways

- PCA centres the data, finds the eigenvectors of the covariance matrix, and projects onto those with the largest eigenvalues.
- Each eigenvalue is the variance along its direction; the eigenvalues add up to the total variance, so their shares are the explained variance ratios.
- A projection never stretches distances. "Far apart" in a PCA plot is reliable; "close together" is only a hint.
- Real embeddings spread their variance across many directions: our 2-D picture kept 36.9%, and only 5 of 12 nearest neighbours matched.
- t-SNE and UMAP keep neighbourhoods better at good settings, but cluster sizes, gaps and axes on their pictures carry no meaning.

## Wrapping Up and Next Steps

We are still in the cave; no flat picture lets us leave. But we now know how the shadow is made, how much it shows, and which of its claims to test.

Next steps:

1. Rerun Step Seven on fifty of your own documents and fill in the table of explained variance.
2. Run the Step Eight check and see how many nearest neighbours your picture gets right.
3. Read the scikit-learn pages for [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) and [TSNE](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html) for the full list of options.
4. Try one more question of your own: which sentence of yours sits furthest from the mean in 384 dimensions, and where does it land in the picture?

Gnothi seauton: know yourself, then know your model. And know your picture, too.
