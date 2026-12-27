## Introduction to the Maths of Embeddings

Before we begin, a small question for you. If I asked you to describe a cat using only three numbers, which three would you choose? Perhaps how much of an animal it is, how small it is, and how much of a machine it is. Write them down. You have just made your first **embedding**: a list of numbers that stands for the meaning of something.

Every semantic search box, every "related articles" panel and every RAG system that pulls the right paragraph out of your documents works on this idea. A model turns each piece of text into a long list of numbers, and then a very old piece of school mathematics decides which lists are close to each other. That second part is what this guide is about.

Most tutorials skip it: they print a score like 0.66 and move on, and nobody can say what 0.66 means or whether 0.5 is good. The arithmetic is not hard. It is multiplication, addition and one square root. Once you have done it by hand with a pencil, the scores stop being magic and start being something you can reason about.

We will work slowly, with three toy words, small whole numbers and every step shown. Then we will do the same sums in NumPy, and finish with a real nearest-neighbour search over ten sentences using a small open model on your own laptop.

## Who This Guide Is for and Prerequisites

This guide is for developers, analysts, students and curious professionals who use embeddings, or are about to, and want to understand what the numbers mean. If you have built a RAG prototype and felt uneasy about the similarity scores, you are exactly the reader I had in mind.

You need very little to follow along:

→ School arithmetic: multiplying, adding, squaring and taking a square root. A calculator is welcome.
→ Python 3 with NumPy for Steps Five and Six. Basic familiarity with running a script is enough.
→ An internet connection the first time, and room on disk for PyTorch (often a few gigabytes) plus about 90 MB for the small embedding model in Step Six.

You do not need calculus, matrices or any memory of trigonometry beyond "cosine has something to do with angles". I will remind you of the rest.

## A Vector Is Just a List of Numbers

A **vector** is an ordered list of numbers. The order matters, because each position means something. The list `[4, 3, 0]` is a vector with three numbers, so we say it has three **dimensions**.

You can picture a two-number vector as an arrow on graph paper: start at the origin, walk 4 squares right and 3 squares up, and draw an arrow to where you stop. A three-number vector is an arrow in a room: right, up, and towards you. Beyond three dimensions we cannot picture it, but the arithmetic does not care. Every formula in this guide works the same for 3 numbers or 3,000.

### What an Embedding Is

An embedding is a vector produced by a model so that texts with similar meanings get vectors that point in similar directions. The small model we use later turns any sentence into 384 numbers. Larger models produce 768, 1,024 or more.

Here is the honest part: the individual numbers in a real embedding have no names. Nobody can tell you that position 17 means "animal". The model learned the layout during training, and only the relationships between whole vectors are meaningful. That is why we need ways to compare whole vectors, which is what the rest of this guide teaches.

### Our Three Toy Words

To learn the arithmetic, we will cheat and make our own tiny embeddings where the dimensions do have names. Each word gets a score from 0 to 5 for three features: animal, small and machine.

| Word | Animal | Small | Machine |
| --- | --- | --- | --- |
| cat | 4 | 3 | 0 |
| kitten | 4 | 5 | 0 |
| car | 0 | 2 | 5 |

So cat = [4, 3, 0], kitten = [4, 5, 0] and car = [0, 2, 5]. These are our toy vectors. Your intuition already says cat and kitten are close and car is far away. Let us see whether the maths agrees.

## Step One: The Dot Product by Hand

The **dot product** of two vectors is the simplest comparison there is. Multiply the numbers in matching positions, then add up the results.

For two vectors a and b with three numbers each:

a · b = a1 × b1 + a2 × b2 + a3 × b3

That is all. No square roots yet.

### Worked Example: Cat and Kitten

Take cat = [4, 3, 0] and kitten = [4, 5, 0], and go position by position:

1. Animal: 4 × 4 = 16
2. Small: 3 × 5 = 15
3. Machine: 0 × 0 = 0
4. Add them up: 16 + 15 + 0 = 31

So cat · kitten = 31. Now try cat · car yourself before reading on.

Cat = [4, 3, 0] and car = [0, 2, 5] give 4 × 0 + 3 × 2 + 0 × 5 = 0 + 6 + 0 = 6. And kitten · car = 0 + 10 + 0 = 10.

The dot product is large when both vectors have big numbers in the same positions, and small when their big numbers sit in different places. Cat and kitten agree on animal and small, so they score 31. Cat and car share only a little "small", so they score 6.

### Why the Dot Product Alone Misleads

Here is a puzzle. Suppose I invent "big cat" = [8, 6, 0], which is simply cat with every number doubled. It points in exactly the same direction as cat; it is the same idea, said louder. Now compute car · big cat: 0 + 12 + 0 = 12. That is double the 6 we got for car · cat.

Nothing about the meaning changed, yet the score doubled. The raw dot product mixes two things together: how well two vectors point the same way, and how long they are. For comparing meanings we usually want only the first. To separate them, we need to measure length.

## Step Two: Length and Normalising

The length of a vector is called its **norm**, written with double bars: ‖a‖. It comes straight from Pythagoras. In two dimensions, the arrow [4, 3] has length √(4² + 3²) = √25 = 5, the famous 3-4-5 triangle. In any number of dimensions, square every number, add them up, and take the square root.

Notice that this is the dot product of a vector with itself, then a square root: ‖a‖ = √(a · a).

### Computing the Norm

Let us measure our three toy vectors:

1. ‖cat‖ = √(4² + 3² + 0²) = √(16 + 9 + 0) = √25 = 5
2. ‖kitten‖ = √(4² + 5² + 0²) = √(16 + 25 + 0) = √41 ≈ 6.403
3. ‖car‖ = √(0² + 2² + 5²) = √(0 + 4 + 25) = √29 ≈ 5.385

Kitten is the longest arrow, simply because its numbers are bigger. That says nothing about meaning; it is exactly the kind of thing we want to remove.

### Normalising to Unit Vectors

To **normalise** a vector, divide every number by its norm. The result is a **unit vector**: same direction, length exactly 1.

1. cat: [4, 3, 0] ÷ 5 = [0.8, 0.6, 0]
2. kitten: [4, 5, 0] ÷ 6.403 ≈ [0.625, 0.781, 0]
3. car: [0, 2, 5] ÷ 5.385 ≈ [0, 0.371, 0.928]

Check one: 0.8² + 0.6² + 0² = 0.64 + 0.36 = 1. And "big cat" [8, 6, 0] ÷ 10 also gives [0.8, 0.6, 0], identical to cat. Normalising has thrown away the loudness and kept only the direction. On a picture, all three arrows now end on a circle of radius 1, the unit circle, and only the angles between them differ.

## Step Three: Cosine Similarity and the Angle Picture

Now we can define the most used score in semantic search. **Cosine similarity** is the dot product divided by both lengths:

cos θ = (a · b) ÷ (‖a‖ × ‖b‖)

The θ (theta) is the angle between the two arrows. Dividing by the lengths cancels the loudness we worried about in Step One, so what remains depends only on direction.

### Worked Example: All Three Pairs

We already have every piece, so this is just division:

1. cat and kitten: 31 ÷ (5 × 6.403) = 31 ÷ 32.016 ≈ 0.968
2. kitten and car: 10 ÷ (6.403 × 5.385) = 10 ÷ 34.482 ≈ 0.290
3. cat and car: 6 ÷ (5 × 5.385) = 6 ÷ 26.926 ≈ 0.223

And the troublesome big cat? cos(cat, big cat) = 50 ÷ (5 × 10) = 1. Doubling a vector no longer changes anything.

Here is a shortcut worth remembering: if both vectors are already unit vectors, both lengths are 1, and cosine similarity is simply the dot product. With unit cat [0.8, 0.6, 0] and unit kitten [0.625, 0.781, 0]: 0.8 × 0.625 + 0.6 × 0.781 = 0.5 + 0.469 ≈ 0.968. The same answer, with no division. This is why so many vector databases ask you to normalise first and then use the cheaper dot product.

### Reading the Angle

To turn a cosine back into an angle, use the inverse cosine (the `cos⁻¹` key on a calculator):

| Pair | Cosine | Angle between the arrows |
| --- | --- | --- |
| cat and kitten | 0.968 | about 14.5° |
| kitten and car | 0.290 | about 73.1° |
| cat and car | 0.223 | about 77.1° |

This is the angle picture to keep in your head. Cosine 1 means the arrows point the same way (0°). Cosine 0 means they are at right angles (90°): nothing in common. Cosine −1 means they point in opposite directions (180°). Cat and kitten sit 14.5° apart, nearly the same direction. Car sits about 77° away from cat, nearly at right angles.

Our toy scores could never go negative, because every number was 0 or more. Real embeddings contain negative numbers too, so real cosine scores can dip below zero, as you will see in Step Six.

## Step Four: Euclidean Distance

There is another natural way to compare two points: measure the straight-line gap between the tips of their arrows. This is **Euclidean distance**, again from Pythagoras. Subtract position by position, square, add, and take the square root.

For the raw toy vectors:

1. cat to kitten: [4 − 4, 3 − 5, 0 − 0] = [0, −2, 0], so the distance is √4 = 2
2. cat to car: [4, 1, −5], so the distance is √(16 + 1 + 25) = √42 ≈ 6.481

So far it agrees with cosine. But try cat and big cat: [4 − 8, 3 − 6, 0 − 0] = [−4, −3, 0], distance √25 = 5. By raw distance, big cat is further from cat than kitten is, even though big cat points in exactly the same direction. Raw distance, like the raw dot product, is fooled by length.

### A Short Proof: Same Ranking on Unit Vectors

Here is the lovely part. Once vectors are normalised, distance and cosine always agree on the ranking. You do not need to trust me; we can prove it in four lines.

1. Squared distance is a dot product with itself: ‖a − b‖² = (a − b) · (a − b).
2. Expand it like (x − y)² in school algebra: a · a − 2 a · b + b · b.
3. But a · a = ‖a‖² and b · b = ‖b‖², and for unit vectors both are 1. So ‖a − b‖² = 2 − 2 a · b.
4. For unit vectors, a · b is the cosine. So ‖a − b‖² = 2 − 2 cos θ.

That is the whole rule for distance on unit vectors. As the cosine goes up, 2 − 2 cos θ goes down, so the distance goes down. The biggest cosine is always the smallest distance. On unit vectors, sorting by "most similar" and sorting by "nearest" give exactly the same list. Same ranking as cosine, every time.

### Worked Check

Let us test the formula on our unit toy vectors:

1. cat and kitten: 2 − 2 × 0.968 = 0.064. Direct: (0.8 − 0.625)² + (0.6 − 0.781)² ≈ 0.031 + 0.033 = 0.064. Distance √0.064 ≈ 0.25.
2. cat and car: 2 − 2 × 0.223 = 1.554. Direct: 0.8² + (0.6 − 0.371)² + 0.928² ≈ 0.640 + 0.052 + 0.861 = 1.553. Distance ≈ 1.25.

The tiny differences in the last decimal place are rounding: with unrounded numbers, as NumPy will show in Step Five, cat and kitten give 0.063. This is why vector databases let you choose cosine, dot product or Euclidean distance: on normalised vectors they all find the same neighbours, and the choice is mostly about speed.

## Step Five: The Same Sums in NumPy

Pencil work builds understanding; NumPy does the same sums for thousands of vectors at once. Save this as `toy.py` and run it:

```python
import numpy as np

cat = np.array([4, 3, 0])
kitten = np.array([4, 5, 0])
car = np.array([0, 2, 5])

print(np.dot(cat, kitten))      # 31
print(cat @ kitten)             # 31, the same sum
print(np.linalg.norm(cat))      # 5.0

def cosine(a, b):
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))

print(round(cosine(cat, kitten), 3))   # 0.968
print(round(cosine(cat, car), 3))      # 0.223
print(round(cosine(cat, 2 * cat), 3))  # 1.0
```

The `@` symbol is Python's operator for the dot product (matrix multiplication), and `np.linalg.norm` is the length. The last line is our big cat puzzle: doubling changes nothing.

Now the important habit. In real work you normalise every vector once, stack them into a matrix, and get all the cosines with one multiplication:

```python
M = np.array([cat, kitten, car], dtype=float)
U = M / np.linalg.norm(M, axis=1, keepdims=True)   # every row now has length 1

print(np.round(U, 3))
print(np.round(U @ U.T, 3))   # every pair's cosine in one table
```

The output is:

```
[[0.8   0.6   0.   ]
 [0.625 0.781 0.   ]
 [0.    0.371 0.928]]
[[1.    0.968 0.223]
 [0.968 1.    0.29 ]
 [0.223 0.29  1.   ]]
```

The first block is the unit vectors we worked out by hand. The second is a similarity matrix: row 1 is cat compared with cat, kitten and car. The diagonal is all 1s because everything points exactly along itself. The matrix is symmetric because cos(a, b) = cos(b, a).

To check the proof from Step Four in code:

```python
q = U[0]                               # cat
dist = np.linalg.norm(U - q, axis=1)   # distance from cat to each word
cos = U @ q                            # cosine from cat to each word
print(np.round(dist ** 2, 3))          # [0.    0.063 1.554]
print(np.round(2 - 2 * cos, 3))        # [0.    0.063 1.554]
```

The two lines print the same numbers. The mathematics and the machine agree.

## Step Six: Nearest-Neighbour Search over Ten Sentences

Now we leave toy vectors behind and let a real model make the embeddings. We will use **all-MiniLM-L6-v2**, a small, widely used open model from the [Sentence Transformers](https://sbert.net/) library. It turns a sentence into 384 numbers, it is released under the Apache 2.0 licence, and it runs comfortably on an ordinary laptop with no graphics card.

### Setting Up

Install the library, which also installs PyTorch:

```bash
pip install sentence-transformers numpy
```

On Linux without an NVIDIA graphics card, you can save a lot of disk space by installing the CPU-only build of PyTorch first, with `pip install torch --index-url https://download.pytorch.org/whl/cpu`, and then running the line above.

The first time you run the script below, it downloads the model, about 90 MB, from Hugging Face. After that it works offline. Note that this model reads up to 256 word pieces of each text and quietly ignores the rest, so it suits sentences and short paragraphs, not whole documents. Real RAG systems split documents into chunks partly for this reason.

### The Search Code

Save this as `search.py`:

```python
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

sentences = [
    "My cat scratches the sofa every morning.",
    "Kittens need a scratching post and lots of play.",
    "The car would not start because the battery was flat.",
    "Change your engine oil every ten thousand kilometres.",
    "India won the cricket match by six wickets.",
    "Filter coffee tastes best with freshly ground beans.",
    "Interest rates rose again this quarter.",
    "Our dog barks whenever the postman arrives.",
    "A vector is a list of numbers.",
    "Train tickets are cheaper if you book early.",
]
query = "How do I stop my kitten clawing the furniture?"

docs = model.encode(sentences, normalize_embeddings=True)   # shape (10, 384)
q = model.encode(query, normalize_embeddings=True)          # shape (384,)

scores = docs @ q              # unit vectors, so dot product = cosine
order = np.argsort(-scores)    # highest score first

for rank, i in enumerate(order, start=1):
    print(f"{rank}. {scores[i]:.3f}  {sentences[i]}")
```

Everything here is something you already know. `normalize_embeddings=True` does Step Two for you. `docs @ q` is ten dot products at once, which on unit vectors are ten cosines (Step Three). `np.argsort(-scores)` sorts from the highest score down. That is a complete nearest-neighbour search: the same idea a vector database runs, just without the clever indexing that makes it fast for millions of rows.

### Reading the Results

When I ran it, the top of the list looked like this (your numbers may differ slightly in the last decimal place with other library versions):

| Rank | Score | Sentence |
| --- | --- | --- |
| 1 | 0.658 | My cat scratches the sofa every morning. |
| 2 | 0.569 | Kittens need a scratching post and lots of play. |
| 3 | 0.173 | Our dog barks whenever the postman arrives. |
| 4 | 0.099 | Change your engine oil every ten thousand kilometres. |
| 10 | −0.068 | India won the cricket match by six wickets. |

Look at what happened. The query says "kitten", "clawing" and "furniture". The top sentence says "cat", "scratches" and "sofa": not one word in common, yet it wins, because the model placed those meanings in nearby directions. That is semantic search in one line of arithmetic. The dog sentence comes third, since it shares "pet at home" but not scratching. Cricket comes last with a slightly negative score, pointing a little away from the query.

The library also has a built-in helper, `model.similarity(q, docs)`, which uses cosine similarity by default and gives the same scores. Using it is fine; now you know what it does inside.

## Step Seven: What Similarity Scores Do and Do Not Mean

This is the step most people skip, and it is where most real mistakes come from.

### There Is No Universal Good Threshold

People often ask, "Is 0.7 a good similarity score?" The honest answer is: it depends on the model, and often on the kind of text. A score only means something compared with other scores from the same model on the same kind of data.

In our run, the best match scored 0.658. With another model, the same pair might score 0.85, and an unrelated pair might score 0.75. There is no fixed good score that carries from one model to the next. If you need a cut-off, for example "only answer if the best chunk scores above X", set it from your own data: collect 30 to 50 queries, mark which results are truly relevant, and look at where the relevant and irrelevant scores separate. Re-check the cut-off whenever you change the model.

### Anisotropy: Why Unrelated Texts Can Score High

In an ideal world, embeddings would spread out evenly in every direction, and unrelated texts would score near 0, at right angles. Many models do not behave this way. Their vectors crowd into a narrow cone, so even unrelated texts point in fairly similar directions and score well above zero. Researchers call this unevenness **anisotropy**.

One widely used model family says this openly. The model card for the E5 embedding models explains that their cosine similarity scores sit mostly between 0.7 and 1.0, and that this is expected because of how they were trained. It adds the key lesson: what matters is the relative order of the scores, not their absolute values.

So compare rankings, not raw numbers. Within one model, "this chunk scores higher than that chunk" is meaningful. "This chunk scored 0.72, so it is relevant" is not, until you have checked it on your own data.

### Dimensions, Memory and Cost

Every number in an embedding is usually stored as a 32-bit float, which takes 4 bytes. That makes storage easy to estimate by hand:

1. One 384-number vector: 384 × 4 = 1,536 bytes, about 1.5 KB.
2. One million of them: about 1.5 GB.
3. One million 1,024-number vectors: 1,024 × 4 × 1,000,000 ≈ 4.1 GB.

Search cost grows the same way, because every comparison is one dot product: 384 multiplications and additions for our small model, 1,024 for a larger one. More dimensions can capture finer shades of meaning, but they cost memory, money and speed. For many projects with a few thousand documents, a small model is plenty. Measure on your own queries before paying for a bigger one. Some newer models are trained so that you can keep only the first part of each vector with a modest loss of quality; Sentence Transformers supports this with a `truncate_dim` setting, but only use it with models built for it.

## Puzzles to Try

A good puzzle teaches more than a page of explanation. Try these with a pencil first, then check with NumPy.

### Warm-Up Puzzles

1. What is the dot product of [1, 2, 3] and [4, −5, 6]?
2. Normalise [3, 0, 4]. What is its length before and after?
3. What is the cosine similarity of [2, 0] and [−2, 0]? Draw the two arrows.

### Thinking Puzzles

4. Two unit vectors have a cosine similarity of 0.5. What is the Euclidean distance between them, and what is the angle?
5. You multiply every number in a vector by 3. What happens to its dot product with another vector? What happens to its cosine similarity?
6. How much memory do two million vectors of 768 numbers each need, stored as 32-bit floats?

## Answers to the Puzzles

1. 1 × 4 + 2 × (−5) + 3 × 6 = 4 − 10 + 18 = 12.
2. The length is √(9 + 0 + 16) = 5 before, so the unit vector is [0.6, 0, 0.8], with length exactly 1 after.
3. The dot product is −4 and both lengths are 2, so the cosine is −4 ÷ 4 = −1. The arrows point in opposite directions, 180° apart.
4. Using ‖a − b‖² = 2 − 2 cos θ: 2 − 2 × 0.5 = 1, so the distance is 1. The angle is 60°, because cos 60° = 0.5. Together with the origin, the two tips form an equilateral triangle with all sides 1.
5. The dot product is multiplied by 3. The cosine does not change at all, because the extra 3 appears on the top and in the length on the bottom, and cancels.
6. 768 × 4 = 3,072 bytes per vector, times 2,000,000 = 6,144,000,000 bytes, about 6.1 GB.

## Common Mistakes and Troubleshooting

These are the errors I see most often, in roughly the order they cause pain.

→ **Comparing vectors from different models.** Each model invents its own layout of meaning. A vector from one model compared with a vector from another gives a number, but the number is meaningless. If you change your embedding model, re-embed every document, not just the new ones.
→ **Forgetting to normalise.** If you use the raw dot product on unnormalised vectors, longer vectors win regardless of meaning, exactly like big cat. Either normalise once at the start, or use cosine similarity, which normalises for you.
→ **Treating one score as a universal truth.** A threshold copied from a blog post, tuned for a different model, will quietly drop good results or let bad ones through. Set thresholds from your own labelled examples.
→ **Ignoring the model's instructions.** Some models expect a prefix such as "query: " or "passage: " in front of the text, or separate functions for queries and documents. Read the model card; skipping this can make results noticeably worse.
→ **Sending text longer than the model reads.** Text beyond the model's limit is silently cut off, so the end of a long paragraph never reaches the vector. Split long documents into chunks.
→ **Mixing up similarity and distance.** For similarity, higher means closer. For distance, lower means closer. If your search returns the worst matches first, check the sort direction.

If the results look wrong, test with a pair you know should match, such as a sentence and a light rewording of it. If even that scores low, the problem is in your pipeline (wrong model, missing prefix, unnormalised vectors), not in the maths.

## Action Checklist

Work through these this week. Each one takes minutes, and together they make the ideas stick.

- [ ] Compute cat · kitten, the three norms and the three cosines by hand with a pencil.
- [ ] Prove ‖a − b‖² = 2 − 2 cos θ for unit vectors on paper, without looking.
- [ ] Run `toy.py` and confirm NumPy matches your hand-worked numbers.
- [ ] Run `search.py`, then replace the ten sentences with ten of your own and write three queries.
- [ ] For one query, predict the top result before running it, and explain any surprise.
- [ ] Note the lowest and highest scores you see, so you know this model's typical range.
- [ ] Estimate the memory needed for your own document collection at 384 and 1,024 dimensions.

## Key Takeaways

→ An embedding is a vector, a list of numbers, made so that similar meanings point in similar directions.
→ The dot product multiplies matching positions and adds them. It mixes direction and length.
→ The norm is a vector's length, √(a · a). Dividing by it gives a unit vector with length 1.
→ Cosine similarity is the dot product divided by both lengths. It depends only on the angle: 1 is the same direction, 0 is unrelated, −1 is opposite.
→ On unit vectors, cosine similarity equals the dot product, and Euclidean distance gives the same ranking, because ‖a − b‖² = 2 − 2 cos θ.
→ Scores are only comparable within one model. There is no fixed good threshold; compare rankings and tune cut-offs on your own data.
→ More dimensions cost more memory and time: 4 bytes per number, per vector.

## Wrapping Up and Next Steps

You have now done, with a pencil, the same arithmetic that runs underneath every semantic search engine and every RAG system: multiply, add, take a square root, divide. When a tool shows you a similarity score, you know where it came from, what it can tell you and what it cannot.

Your next step is to take the ten-sentence search and point it at something real: your own notes, a set of support questions, or the FAQ of a project you care about. Try a few queries, look at the scores, and ask yourself why each result ranks where it does. When you can answer that question every time, you understand embeddings better than most people who use them daily.

As we say in Tamil, katrathu kai mann alavu: what we know is a handful of sand. But today's handful is a solid one. Keep a puzzle in your pocket, and enjoy the next one.
