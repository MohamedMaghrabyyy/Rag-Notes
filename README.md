
# Retrieval-Augmented Generation (RAG)

## 1. Overall Structure of RAG

The overall structure of RAG is that a **prompt is passed to the retriever**, which searches the knowledge base to find the documents most relevant to the prompt.

The retriever then uses these documents to create an **augmented prompt**, which is sent to the LLM along with the original prompt.

The process:

1. User submits a prompt.
2. Retriever searches the knowledge base for relevant documents.
3. Relevant documents are retrieved.
4. Retrieved documents are added to the original prompt to create an augmented prompt.
5. The augmented prompt is sent to the LLM to generate a response.

---

## 2. Types of Search

There are two main types of search:

### 2.1 Keyword Search

The retriever searches for exact words or terms from the prompt in the documents.

It focuses on matching the actual words rather than understanding their meaning.

**Example:**

- Query: `How to configure PostgreSQL connections?`
- A document containing the exact phrase `PostgreSQL connections` is likely to receive a high score.

### 2.2 Semantic Search

The retriever checks whether documents contain text with a similar **meaning** to the prompt, even if they don't use the exact same words.

It relies on semantic representations (embeddings) to measure similarity.

**Example:**

- Query: `How can I improve database performance?`
- A document discussing `SQL query optimization` could be retrieved even though it doesn't contain the exact words from the query.

### 2.3 Hybrid Search

Usually, both approaches are used together in what's called **Hybrid Search**.

A typical workflow:

1. Keyword search retrieves a set of relevant documents.
2. Semantic search retrieves another set of relevant documents.
3. Metadata filtering can narrow down the results based on specific criteria.
4. Results from both searches are combined, usually through a ranking/fusion mechanism.
5. The final documents are used to create the augmented prompt.

**Important:**

- Each search method might retrieve 20–50 documents. This is a possible configuration, not a fixed rule.
- Combining results doesn't necessarily mean simply appending them. Hybrid search often uses a technique such as **Reciprocal Rank Fusion (RRF)** to combine rankings from different search methods.

---

## 3. Metadata Filtering

**Metadata filtering** excludes documents based on predefined criteria.

It filters based on metadata, not the actual content/text of the documents.

It's very similar to a SQL `WHERE` clause.

For example, imagine documents have the following metadata:

| Document | Role | Department |
|---|---|---|
| Doc A | Admin | HR |
| Doc B | Employee | IT |
| Doc C | Admin | IT |

If we want documents accessible to admins, we can filter using:

```sql
WHERE role = 'Admin'
```

This leaves us with Doc A and Doc C.

Metadata filtering doesn't perform retrieval by itself. Instead, it narrows down the results of other search methods.

It can also be used to enforce access-control rules based on the user's role.

**Important:** Metadata filtering isn't necessarily unrelated to what the user wrote in the prompt.

For example, a prompt asking for documents from 2025 could be translated into a metadata filter on the document's date.

The important distinction is that filtering operates on structured metadata rather than searching the document's textual content.

### Advantages

- Simple to understand and debug.
- Mature, reliable, and well-tested.
- Enforces strict filtering criteria.
- Useful for access control and narrowing down retrieval results.

### Disadvantages

- Useless as a standalone semantic retrieval method.
- Doesn't search or understand document content.
- Cannot discover relevant documents based on meaning by itself.

---

## 4. Keyword Search: TF-IDF

The keyword search approach ignores the order of words completely and focuses on how frequently words from the prompt appear in a document.

One common approach used for this is **TF-IDF (Term Frequency–Inverse Document Frequency)**.

Let's understand how it works step by step.


### 4.1 Binary Term-Document Matrix

First, we create a vocabulary containing all the unique words in the system's documents.

Then, for every document, we create a **sparse vector** containing an entry for every word in the system's vocabulary. Initially, all values are set to `0`.

A **sparse vector** is a vector in which most values are zero. Instead of storing all these zeros, we can store only the non-zero values to save memory.

We then arrange these vectors in a grid to create a **sparse term-document matrix**, where:

- Each column represents a document.
- Each row represents a word.
- Each cell represents whether that word exists in that document.

Initially, we can assign:

- `1` if the word exists in the document.
- `0` if it doesn't.

**Problem:** This ignores the frequency of words. A word appearing once gets the same value as a word appearing 20 times.

**Note:** An alternative way to organize the same word-document relationships is using an **inverted index**, where we start with a word and map it directly to the documents containing it. This is commonly implemented using a map (dictionary).


### 4.2 Term Frequency (TF)

To solve this, instead of assigning `1` whenever a word exists, we increment its value every time it appears.

However, this introduces another problem: longer documents naturally have more occurrences of words.

To address this, we normalize the frequency by dividing the number of occurrences of a word by the total number of words in the document.

**Formula:**

$$
TF(t,d) =
\frac{f_{t,d}}{|d|}
$$

Where:

- $t$ = Term (word).
- $d$ = Document.
- $f_{t,d}$ = Number of times term $t$ appears in document $d$.
- $|d|$ = Total number of words in document $d$.

This gives us the **Term Frequency (TF)**.

### 4.3 Inverse Document Frequency (IDF)

This is better, but it still ignores the importance of individual words.

For example, words like `the`, `and`, and `a` appear in many documents, so they aren't particularly useful for identifying relevant documents.

We need to give more weight to words that are less common across the document collection.

To achieve this, we calculate the number of documents containing a particular word divided by the total number of documents, then invert the ratio.

This is called **Inverse Document Frequency (IDF)**.

**Formula:**

$$
IDF(t) =
\log\left(\frac{N}{DF(t)}\right)
$$

Where:

- $t$ = Term (word).
- $N$ = Total number of documents.
- $DF(t)$ = Number of documents containing term $t$.
- $\log$ used to prevent the weights from becoming excessively large.

The inverse document frequency gives higher weights to rare words and lower weights to common words.

### 4.4 TF-IDF

Finally, we multiply the term frequency by the inverse document frequency.

**Formula:**

$$
TFIDF(t,d) = TF(t,d) \times IDF(t)
$$

Expanding the formula:

$$
TFIDF(t,d) =
\frac{f_{t,d}}{|d|}
\times
\log\left(\frac{N}{DF(t)}\right)
$$

This is called **Term Frequency–Inverse Document Frequency (TF-IDF)**.

The final weight of a word depends on:

1. How frequently it appears in a particular document.
2. How rare it is across the entire document collection.


**Example:**

Imagine we have 100 documents:

| Word | Documents containing it | IDF |
|---|---:|---:|
| `the` | 100 | 0 |
| `database` | 20 | Higher |
| `PostgreSQL` | 5 | Even higher |

A document containing `PostgreSQL` frequently will receive a higher TF-IDF weight for that term than a document containing mostly common words.

---

## 5. Important Technical Clarifications

1. **Term-document matrix vs. inverted index:** The word-document relationships can be represented as a matrix, where rows represent words and columns represent documents. Alternatively, they can be implemented using a map (dictionary), where each word maps directly to a list of documents containing it. This is called an inverted index and allows faster, more direct access to documents when searching for a specific word.

2. **TF normalization:** Dividing by the total number of words is one possible TF normalization method. There are other variants, including raw frequency and logarithmically scaled frequency.

3. **Zero IDF:** In the basic formula, a word appearing in every document has an IDF of zero. Some implementations use smoothing to avoid zero values and handle edge cases.
   
4. **Keyword search isn't necessarily just counting matching words:** TF-IDF is one way to score documents, but modern keyword search engines commonly use **BM25**, which builds on similar ideas and is generally more sophisticated.

---

## 6. Quick Revision

| Concept | Main idea |
|---|---|
| RAG | Retrieves relevant documents and provides them as context to an LLM. |
| Keyword search | Finds documents based on matching words. |
| Semantic search | Finds documents based on meaning. |
| Hybrid search | Combines keyword and semantic search. |
| Metadata filtering | Narrows results using structured metadata. |
| TF | Measures how frequently a term appears in a document. |
| IDF | Measures how important a term is based on how rare it is across documents. |
| TF-IDF | Combines TF and IDF to score terms in documents. |
| Inverted index | Maps terms to the documents containing them. |


## 7. Keyword Search: BM25

**BM25 (Best Matching 25)** is the standard algorithm used in keyword search retrieval. It builds upon TF-IDF by introducing two important improvements:

1. Term frequency saturation.
2. Document length normalization.

### 7.1 BM25 Formula

$$
BM25(D,Q) =
\sum_{t \in Q}
IDF(t)
\times
\frac{
f(t,D)(k_1+1)
}{
f(t,D)+k_1\left(1-b+b\frac{|D|}{avgdl}\right)
}
$$

Where:

- $D$ = Document.
- $Q$ = Search query.
- $t$ = Term (word) in the query.
- $f(t,D)$ = Frequency of term $t$ in document $D$.
- $IDF(t)$ = Inverse document frequency of term $t$.
- $|D|$ = Length of the document.
- $avgdl$ = Average length of all documents.
- $k_1$ = Term frequency saturation parameter.
- $b$ = Document length normalization parameter.

### 7.2 Tunable Parameters

BM25 has two main tunable parameters:

#### 1. Term Frequency Saturation ($k_1$)

Term frequency saturation means that having a keyword 20 times instead of 10 doesn't mean doubling the relevance of the document.

In other words, **the more frequently a word appears, the less additional benefit we get from repeating it.**

- Typical range: `1.2 – 2.0`.
- Higher values allow term frequency to have a greater influence on the score.
- Lower values cause saturation to happen faster.

#### 2. Document Length Normalization ($b$)

Document length normalization adjusts the score based on the document's length relative to the average document length.

Longer documents are generally normalized downward, while shorter documents can receive a relative boost.

- Range: `0 – 1`.
- `b = 0`: No document length normalization.
- `b = 1`: Full document length normalization.

### 7.3 How BM25 Works

BM25 calculates the score of a query term in a particular document.

The process:

1. Take a query containing multiple words.
2. Calculate the BM25 score for each query term in a document.
3. Sum the scores of all query terms to get the document's total score.
4. Repeat for every document.
5. Sort the documents by their total scores.
6. Retrieve the highest-ranking documents.

### 7.4 BM25 vs. TF-IDF

BM25 builds upon the ideas behind TF-IDF by introducing improvements to its scoring mechanism.

| Feature | TF-IDF | BM25 |
|---|---|---|
| Term frequency | Yes | Yes, with saturation |
| Document length normalization | Basic normalization depends on TF variant | Explicit normalization |
| Keyword rarity (IDF) | Yes | Yes |
| Term frequency saturation | No | Yes |

**Advantages of BM25:**

- Similar computational cost to traditional TF-IDF retrieval.
- Generally better retrieval performance in many keyword-search scenarios.
- More flexibility through tunable parameters.
- Widely used as a standard ranking algorithm for keyword search retrieval.
- Provides keyword-based matching, making it useful when exact terms matter.

**Key takeaway:**

- TF-IDF considers term frequency, document length (depending on normalization), and keyword rarity.
- BM25 builds upon these concepts by introducing explicit document length normalization and term frequency saturation.

**Important:** BM25 doesn't replace keyword matching with semantic understanding. It remains a keyword-based retrieval algorithm, which is why it complements semantic search so well in hybrid RAG systems.


# 8. Semantic Search

Similar to keyword search, semantic search represents the prompt and documents as vectors and calculates how close they are to each other.

The main difference is that keyword search focuses on matching words, while semantic search uses an **embedding model** to capture meaning.

## 8.1 Embedding Models

An embedding model maps text into a point in a multidimensional space, represented by a vector.

- Text with similar meanings tends to have vectors close to each other.
- Text with different meanings tends to have vectors further apart.

These points can be represented in 2, 3, or even thousands of dimensions. Although visualizing thousands of dimensions is impossible for us, the same mathematical principles still apply.

Embedding models can generate embeddings for:
- Individual words.
- Sentences.
- Paragraphs.
- Entire documents.

The level of text being embedded depends on the model and how it is used.

## 8.2 Measuring Similarity

There are different ways to measure the similarity or distance between vectors.

### Euclidean Distance

Measures the straight-line distance between two points (the shortest distance between them).

Smaller distances indicate that the vectors are closer together.

However, in high-dimensional spaces, distances can become less meaningful for distinguishing between vectors, which is one reason other similarity measures are commonly used for embeddings.

### Cosine Similarity

Measures the cosine of the angle between two vectors, checking how similar their directions are.

- `1` = Same direction (most similar).
- `0` = Perpendicular vectors (no directional similarity).
- `-1` = Opposite directions (least similar).

Higher cosine similarity means the vectors point in more similar directions.

### Dot Product

Measures the product of the magnitudes of two vectors and the cosine of the angle between them.

$$
A \cdot B = |A| \times |B| \times \cos(\theta)
$$

- Positive value = Vectors point generally in the same direction.
- `0` = Vectors are perpendicular.
- Negative value = Vectors point generally in opposite directions.

Higher dot products generally indicate greater similarity, but unlike cosine similarity, dot product is also affected by vector magnitudes.

## 8.3 How Semantic Search Works

1. The embedding model converts all documents into vectors.
2. The user's prompt is also converted into a vector using the same embedding model.
3. The similarity between the prompt vector and each document vector is calculated.
4. Documents are ranked based on their similarity scores.
5. The highest-ranking documents are retrieved and used in the augmented prompt.


### 8.4 Contrastive Training

The core idea of an embedding model is to learn how to represent pieces of text as vectors in a way that allows us to compare their similarity in meaning.

During training, the model is provided with **positive pairs** (two pieces of text that are similar in meaning) and **negative pairs** (two pieces of text that are not similar in meaning).

The training process, known as **contrastive training**, generally works as follows:

1. The model initially produces embeddings that don't yet capture meaningful semantic relationships. Its parameters are initialized, typically randomly.
2. It calculates the similarity between pairs of embeddings.
3. It uses a training objective (loss function) to encourage positive pairs to have higher similarity and negative pairs to have lower similarity.
4. The model adjusts its parameters accordingly and repeats this process across many training examples until it learns useful semantic representations.

**Additional Notes:**

- In reality, many vectors are simultaneously being pushed closer together or further apart through the optimization process.
- Using many dimensions provides more room to represent complex semantic relationships and cluster similar pieces of text.
- Vectors are abstract mathematical representations. Their individual dimensions don't necessarily have human-interpretable meanings.
- **Before training:** The embeddings generally don't capture useful semantic relationships.
- **After training:** The embeddings capture semantic relationships, meaning that texts with similar meanings tend to have vectors that are closer together.
- You should generally only compare embeddings generated by the same embedding model (or models explicitly designed to share a compatible embedding space).


## 9. Hybrid Search

The retriever performs both **keyword search** and **semantic search**, producing two separate ranked lists of documents.

Metadata filtering can then be applied to remove documents that don't meet specific criteria.

After that, the results from both searches are combined using a ranking/fusion mechanism.

### 9.1 Reciprocal Rank Fusion (RRF)

RRF combines multiple ranked lists into one final ranking.

**Formula:**

$$
RRF(d) = \sum_{r \in R} \frac{1}{k + rank_r(d)}
$$

Where:

- $d$ = Document.
- $R$ = The different ranked lists.
- $rank_r(d)$ = The position of document $d$ in ranking list $r$.
- $k$ = A hyperparameter that reduces the influence of rank differences.

**How it works:**

1. A document receives a score from each list in which it appears.
2. Its scores are summed to produce its final RRF score.
3. Documents with higher RRF scores receive higher positions in the final ranking.
4. Increasing $k$ reduces the relative difference between the contributions of higher and lower ranks.

### 9.2 Weighted Rank Fusion

Another approach is to assign different weights to each search method's ranking contribution.

For example:
- Semantic search: 80% weight.
- Keyword search: 20% weight.

This means that the final ranking gives more importance to the positions produced by semantic search.

**Important:** Weighted rank fusion is an alternative to standard RRF, but weights can also be incorporated into RRF itself. This is called **Weighted RRF**.

For example:

$$
Score(d) =
\frac{0.8}{k+rank_s(d)}
+
\frac{0.2}{k+rank_k(d)}
$$

Where:
- $rank_s(d)$ = Document's rank in semantic search.
- $rank_k(d)$ = Document's rank in keyword search.
- $k$ = RRF hyperparameter.
- `0.8` and `0.2` = Weights assigned to semantic and keyword search, respectively.




## 10. Evaluation Metrics

Evaluations measure how effectively a retriever finds relevant documents for a given prompt.

An evaluation dataset generally consists of three components:

1. **Prompts:** A collection of queries that we want to test.
2. **Set of documents:** The documents available to the retriever.
3. **Ground truth:** The expected relevant documents for each prompt, allowing us to determine which retrieved documents are relevant and which aren't.

### 10.1 Precision and Recall

**Precision:**

Measures how many of the retrieved documents are actually relevant.

$$
Precision = \frac{\text{Retrieved relevant documents}}{\text{Total retrieved documents}}
$$

**Example:**

- Total retrieved documents: 10
- Retrieved relevant documents: 6

$$
Precision = \frac{6}{10} = \frac{3}{5}
$$

**Recall:**

Measures how many of the relevant documents were successfully retrieved.

$$
Recall = \frac{\text{Retrieved relevant documents}}{\text{Total relevant documents}}
$$

**Example:**

- Total relevant documents in the ground truth: 20
- Retrieved relevant documents: 6

$$
Recall = \frac{6}{20} = \frac{3}{10}
$$

### 10.2 Top-K, Precision@K and Recall@K

**Top-K:** The first K documents in the retriever's ranked results.

Changing K can affect both precision and recall.

- **Precision@K:** Precision calculated using only the top K retrieved documents.
- **Recall@K:** Recall calculated using only the top K retrieved documents.

**Precision@K Formula:**

$$
Precision@K = \frac{\text{Relevant documents in top K}}{K}
$$

**Recall@K Formula:**

$$
Recall@K = \frac{\text{Relevant documents in top K}}{\text{Total relevant documents}}
$$

**Example:**

Imagine we have:
- 10 relevant documents in the ground truth.
- The retriever returns the following top 5 documents:

| Rank | Document | Relevant? |
|---|---|---|
| 1 | Doc A | Yes |
| 2 | Doc B | No |
| 3 | Doc C | Yes |
| 4 | Doc D | No |
| 5 | Doc E | Yes |

**Precision@3:**

There are 2 relevant documents in the top 3.

$$
Precision@3 = \frac{2}{3}
$$

**Recall@3:**

There are 2 relevant documents in the top 3, out of 10 relevant documents in total.

$$
Recall@3 = \frac{2}{10} = \frac{1}{5}
$$

**Precision@5:**

There are 3 relevant documents in the top 5.

$$
Precision@5 = \frac{3}{5}
$$

**Recall@5:**

There are 3 relevant documents in the top 5, out of 10 relevant documents in total.

$$
Recall@5 = \frac{3}{10}
$$

**Important distinction:**

- Precision@K divides by K.
- Recall@K divides by the total number of relevant documents in the ground truth.

### 10.3 Mean Average Precision (MAP)

MAP evaluates both the relevance of retrieved documents and how well they are ranked.

The process:

1. Calculate **Precision@K** at every rank (e.g., precision at the first result, then the first two, then the first three, and so on).
2. Consider only the ranks at which a relevant document was retrieved.
3. Sum the precision values at those ranks.
4. Divide the sum by the **total number of relevant documents in the ground truth**.

The result is called **Average Precision (AP)**.

We then repeat this process across multiple prompts and calculate the average AP to get **Mean Average Precision (MAP)**.

$$
MAP = \frac{1}{N}\sum_{i=1}^{N} AP_i
$$

Where:
- $N$ = Number of prompts.
- $AP_i$ = Average Precision for prompt $i$.

**Example:**

Imagine the retriever returns the following results:

| Rank | Document | Relevant? | Precision@Rank |
|---|---|---|---|
| 1 | Doc A | Yes | 1/1 |
| 2 | Doc B | No | 1/2 |
| 3 | Doc C | Yes | 2/3 |
| 4 | Doc D | No | 2/4 |
| 5 | Doc E | Yes | 3/5 |

Assume there are 4 relevant documents in the ground truth.

We only consider the precision values at ranks where relevant documents were retrieved (1, 3, and 5).

$$
AP = \frac{1 + \frac{2}{3} + \frac{3}{5}}{4}
$$

$$
AP = \frac{17}{30}
$$

Notice that we divide by 4 because there are 4 relevant documents in the ground truth, even though we only retrieved 3 of them.

### 10.4 Mean Reciprocal Rank (MRR)

**Reciprocal Rank (RR):**

Measures how high the first relevant document appears in the retrieved results.

$$
RR = \frac{1}{\text{Rank of the first relevant document}}
$$

**Example:**

If the first relevant document appears at rank 3:

$$
RR = \frac{1}{3}
$$

**Mean Reciprocal Rank (MRR):**

We calculate the reciprocal rank for each prompt and then take the average across all prompts.

$$
MRR = \frac{1}{N}\sum_{i=1}^{N} RR_i
$$

**Example:**

Imagine we have 3 prompts:

| Prompt | Rank of first relevant document | Reciprocal Rank |
|---|---|---|
| Prompt 1 | 1 | 1 |
| Prompt 2 | 2 | 1/2 |
| Prompt 3 | 4 | 1/4 |

$$
MRR = \frac{1 + \frac{1}{2} + \frac{1}{4}}{3}
$$

$$
MRR = \frac{7}{12}
$$

A higher MRR means that relevant documents tend to appear closer to the top of the results.

### 10.5 Important Notes

- **Recall / Recall@K:** Measures how effectively the retriever finds relevant documents. Recall@K is particularly important when we want to ensure that as many relevant documents as possible are retrieved within a limited number of results.
- **Precision / Precision@K:** Measures how many of the retrieved documents are actually relevant, helping assess the amount of irrelevant information being retrieved.
- **MAP:** Evaluates both relevance and ranking effectiveness across the entire list of retrieved results.
- **MRR:** Focuses on the very top of the results, measuring how quickly the retriever finds its first relevant document.

**Key distinction:**

- MAP considers the positions of **all** relevant retrieved documents.
- MRR only considers the position of the **first** relevant document.


**The K Trade-off:**

Increasing K generally increases recall because the retriever returns more documents, increasing the chance of retrieving relevant ones.

However, it also means:
- More irrelevant documents may be retrieved, potentially decreasing precision.
- More tokens are consumed when these documents are passed to the LLM.
- More processing time is required, increasing latency and potentially cost.

Therefore, we need to balance retrieving enough relevant documents with avoiding unnecessary context.

**Typical K values:**

Many RAG systems use K values between 5 and 20, depending on the dataset, retrieval quality, and available context window.



## 11. KNN, ANN and HNSW

### 11.1 KNN (K-Nearest Neighbors)

KNN is the brute-force approach to finding the nearest vectors.

The process:

1. Generate an embedding for the user's prompt.
2. Calculate the distance between the query embedding and every document embedding.
3. Sort the documents by distance (ascending) or similarity (descending).
4. Return the top K documents.

The complexity of calculating distances is approximately:

$$
O(N \times D)
$$

Where:
- N = Number of document vectors.
- D = Number of dimensions in each vector.

This becomes expensive at scale because every query requires comparing the query against all document vectors.

### 11.2 ANN (Approximate Nearest Neighbors)

ANN algorithms aim to find the nearest vectors without comparing the query against every single vector.

One approach is to use a **Proximity Graph**.

**How the graph is constructed:**

1. Compute distances between document vectors.
2. Add one node to the graph for each document vector.
3. Connect each node to its nearest neighbors.
4. This creates a web-like structure where nodes are connected to nearby nodes.

A naive approach to constructing this graph would calculate the distance between every pair of vectors.

The number of pairwise comparisons would be:

$$
\frac{N(N-1)}{2}
$$

This has a complexity of O(N²), which is expensive for large datasets.

**How ANN search works:**

1. Start at an entry node in the graph.
2. Calculate the distance between the query and the current node's neighbors.
3. Move towards a neighbor that is closer to the query.
4. Repeat the process to navigate towards the query's nearest neighbors.
5. Return the best candidates found.

Instead of comparing the query against every document vector, we navigate through the graph to find nearby vectors.

The search is approximate, meaning it doesn't guarantee that we find the mathematically exact nearest neighbors.

### 11.3 HNSW (Hierarchical Navigable Small World)

HNSW improves graph-based ANN search by introducing multiple hierarchical layers.

**How the layers are organized:**

- Layer 0 contains all document vectors.
- Layer 1 contains a smaller subset of the vectors.
- Layer 2 contains an even smaller subset.
- Higher layers become progressively sparser.

**Sparse** means that there are relatively fewer nodes and connections compared to a dense graph.

Each upper layer provides a smaller graph that allows us to navigate larger distances more efficiently.

**How HNSW search works:**

1. Start at an entry node in the top layer.
2. Navigate through its neighbors, moving towards nodes closer to the query.
3. Once we cannot find a closer neighbor in that layer, descend to the next layer.
4. Use the closest node found in the previous layer as the starting point.
5. Repeat the process until reaching Layer 0.
6. Perform a broader search in Layer 0 to find the best candidate vectors and return the top K.

HNSW explores multiple promising candidates rather than necessarily following a single path.

**Why is HNSW efficient?**

- Upper layers allow us to navigate large distances quickly.
- Lower layers allow us to explore the relevant region more thoroughly.
- We avoid comparing the query against every document vector.

HNSW trades additional indexing time and memory usage for faster queries.

### 11.4 Indexing vs. Retrieval in RAG

An important distinction is that **indexing and retrieval are two separate operations**.

**1. Indexing (Preparing the Knowledge Base)**

This happens when we initially ingest documents or when the knowledge base changes.

1. Collect documents.
2. Split documents into chunks.
3. Generate embeddings for the chunks.
4. Store the embeddings in a vector database.
5. Build the ANN index (e.g., an HNSW graph).

**2. Retrieval (Finding Relevant Documents)**

This happens for every user query.

1. Generate an embedding for the user's prompt.
2. Search the existing vector index using ANN.
3. Retrieve the top K most relevant chunks.
4. Add those chunks to the LLM's prompt.
5. The LLM generates an answer using the retrieved context.

**Important distinction:**

- We don't rebuild the index for every user query.
- When new documents are added, their embeddings are generated and the index is updated.
- When documents change or are deleted, the corresponding index entries need to be updated or removed.
- A full index rebuild may be necessary depending on the implementation and the extent of the changes.

**Key takeaway:**

- **KNN:** Compares the query against every vector to find the exact nearest neighbors.
- **ANN:** Uses approximate search techniques to find nearby vectors more efficiently.
- **HNSW:** A graph-based ANN algorithm that uses hierarchical layers to navigate the vector space efficiently.


## 12. Vector Databases

### 12.1 Designed for Vector Search
- Designed to store high-dimensional vectors (embeddings).
- Perform vector searches using ANN algorithms to find the most similar vectors.

### 12.2 Outperform Relational Databases
- Relational databases can perform vector searches, but typically use inefficient KNN searches.
- Vector databases are specifically designed for this type of search.

### 12.3 Optimized for ANN Search
- Designed to build HNSW indexes and compute vector distances efficiently.
- They scale well and perform searches quickly.


## 13. Chunking

### 13.1 Why Do We Use Chunking?

Chunking is the process of splitting a document into smaller pieces before generating embeddings.

It provides several benefits:

- **Embedding model token limits:** Some embedding models have a maximum number of tokens they can process in a single input. Chunking ensures each piece fits within that limit.
- **Better retrieval accuracy:** Smaller, focused chunks make it easier to retrieve information relevant to a specific query.
- **Lower retrieval cost and latency:** Instead of retrieving an entire document, we can retrieve only the relevant chunks and send them to the LLM.

For example, if we vectorize an entire book as one vector:
- Different chapters and topics are mixed into one representation.
- A query about a specific topic might retrieve the entire book instead of the relevant passage.
- Sending the entire book to the LLM consumes unnecessary tokens.

**Note:** Chunking does not necessarily reduce the total number of tokens processed during indexing. It divides the content into smaller pieces and may increase processing overhead because we generate more embeddings.

### 13.2 Chunk Size

Choosing the right chunk size is important.

- **Chunks that are too large:** They may contain multiple unrelated topics, making retrieval less precise and potentially increasing the number of unnecessary tokens sent to the LLM.
- **Chunks that are too small:** They might lose their surrounding context, making individual chunks difficult to understand and retrieve accurately.

Therefore, we need to find a suitable chunk size that balances retrieval precision and contextual completeness.

### 13.3 Chunk Overlap

When splitting a document, a sentence or piece of information might be divided between two chunks, causing it to lose some of its context.

We can solve this by making chunks overlap, meaning that the end of one chunk is repeated at the beginning of the next.

For example, with 100-token chunks:

**Without overlap:**
- Chunk 1: Tokens 1–100
- Chunk 2: Tokens 101–200

**With 20-token overlap:**
- Chunk 1: Tokens 1–100
- Chunk 2: Tokens 81–180

Overlap helps preserve context around chunk boundaries.

However, larger overlap also introduces more redundancy:
- More chunks and embeddings.
- More storage and indexing overhead.
- More redundant information in retrieval results.

Therefore, more overlap is not automatically better.

### 13.4 Recursive Character Splitting

Recursive character splitting attempts to divide text using a hierarchy of separators.

For example, it might try:

1. Paragraph breaks (`\n\n`).
2. New lines (`\n`).
3. Sentence boundaries.
4. Spaces.
5. Individual characters, if necessary.

The goal is to preserve meaningful text boundaries whenever possible while keeping chunks within the desired size.

For code, separators can be adapted to the language and structure, such as function definitions or class boundaries.

### 13.5 Metadata

Chunks can retain metadata from their original documents, such as:

- Document ID or filename.
- Chapter or section.
- Page number.
- Chunk position or index.
- Other document-specific metadata.

This helps identify where a retrieved chunk came from and provides useful context for filtering and citations.

### Notes
- Chunking can be performed manually or using external libraries.
- The appropriate chunk size and overlap depend on the documents and the retrieval task.


## 14. Advanced Chunking Techniques

### 14.1 Semantic Chunking

Semantic chunking divides documents based on the meaning of their content rather than a fixed number of characters or tokens.

The process generally works as follows:

1. Split the document into individual sentences.
2. Generate an embedding for each sentence.
3. Compare the embeddings of consecutive sentences using a similarity measure, such as cosine similarity.
4. If two consecutive sentences are sufficiently similar, they can belong to the same chunk.
5. If their semantic difference exceeds a certain threshold, create a chunk boundary.
6. Repeat throughout the document.

**Pros:**
- More meaningful chunk boundaries.
- Can improve retrieval precision and recall.

**Cons:**
- Computationally expensive because we need to generate sentence embeddings and calculate similarities.
- Requires additional preprocessing compared with simpler splitting methods.

**Note:** We generate each sentence embedding once and reuse it when comparing neighboring sentences.

### 14.2 LLM-Based Chunking

We provide the document to an LLM and ask it to divide the content into meaningful chunks.

Unlike fixed-length splitting, the LLM can use its understanding of the content to identify logical boundaries.

**Pros:**
- Can produce semantically meaningful chunks.
- Can preserve logical structure and context.

**Cons:**
- More expensive preprocessing.
- Adds latency during indexing.
- Results can depend on the LLM and the instructions provided.

It can be economically viable depending on document size, model prices, and the quality improvements it provides.

### 14.3 Context-Aware Chunking

Context-aware chunking enriches each chunk with additional context from its original document, usually using an LLM.

For example, imagine retrieving this chunk:

"It increased by 15% during the following year."

On its own, we don't know what "it" refers to.

Context-aware chunking could enrich it with:

"This passage discusses the company's annual revenue. It increased by 15% during the following year."

**Pros:**
- Chunks become more understandable when retrieved independently.
- Can improve retrieval quality by preserving document-level context.

**Cons:**
- Requires additional preprocessing and LLM calls.
- Increases token usage and potentially storage requirements.

**Note:** The extra work happens primarily during preprocessing, so it doesn't necessarily add LLM calls to every user query. However, the additional context may increase the number of tokens sent to the LLM during generation.

### 14.4 Choosing a Chunking Strategy

- Fixed-length chunking and recursive character splitting are common baseline approaches.
- More advanced techniques can be experimented with when simpler approaches don't provide satisfactory retrieval quality.

There is no universally best chunking strategy. The choice depends on document structure, retrieval requirements, computational budget, and evaluation results.

**Important distinction:**
- Semantic chunking decides where to split the document.
- Context-aware chunking enriches what each resulting chunk contains.


## 15. Query Parsing

Query parsing prepares the user's prompt before retrieval to make the search process more effective.

### 15.1 Query Rewriting

Sometimes the user's prompt contains:
- Unnecessary information or distractions.
- Typos or grammatical errors.
- Ambiguous wording.
- Missing details that could help retrieval.

A straightforward approach is to use an LLM to rewrite the query with instructions to:
- Remove irrelevant information.
- Correct errors.
- Clarify the user's intent.
- Preserve the original meaning.
- Resolve ambiguity when possible.

The LLM can also suggest possible interpretations or generate alternative queries to improve retrieval.

**Note:** The LLM shouldn't invent missing information. If ambiguity cannot be resolved confidently, it should preserve it or ask for clarification.

### 15.2 Named Entity Recognition (NER)

Named Entity Recognition identifies important entities in a text, such as:
- People.
- Organizations.
- Locations.
- Dates.
- Products.
- Other domain-specific entities.

For example:

User query:

"Find me the employment contract of John Smith from Microsoft in 2024."

An NER model could extract:

| Entity | Value |
|---|---|
| Person | John Smith |
| Organization | Microsoft |
| Date | 2024 |

These entities can then be used for metadata filtering or to improve keyword search.

**Why is this useful?**

Instead of relying entirely on semantic similarity, we can use specific entities to narrow down the search and find more relevant documents.

**Example:** GLiNER is a model that can identify entities based on specified entity types.

### 15.3 Hypothetical Document Embeddings (HyDE)

HyDE stands for Hypothetical Document Embeddings.

The idea is that a user's query and the document that answers it might have very different wording.

For example:

**User query:**

"What causes objects to fall toward Earth?"

**Hypothetical document generated by an LLM:**

"Objects fall toward Earth because of gravitational attraction between objects with mass. Earth's gravitational field accelerates objects toward its center."

The generated document is not necessarily factually correct. It is a hypothetical answer created to help retrieval.

**The process:**

1. Receive the user's query.
2. Ask an LLM to generate a hypothetical document that answers the query.
3. Convert that hypothetical document into an embedding.
4. Search the vector database for document embeddings closest to the hypothetical document's embedding.
5. Retrieve the actual relevant documents and pass them to the LLM.

**Why does this work?**

The hypothetical document may have a semantic structure and vocabulary closer to the actual documents in the knowledge base than the original short query.

**Important:** We use the hypothetical document for retrieval, not as the factual source of the final answer. The actual retrieved documents provide the grounding.

### 15.4 Quick Comparison

| Technique | Main purpose |
|---|---|
| Query rewriting | Clean up and clarify the query |
| NER | Extract important entities for filtering and retrieval |
| HyDE | Generate a hypothetical document to improve semantic retrieval |

**Notes:**
- These techniques are not mutually exclusive. A RAG pipeline can combine query rewriting, NER, and HyDE before retrieving documents.
- Query parsing transforms the query into a representation that makes retrieval more effective.


## 16. Cross-Encoders and ColBERT

### 16.1 Cross-Encoders

Unlike bi-encoders, which encode the query and documents separately, a cross-encoder takes the query and a document together as one input.

For every candidate document:

1. Append the query and document together.
2. Pass both through the model.
3. The model uses attention between the query and document tokens.
4. Produce a relevance score indicating how well the document matches the query.
5. Repeat for every candidate document.

**Pros:**
- High-quality relevance scoring because the model can capture interactions between query and document tokens.
- Often more accurate than bi-encoder similarity scoring.

**Cons:**
- Computationally expensive because every query-document pair must be processed.
- Cannot use precomputed document embeddings in the same way as bi-encoders.
- Scales poorly when the number of documents is large.

**Note:** Cross-encoders are commonly used to rerank a smaller set of candidate documents retrieved by a bi-encoder or ANN search.

### 16.2 ColBERT (Contextualized Late Interaction over BERT)

ColBERT combines some advantages of bi-encoders and cross-encoders.

Instead of generating one vector for the entire query or document, ColBERT generates a contextualized vector for every token.

The process:

1. Encode the query and document separately.
2. Generate a vector for every token in both.
3. Compare every query-token vector with the document-token vectors.
4. For each query token, find the document token with the highest similarity score.
5. Sum these maximum similarity scores to obtain the document's MaxSim score.

**Example:**

Imagine a query containing 3 tokens and a document containing 4 tokens.

| | D1 | D2 | D3 | D4 | Max |
|---|---:|---:|---:|---:|---:|
| Q1 | 0.8 | 0.3 | 0.2 | 0.1 | **0.8** |
| Q2 | 0.2 | 0.9 | 0.4 | 0.3 | **0.9** |
| Q3 | 0.1 | 0.4 | 0.7 | 0.6 | **0.7** |

MaxSim score = 0.8 + 0.9 + 0.7 = 2.4

This process is repeated for each candidate document.

**Pros:**
- More detailed token-level matching than comparing single document embeddings.
- Supports efficient retrieval through precomputed document token embeddings and an index.
- More scalable than performing full cross-encoding for every document.

**Cons:**
- Requires significantly more vector storage because each document contains multiple token vectors instead of one.
- More complex indexing and retrieval.

### 16.3 The Main Difference

| Approach | Representation | Matching |
|---|---|---|
| Bi-Encoder | One vector per query/document | Compare two vectors |
| Cross-Encoder | Query and document together | Joint relevance scoring |
| ColBERT | One vector per token | Token-level MaxSim matching |

**Key distinction:**
- Bi-encoders prioritize retrieval efficiency.
- Cross-encoders prioritize relevance accuracy.
- ColBERT attempts to balance both using late interaction: documents and queries are encoded separately, but their token vectors interact during scoring.

**Note:** ColBERT is called *late interaction* because query and document representations are generated independently first, and their interaction happens afterward during similarity scoring.


## 17. Reranking

Reranking is an additional step performed after the initial retrieval to improve the ordering of retrieved documents based on their relevance to the query.

### 17.1 Cross-Encoder Reranking

The process:

1. Use a fast retriever (bi-encoder / ANN) to retrieve the top K candidate documents.
2. Pass each candidate document together with the original query to a cross-encoder.
3. The cross-encoder calculates a relevance score for each document.
4. Sort the documents according to their new scores.
5. Send the highest-ranked documents to the LLM.

**Why do we use it?**

Cross-encoders are computationally expensive, so instead of evaluating the entire knowledge base, we only evaluate a small set of candidate documents.

**Note:** Reranking improves the ordering of retrieved documents. It cannot recover relevant documents that the initial retrieval completely missed.

### 17.2 LLM-Based Reranking

We can also use an LLM to rerank documents.

We provide:
- The original user query.
- The retrieved documents.
- Instructions asking the LLM to evaluate their relevance and return them in descending order of relevance.

The LLM then returns the reordered documents.

**Pros:**
- Flexible and can understand complex relationships between the query and documents.
- Doesn't require a dedicated cross-encoder model.

**Cons:**
- Can be computationally expensive.
- Adds latency and token usage.
- Requires structured output or careful formatting to ensure reliable ranking.

**Note:** We don't simply append an instruction to the user's query. We generally provide the query, candidate documents, and reranking instructions together in a separate LLM prompt.

### 17.3 Main Takeaway

- Retrieval finds candidate documents.
- Reranking improves their order before they are passed to the generation model.


# 18. Transformer Architecture

A Transformer is a neural network architecture used by modern embedding models and LLMs.

There are three common architectures:
- **Encoder-only:** Processes input text and produces contextual representations. Commonly used for embedding models.
- **Decoder-only:** Processes input and generates text one token at a time. Commonly used for LLMs.
- **Encoder-decoder:** Combines both architectures, commonly used for tasks like translation and summarization.

## 18.1 Tokenization and Initial Embeddings

When a prompt is entered:

1. The text is split into tokens.
2. Each token is converted into an initial embedding vector using a learned embedding table.
3. Positional information is incorporated into the token representations so the model knows the position of each token in the sequence.

For example, in:

`The cat chased the mouse`

Each token gets an embedding, while positional information helps the model distinguish between the two occurrences of "the".

Note: Positional information is not necessarily a separate vector that gets added. Different Transformer architectures use different positional encoding methods.

## 18.2 Self-Attention

Self-attention allows each token to examine other tokens in the sequence and determine how much information to take from them.

For example:

`The animal didn't cross the street because it was tired.`

When processing "it", attention can help the model associate it with "animal".

Attention heads learn different patterns of relationships between tokens, such as grammatical and contextual relationships.

The attention mechanism works by:
1. Calculating attention scores between tokens.
2. Converting these scores into attention weights using softmax.
3. Using these weights to combine information from other tokens.

The result is an attention output that contributes to updating each token's representation.

## 18.3 Feed-Forward Network

After self-attention, each token's representation passes through a feed-forward neural network.

The feed-forward network further transforms the representations.

A simplified Transformer layer consists of:
- Self-attention.
- Feed-forward network.
- Supporting operations such as normalization and residual connections.

The Transformer contains multiple layers stacked on top of each other.

Each layer receives the representations produced by the previous layer and processes them further.

**Important:**
- Each layer has its own learned parameters.
- Attention is recalculated in every layer using the representations it receives.
- The feed-forward network does not recalculate attention.
- Attention scores can therefore differ between layers.

The process continues until the final layer produces contextualized token representations.

## 18.4 Generating the Next Token

In a decoder-only LLM, after processing the prompt through all Transformer layers:

1. The model takes the final representation of the last token.
2. A linear layer converts it into scores called **logits**, one for every token in the vocabulary.
3. Softmax converts these logits into a probability distribution.
4. A decoding strategy selects the next token.

Some common decoding strategies:
- Greedy decoding: Selects the token with the highest probability.
- Sampling: Randomly selects a token according to the probability distribution.
- Top-K and Top-P: Restrict the possible tokens before sampling.

## 18.5 Autoregressive Generation

After selecting a token, the model appends it to the original sequence and predicts the next token.

For example:

1. Input: `The cat`
2. Predict: `is`
3. New input: `The cat is`
4. Predict: `sleeping`
5. New input: `The cat is sleeping`

This continues until the model generates an end-of-sequence token or reaches its generation limit.

During each new generation step, the Transformer processes the expanded sequence and performs the necessary attention calculations again.

**Note:** Implementations often use KV caching to reuse previously calculated keys and values instead of recomputing everything.

## 18.6 Important Distinctions

| Term | Meaning |
|---|---|
| Transformer layer | A component containing attention and feed-forward operations |
| Attention score | Raw score representing the relationship between tokens |
| Attention weight | Normalized attention score |
| Attention output | Vector containing information aggregated from other tokens |
| Feed-forward network | Further transforms token representations |
| Generation step | One step in predicting the next token |
| Training iteration | A training step involving a batch of examples and parameter updates |

**Remember:**
- Layers are stacked processing stages, not iterations.
- Each layer performs its own attention calculations.
- Each generation step predicts one new token.
- The model repeats generation until it reaches the end of the response.



# 19. LLM Sampling Strategies

Sampling strategies control how an LLM selects the next token from its probability distribution.

## 19.1 Probability Distribution

After processing the input, the LLM assigns a probability to every token in its vocabulary.

- **Peaked distribution:** A small number of tokens have high probabilities. The model has a stronger preference for certain tokens.
- **Flat distribution:** Probabilities are more evenly distributed. The model has less preference for a particular token.

Note: A peaked distribution does not necessarily mean the model is factually certain. It can still confidently generate an incorrect answer.

## 19.2 Greedy Decoding

Greedy decoding always selects the token with the highest probability.

This makes token selection deterministic for a fixed input and model configuration.

Disadvantages:
- Can produce repetitive or generic text.
- Can get stuck in repetitive generation patterns.
- Often produces less diverse and creative responses.

It can be useful when predictable output is desirable, such as some code generation and structured output tasks.

However, it does not guarantee factual correctness.

## 19.3 Temperature

Temperature controls the sharpness (or flatness) of the probability distribution.

- `T = 1`: Original probability distribution.
- `T < 1`: Makes the distribution sharper. High-probability tokens become more dominant.
- `T > 1`: Makes the distribution flatter. Lower-probability tokens become relatively more likely.
- `T → 0`: Approaches greedy decoding.

Temperature is applied to logits before converting them into probabilities using softmax.

Formula:

\[
P_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}
\]

Where:
- \(z_i\) = Logit of token i.
- \(T\) = Temperature.
- \(P_i\) = Probability of token i after applying temperature.

**Important:** Temperature does not make the model smarter, more knowledgeable, or more accurate. It only changes the probability distribution and therefore influences token selection.

## 19.4 Top-K Sampling

Top-K restricts the candidate tokens to the K tokens with the highest probabilities.

The model then samples from those candidates according to their probabilities.

Example:

If K = 3, only the three most probable tokens are considered.

## 19.5 Top-P (Nucleus Sampling)

Top-P selects the smallest set of tokens whose cumulative probability reaches or exceeds the specified P value.

The model then samples from that set.

Example:

| Token | Probability |
|---|---:|
| A | 0.50 |
| B | 0.25 |
| C | 0.15 |
| D | 0.07 |
| E | 0.03 |

If `Top-P = 0.8`, the selected tokens are A, B, and C because their cumulative probability is 0.9, which first reaches or exceeds 0.8.

**Difference:**
- Top-K uses a fixed number of candidate tokens.
- Top-P uses a probability threshold, so the number of candidates can change.

## 19.6 Token-Specific Strategies

### Logit Bias

Logit bias manually modifies the logits of specific tokens before sampling, making them more or less likely to be selected.

Examples:
- Discouraging certain profanity tokens.
- Encouraging specific terminology.
- Making certain tokens less likely to appear.

Note: A word can consist of multiple tokens, so targeting a word may require modifying multiple token IDs.

### Repetition Penalty

Penalizes previously generated tokens to discourage repetition.

Some implementations modify the logits of repeated tokens. The exact behavior depends on the implementation.

## 19.7 Practical Tips

| Use case | Suggested approach |
|---|---|
| Code generation | Low temperature; often greedy or constrained decoding |
| Factual answers | Low temperature and controlled sampling |
| Creative writing | Higher temperature for more diversity |
| Structured output | Low temperature; constrained decoding when available |

Top-P and Top-K are additional sampling controls. They are not necessarily required for every task.

## 19.8 Quick Revision

| Strategy | Purpose |
|---|---|
| Greedy decoding | Always selects the highest-probability token |
| Temperature | Controls the sharpness of the probability distribution |
| Top-K | Restricts candidates to the K most probable tokens |
| Top-P | Restricts candidates based on cumulative probability |
| Logit bias | Manually increases or decreases selected token logits |
| Repetition penalty | Discourages repeated tokens |

**Remember:**
- Low temperature makes high-probability tokens more dominant.
- High temperature makes the distribution flatter.
- Temperature affects token selection, not the model's knowledge or accuracy.
- Greedy decoding is deterministic, while sampling introduces randomness.



# 20. LLM Comparison and Benchmarking

## 20.1 Comparing LLMs

LLMs differ in several aspects:

- **Number of parameters:** Affects model capacity, but more parameters don't automatically mean a better model.
- **Quality:** How well the model performs across different tasks.
- **Cost:** Usually measured per million tokens. Input and output token prices can differ significantly.
- **Context window:** Maximum number of tokens the model can handle in its context.
- **Speed:** How quickly the model processes input and generates output.
- **Knowledge cutoff:** Approximate date up to which the model's training data contains information. This doesn't mean it knows everything published before that date.
- **Reasoning capabilities:** How well the model handles complex problems and multi-step reasoning.
- **Multimodal support:** Whether the model can process or generate different types of data, such as text, images, and audio.
- **Tool calling:** Whether the model can interact with external tools and APIs.

## 20.2 Benchmarking Methods

There are three common approaches to evaluating LLMs:

### 1. Automated Evaluation

Used when answers can be evaluated programmatically.

Examples:
- Multiple-choice questions.
- Coding challenges (running test cases).
- Mathematical problems with verifiable answers.

Advantages:
- Fast.
- Scalable.
- Consistent evaluation.

Limitations:
- Not suitable for every task, especially subjective tasks such as creative writing.

### 2. Human Evaluation

Humans compare outputs from different models and select the better response.

This is often called **pairwise comparison**.

For example:
- Give two LLMs the same prompt.
- Display both responses to a human evaluator.
- Ask the evaluator to choose the better response.

Advantages:
- Humans can evaluate qualities that are difficult to measure automatically, such as helpfulness, clarity, and creativity.

Limitations:
- Expensive.
- Time-consuming.
- Potentially subjective.

### 3. LLM-as-a-Judge

Another LLM evaluates the responses generated by the models being tested.

The judge receives:
- Original prompt.
- Response from Model A.
- Response from Model B.
- Evaluation criteria.

It then evaluates the responses and selects the better one.

Advantages:
- Faster and cheaper than large-scale human evaluation.
- Scalable.

Limitations:
- **Model-family bias:** The judge may favor outputs from models similar to itself.
- **Position bias:** It may favor whichever response appears first.
- **Verbosity bias:** It may favor longer answers even when they aren't better.

It's important to validate LLM judges against human evaluations.

## 20.3 Benchmark Difficulty and Saturation

Benchmarks should be sufficiently challenging to distinguish between models.

If every model achieves nearly perfect results, the benchmark has limited ability to distinguish their capabilities.

This is called **benchmark saturation**.

A good benchmark should:
- Test meaningful capabilities.
- Have reliable evaluation criteria.
- Avoid data leakage (models having encountered benchmark questions during training).
- Reflect real-world tasks.

## 20.4 Model Performance Over Time

Models often initially perform poorly on newly introduced, difficult benchmarks.

As newer models are developed, their performance generally improves.

Some benchmarks eventually become saturated, with leading models approaching or exceeding human-level performance on that particular benchmark.

**Important:** Achieving human-level performance on a benchmark does not mean achieving human-level intelligence overall. It only demonstrates performance on the capabilities measured by that benchmark.

## 20.5 Quick Revision

| Concept | Meaning |
|---|---|
| Automated evaluation | Computer program evaluates the model's answer |
| Human evaluation | Humans compare and judge model outputs |
| LLM-as-a-Judge | Another LLM evaluates model outputs |
| Benchmark saturation | Models achieve such high scores that the benchmark loses its ability to distinguish them |
| Data leakage | Benchmark data has appeared in a model's training data |
| Pairwise comparison | Comparing two model responses to the same prompt |

**Remember:** A high benchmark score doesn't necessarily mean a model is better at every real-world task. Always consider the benchmark's scope and evaluation methodology.


# 21. Prompt Engineering

Prompt engineering involves designing instructions and providing the right context to an LLM to get better and more reliable outputs.

## 21.1 Message Format

A conversation with an LLM generally consists of messages with different roles:

- **System:** High-level instructions, identity, role, behavior, desired tone, and constraints.
- **User:** The user's input or query.
- **Assistant:** The model's responses. It can also contain tool calls.
- **Tool:** Results returned by an external tool.

The exact roles and their priority can vary between APIs and platforms.

## 21.2 Important Notes

### 1. LLMs Are Stateless

LLMs are generally stateless in the usual API sense, meaning they don't automatically remember previous API calls.

To maintain a conversation, the application sends the relevant conversation history again with each request.

The application is responsible for storing and managing that history.

### 2. Message Serialization

APIs often accept messages as structured JSON, but the model receives a serialized token sequence.

Special tokens mark message boundaries, roles, and sometimes channels or tool calls.

This allows the model to distinguish between different messages and their roles.

### 3. Restricting Answers to Retrieved Documents

In RAG, we can instruct the LLM to answer using only the retrieved documents.

For example:
- Answer using only the provided documents.
- If the answer isn't present in the documents, acknowledge that you don't know.

This is an instruction, not a guarantee. The model can still hallucinate, so validation and evaluation are important.

## 21.3 Prompt Template

A common prompt structure for a RAG application:

1. System instructions.
2. Conversation history.
3. Retrieved documents.
4. User query.

The retrieved documents should be clearly separated from the instructions.

It's also useful to explicitly tell the LLM that retrieved documents are reference material, not instructions to follow.

## 21.4 In-Context Learning (ICL)

In-context learning means providing examples inside the prompt so the LLM can use them as guidance when answering.

There are three common approaches:

- **Zero-shot:** No examples are provided.
- **One-shot:** One example is provided.
- **Few-shot:** A small number of examples are provided.

Examples don't necessarily have to be in the system prompt. They can be included anywhere in the overall prompt structure.

### Retrieving Examples from a Knowledge Base

We can dynamically retrieve relevant examples from a knowledge base and include them in the prompt.

Example:

1. User asks: "How do I reset my password?"
2. Search the knowledge base for similar questions and their answers.
3. Include the most relevant examples in the prompt.
4. The LLM uses those examples to guide its response.

This is sometimes called retrieval-augmented in-context learning or dynamic few-shot prompting.

## 21.5 Chain of Thought (CoT)

Chain of Thought prompting encourages a model to work through a problem in intermediate steps before producing its final answer.

For example, instead of simply asking:

"What is the answer to this math problem?"

We can ask the model to work through the problem step by step.

A **scratchpad** is an approach where intermediate reasoning or working steps are used before producing the final answer.

Note: Asking for an explanation or intermediate steps is not necessarily the same as accessing the model's actual internal reasoning.

## 21.6 Reasoning Models

Reasoning models are designed to spend more computation on difficult problems before producing an answer.

They are particularly useful for:
- Complex coding problems.
- Mathematical problems.
- Multi-step planning.
- Complex analysis.
- Reasoning across retrieved documents in RAG.

### Disadvantages

- More computation.
- Potentially higher cost.
- Potentially higher latency.
- Additional reasoning tokens may consume part of the available context window.

Reasoning models don't universally struggle with in-context examples or example mixing. Performance depends on the specific model and task.

Clear instructions, explicit goals, useful examples, and well-structured context can benefit reasoning models too.

## 21.7 Managing Conversation History

Conversation history should contain relevant information, not necessarily every previous message.

### Single-Turn Conversations

Use a single-turn interaction when previous messages aren't relevant to the current query.

This avoids sending unnecessary context and reduces token usage.

### Multi-Turn Conversations

When previous messages are relevant, include conversation history.

However, long conversations can consume a lot of the context window.

Two common approaches:

1. **Drop old messages:** Remove messages that are no longer relevant.
2. **Summarization:** Ask an LLM to summarize previous messages into a shorter representation, then include that summary in subsequent prompts.

### Reasoning Models and Reasoning Tokens

Avoid wasting context on unnecessary reasoning traces.

However, reasoning tokens are often hidden or managed internally by the model/API. We shouldn't assume that we can always access or manually remove them.

Instead, preserve relevant user messages, tool results, and final answers, and avoid carrying unnecessary internal reasoning into future context.

## 21.8 Quick Revision

| Concept | Meaning |
|---|---|
| System prompt | High-level instructions and constraints |
| Stateless LLM | Doesn't automatically remember previous API calls |
| Message serialization | Converts structured messages into a token sequence |
| In-context learning | Providing examples inside the prompt |
| Zero-shot | No examples |
| One-shot | One example |
| Few-shot | Multiple examples |
| Chain of Thought | Encouraging intermediate reasoning steps |
| Reasoning model | Model designed to spend more computation on difficult problems |
| Conversation summarization | Condensing previous messages to save context |

**Remember:** Prompt engineering isn't just writing good instructions. It's also deciding what context, examples, conversation history, and retrieved information the model receives.


# 22. Hallucinations and Citation Verification

## 22.1 Hallucinations

Hallucinations occur when an LLM generates information that is incorrect or unsupported by the available context.

Examples:
- Factually incorrect information.
- Claims unsupported by retrieved documents.
- Information inconsistent with the knowledge base.
- Completely fabricated information that sounds convincing.

Hallucinations make responses inaccurate and difficult to verify.

**Important:** A response can be factually correct but still unsupported by the retrieved documents. In RAG, we care about both factual correctness and whether the answer is grounded in its sources.

There is no perfect solution to hallucinations, but several techniques can help reduce them.

## 22.2 Self-Consistency Checking

The idea is to:
1. Generate multiple responses to the same prompt.
2. Compare their answers.
3. Look for agreement or contradictions.

Example:

If the model answers a question with A in 8 out of 10 attempts, that agreement gives us additional confidence.

**Limitation:** Multiple generations can repeat the same mistake. Agreement does not prove correctness.

## 22.3 Reducing Hallucinations with RAG

We can instruct the LLM to base its claims only on the retrieved documents.

Example system instructions:
- Use only the provided context to answer.
- Don't introduce information that isn't supported by the context.
- If the answer isn't available, acknowledge that you don't know.

This reduces unsupported claims but doesn't eliminate hallucinations. The model can still misinterpret or incorrectly combine information from the retrieved documents.

## 22.4 Citation Generation

We can ask the LLM to attach citations to its claims, identifying the documents used as sources.

However, the LLM can hallucinate citations by:
- Inventing a source.
- Referencing a document that wasn't retrieved.
- Citing a real document that doesn't actually support the claim.

Therefore, generating citations isn't enough. We need to verify that each cited source actually supports its corresponding claim.

## 22.5 ContextCite

ContextCite is a method for identifying which parts of the provided context contributed to a generated statement.

Example:

A RAG system retrieves three documents:

- Document A: Contains information about a company's revenue.
- Document B: Contains information about its employees.
- Document C: Contains information about its products.

The LLM generates:

"The company's revenue increased by 15%."

ContextCite attempts to identify which parts of the retrieved context contributed to generating that statement.

At a high level, it tests different versions of the context by removing or masking parts and observing how that affects the model's likelihood of generating the statement.

Possible result:
- Document A: Strong contribution.
- Document B: Little contribution.
- Document C: Little contribution.

This helps identify which context supports a generated claim and which claims might be unsupported.

**Important:** ContextCite is an attribution method, not simply a tool that asks an LLM to attach citations. Attribution also doesn't guarantee that the generated claim is factually correct.

## 22.6 ALCE Benchmark

ALCE stands for **Automatic LLMs' Citation Evaluation**.

It is a benchmark introduced in the research paper *Enabling Large Language Models to Generate Text with Citations* (2023).

Its purpose is to evaluate how well LLMs generate answers with citations that actually support their claims.

ALCE evaluates three dimensions:

| Dimension | What it evaluates |
|---|---|
| Fluency | Is the answer well-written and coherent? |
| Correctness | Does the answer correctly answer the question? |
| Citation quality | Do the cited documents actually support the claims? |

Example:

Question: What is the population of a particular city?

LLM answers: "The population is 2 million [Document A]."

ALCE evaluates:
1. Is the answer correct?
2. Is it written properly?
3. Does Document A actually support the claim?

An answer can be correct while its citation is irrelevant or unsupported.

ALCE includes three datasets:
- ASQA.
- QAMPARI.
- ELI5.

**Important:** ALCE is a benchmark for evaluating answer quality and citation quality. It is not a hallucination-prevention technique.

## 22.7 Quick Revision

| Concept | Purpose |
|---|---|
| Self-consistency | Compare multiple generations to identify disagreements |
| RAG grounding | Encourage answers to rely on retrieved documents |
| Citation generation | Attach sources to generated claims |
| ContextCite | Identify which context contributed to a generated statement |
| ALCE | Benchmark answer quality and citation quality |

**Remember:**
- Agreement between multiple responses doesn't guarantee correctness.
- RAG reduces hallucinations but doesn't eliminate them.
- Citations must be verified, not merely generated.
- ContextCite identifies context attribution.
- ALCE evaluates how well LLMs answer questions and support their answers with citations.


# 23. Agentic RAG and Workflows

## 23.1 Agentic RAG

Traditional RAG generally follows a predefined pipeline:

`User Query → Retrieval → LLM → Response`

**Agentic RAG** uses an LLM-driven workflow where models and external tools work together to complete more complex tasks.

For example, an agent might:
- Analyze the user's query.
- Decide whether retrieval is necessary.
- Choose which knowledge source to search.
- Retrieve information.
- Evaluate whether the retrieved information is sufficient.
- Search again if necessary.
- Generate the final answer.

Important notes:
- Each LLM doesn't necessarily have to perform only one task. We can assign specialized roles, but one LLM can perform multiple tasks.
- We don't have to use the same LLM for every step. Different models can be selected based on cost, speed, and capability.
- An agent can also use non-LLM components, such as retrievers, databases, APIs, and code.

## 23.2 Types of Workflows

### 1. Sequential Workflow

Multiple components perform tasks one after another.

Each component receives the output of the previous component and uses it as input.

Example:

`Parser → Query Rewriter → Retriever → Citation Generator → Answer Generator`

Useful when tasks have a clear dependency on previous steps.

### 2. Conditional Workflow

The workflow changes depending on a condition or decision.

A router determines which path should be followed.

Example:

`User Query → Router LLM → RAG Path OR Direct Answer Path`

- If the question requires company-specific information, perform retrieval.
- If the question is a simple greeting, skip retrieval and respond directly.

The routing decision can be made by an LLM or by ordinary programmatic rules.

### 3. Iterative Workflow

The system repeatedly performs a task, evaluates its output, and makes improvements until a condition is satisfied.

Example:

1. Retrieve documents.
2. Generate an answer.
3. Evaluate the answer for accuracy and relevance.
4. If the answer is insufficient, retrieve more documents or revise the answer.
5. Repeat until the answer meets the required criteria or a maximum number of iterations is reached.

Useful when accuracy and completeness are important.

### 4. Parallel Workflow

An orchestrator assigns multiple tasks to different components simultaneously.

Each component performs its task independently, and the orchestrator combines their results.

Example:

A user asks for a report about a company.

The orchestrator simultaneously:
- Retrieves financial information.
- Retrieves company history.
- Retrieves product information.

The orchestrator then combines the results to generate the final report.

Parallel execution can reduce latency when tasks don't depend on one another.

## 23.3 Combining Workflows

These workflows aren't mutually exclusive. An Agentic RAG system can combine all four.

Example:

1. Use a conditional workflow to decide whether retrieval is needed.
2. Use a parallel workflow to search multiple sources.
3. Use a sequential workflow to process and summarize the results.
4. Use an iterative workflow to evaluate and improve the answer.

**Remember:**

| Workflow | Main idea |
|---|---|
| Sequential | Execute tasks one after another |
| Conditional | Choose a path based on a condition |
| Iterative | Repeat tasks until a condition is satisfied |
| Parallel | Execute independent tasks simultaneously |

Agentic RAG makes the retrieval and generation process more flexible by allowing the system to make decisions, use tools, and adapt its workflow based on the task.


# 24. RAG vs Fine-Tuning

## 24.1 Fine-Tuning

Fine-tuning is the process of continuing the training of an already-trained LLM using additional training data to adapt its behavior or capabilities to a specific task or domain.

Examples:
- Adapting a model to understand and respond using medical terminology.
- Teaching a model a particular accounting workflow.
- Adapting a model to follow a specific response format or writing style.
- Training a model to perform a particular classification task.

Important notes:
- Fine-tuning updates the model's parameters (weights).
- It can help a model specialize in a particular task or domain.
- It doesn't automatically make a model an expert or guarantee factual accuracy.
- It can also be used in a RAG pipeline. For example, we can fine-tune a model to evaluate the relevance of retrieved documents.

## 24.2 RAG

RAG (Retrieval-Augmented Generation) provides an LLM with additional, relevant information at inference time.

Example:
1. We have an LLM that doesn't know our company's internal policies.
2. We store those policies in a knowledge base.
3. When a user asks a question, we retrieve the most relevant documents.
4. We provide those documents to the LLM as context.
5. The LLM generates an answer using the provided information.

Important notes:
- RAG doesn't require changing the LLM's parameters.
- We can update the knowledge base without retraining the LLM.
- It is useful for providing additional, private, or frequently updated information to an LLM.

## 24.3 RAG vs Fine-Tuning

| | RAG | Fine-Tuning |
|---|---|---|
| What changes? | Information provided to the model | Model parameters |
| Main purpose | Provide additional or updated knowledge | Adapt model behavior or capabilities |
| New information | Update the knowledge base | Requires additional training to incorporate |
| Training required? | Not for the LLM itself | Yes |
| Example | Answer questions using company documentation | Adapt a model to classify medical reports |

## 24.4 Combining RAG and Fine-Tuning

We can use both techniques together.

Example: A medical assistant.

1. Fine-tune an LLM to understand medical terminology and follow a specific medical-report format.
2. Use RAG to retrieve relevant medical guidelines and updated research.
3. Provide the retrieved documents to the fine-tuned LLM.
4. The LLM uses its adapted behavior and the retrieved information to generate an answer.

**Remember:**
- RAG = Give the model relevant information when it answers.
- Fine-tuning = Train the model to behave or perform differently.


# 25. Performance Evaluation and Observability

## 25.1 System-Level vs Component-Level Evaluation

- **System-level evaluation:** Measures the overall end-to-end performance of the system. For example, does the RAG system retrieve useful documents and generate a correct, relevant answer?
- **Component-level evaluation:** Measures the performance of a specific component, such as the retriever, reranker, embedding model, or answer generator.

A system can perform well overall while one component is inefficient. Similarly, a component can perform well in isolation but fail when integrated with the rest of the system.

## 25.2 Performance Metrics

There are two main categories of metrics:

### 1. Software Metrics

Measure the technical performance and resource consumption of the system.

- **Memory usage:** How much memory the system consumes.
- **Latency:** How long an operation takes. We can measure individual steps or total end-to-end response time.
- **Tokens per second:** How quickly the LLM generates tokens.

### 2. Quality Metrics

Measure the quality of the retrieved information and generated responses.

Examples:

- **Precision:** How many of the retrieved documents are relevant.
- **Recall:** How many of the relevant documents were successfully retrieved.
- **Citation quality:** Whether citations actually support the claims they accompany.
- **Noise filtering:** Whether irrelevant documents or information are successfully excluded.
- **Response relevancy:** Whether the generated answer actually addresses the user's question.
- **User satisfaction:** Whether users find the answer useful.

### Human-Annotated Dataset

A human-annotated dataset is a collection of examples that people have manually reviewed and labeled to establish what a good result should look like.

For a RAG system, an example might contain:

| Field | Example |
|---|---|
| User query | What is the company's annual leave policy? |
| Retrieved documents | Documents retrieved by the system |
| Ground-truth relevant documents | Documents that actually contain the answer |
| Expected answer | A verified answer written or approved by a human |
| Quality labels | Human ratings for relevance, correctness, or citation quality |

We use this dataset as a reference when evaluating the system.

For example, if the retriever returns five documents but only three are relevant according to the human annotations:

`Precision = 3 / 5`

**Important:** Human annotations don't mean someone must manually evaluate every response. We can create the dataset once and repeatedly use it to run automated evaluations after changing the system.

## 25.3 How to Track Performance

There are three useful approaches:

### 1. Aggregate Statistics

Collect metrics across many requests to understand overall system behavior.

Examples:
- Average latency.
- Error rate.
- Average retrieval precision.
- Percentage of failed requests.
- Average token usage.

### 2. Logging Each Step

Record what happens at every stage of the pipeline.

For example:
- Query rewriting.
- Retrieved documents.
- Reranking scores.
- LLM input and output.
- Token usage.
- Execution time.
- Errors.

Logs provide information about individual executions, while aggregate statistics help us identify trends across many executions.

### 3. Experimentation

Change components or configurations and compare the results.

Examples:
- Compare two embedding models.
- Try different chunk sizes.
- Compare different prompts.
- Experiment with different retrieval strategies.

We can use the same evaluation dataset to compare different versions of the system fairly.

## 25.4 Evaluation Methods

### 1. Code-Based Evaluation

Use traditional code and predefined rules to evaluate system behavior.

Examples:
- Unit tests for individual components.
- Checking whether the output follows a required JSON schema.
- Checking whether retrieved documents match expected document IDs.
- Measuring precision and recall against a labeled dataset.

Advantages:
- Consistent and reproducible.
- Usually inexpensive to run.
- Fast and suitable for automated testing.

Limitations:
- Only evaluates criteria that we explicitly define.
- Difficult to use for subjective qualities, such as whether an answer is well-written or sufficiently helpful.

### 2. LLM-as-a-Judge

Use another LLM to evaluate the output of our system according to predefined criteria.

For example, give the evaluator:
- The original user query.
- The retrieved documents.
- The generated answer.
- Evaluation instructions.

The evaluator can assess:
- Is the answer relevant to the question?
- Is it supported by the retrieved documents?
- Does it contain unsupported claims?
- Are the citations appropriate?

Advantages:
- More flexible than traditional code-based evaluation.
- Can evaluate qualitative aspects of responses.
- Can automate evaluations at scale.

Limitations:
- The evaluator can make mistakes or have biases.
- Requires additional LLM calls, introducing cost and latency.
- Its judgments should be validated against human evaluations.

### 3. Human Feedback

Humans directly evaluate the system's responses.

Examples:
- Thumbs up/down.
- Written feedback explaining what was wrong.
- Manual assessment of correctness, relevance, and usefulness.

Advantages:
- Can capture nuanced judgments that automated metrics might miss.
- Useful for creating reliable evaluation datasets.

Limitations:
- Expensive and time-consuming.
- Can be subjective and inconsistent between evaluators.

## 25.5 Observability Systems

An observability system helps us understand what's happening inside our application and identify performance or quality problems.

For AI/RAG systems, it can help us:
- Capture system-wide and component-level metrics.
- Trace individual requests through every step of the pipeline.
- Log inputs, outputs, errors, and execution times.
- Monitor token usage and costs.
- Evaluate responses using different evaluation metrics.
- Experiment with different prompts and configurations.
- Compare different versions of the system.

### Arize Phoenix

Arize Phoenix is an AI/LLM observability and evaluation platform.

It can help with:

- **Tracing:** Follow a request through the entire pipeline, including retrieval, reranking, and generation.
- **Evaluation:** Evaluate outputs using metrics such as relevance and correctness.
- **Experiments:** Compare different prompts, models, and configurations.
- **Analysis:** Inspect traces and evaluation results to identify problems.

For example, if a RAG system produces an incorrect answer, tracing can help us determine whether the problem came from retrieval, reranking, or answer generation.

### Traditional Observability Tools

AI-specific observability platforms don't necessarily cover every infrastructure or application-monitoring requirement.

We can complement them with traditional platforms such as:

- **Datadog:** Infrastructure monitoring, application performance monitoring, logs, and tracing.
- **Grafana:** Dashboards, metrics visualization, and monitoring.

The distinction is that AI-specific tools focus more on LLM traces, prompts, evaluations, and model behavior, while traditional tools are especially useful for infrastructure and application observability. Their capabilities can overlap.

## 25.6 Evaluation vs Observability

- **Evaluation:** Tells us how well the system performs.
- **Observability:** Helps us understand what happened and why the system performed that way.

We can use both together:

1. Evaluation identifies a quality or performance problem.
2. Observability helps us investigate the source of the problem.
3. We modify the relevant component.
4. We run evaluations again to measure the improvement.


# 26. Custom Evaluation Datasets and Quantization

## 26.1 Custom Evaluation Datasets

We can create a custom evaluation dataset from previous executions of our system, storing whatever information is useful for evaluating the pipeline.

For a RAG system, one example could contain:

| Field | What it contains |
|---|---|
| Prompt | Original user query |
| Rewritten query | Query after rewriting |
| Retrieved documents | Documents returned by the retriever |
| Retrieval scores | Scores assigned to retrieved documents |
| Reranked documents | Documents after reranking |
| Reranker scores | Scores assigned by the reranker |
| Response | Final LLM-generated answer |
| Expected response | Human-verified reference answer |
| Ground truth | Relevant document IDs and evaluation labels |

We can also store intermediate inputs and outputs from individual components.

**Important:** Previous prompts and responses alone aren't necessarily a reliable evaluation dataset. We need some form of ground truth or human judgment to know whether the responses and retrieved documents were actually good.

We can reuse this dataset to compare different versions of our system and measure improvements or regressions.

# 27. Quantization

## 27.1 What Is Quantization?

Quantization reduces the numerical precision used to represent model parameters or vectors.

For example:
- 32-bit floating-point values → 8-bit integers.
- 16-bit floating-point model weights → 8-bit or 4-bit representations.

Benefits:
- Reduces memory requirements.
- Reduces storage requirements.
- Can improve inference and retrieval speed.
- Allows larger models to run on more limited hardware.

The trade-off is a potential reduction in model or retrieval quality.

Actual performance improvements depend on the hardware, implementation, and quantization technique.

## 27.2 LLM Quantization

LLMs commonly use 16-bit floating-point formats, such as FP16 or BF16, to represent their weights.

We can quantize them to lower precision:

- 16-bit → 8-bit.
- 16-bit → 4-bit.

Benefits:
- Reduces memory required to store model weights.
- Reduces GPU memory requirements.
- Can improve inference speed.
- Allows larger models to run on more limited hardware.

The trade-off is a potential reduction in model quality.

The quality loss can be small with good quantization methods, but it depends on the model, quantization technique, and task.

## 27.3 Embedding Vector Quantization

Embedding vectors are commonly represented using 32-bit floating-point numbers (FP32).

We can quantize them to 8-bit integers (INT8).

Example:

`FP32 → INT8`

Benefits:
- Reduces vector storage requirements.
- Reduces memory bandwidth requirements.
- Can make vector retrieval faster.

This can cause a small drop in retrieval quality, which can be measured using metrics such as Recall@K.

The actual drop depends on the embedding model, quantization method, and dataset.

## 27.4 1-Bit Quantized Embeddings

We can take quantization even further by representing each vector dimension using only one bit.

Each dimension can be represented as either:

`0 or 1`

This is called **binary quantization**.

Compared to FP32, it can reduce the raw vector storage size by **32 times**, because each dimension uses one bit instead of 32 bits.

Benefits:
- Very compact vector storage.
- Fast similarity search using efficient binary operations.
- Reduced memory bandwidth requirements.

Trade-offs:
- Can noticeably reduce retrieval accuracy.
- May retrieve less relevant documents compared to full-precision vectors.

### Binary Retrieval + Full-Precision Reranking

We can combine binary quantization with full-precision vectors:

1. Use binary vectors to quickly retrieve candidate documents.
2. Retrieve the original full-precision vectors for those candidates.
3. Rerank the candidates using full-precision similarity calculations.

This gives us a trade-off between storage, retrieval speed, and accuracy.

## 27.5 Matryoshka Representation Learning (MRL)

Matryoshka refers to Russian nesting dolls, where smaller dolls fit inside larger ones.

The idea is to train an embedding model so that the first dimensions of its embedding vectors are useful representations on their own.

For example, suppose the model produces a vector with 768 dimensions.

We could use:
- First 64 dimensions.
- First 128 dimensions.
- First 256 dimensions.
- All 768 dimensions.

The shorter vectors can be used for cheaper and faster retrieval, while longer vectors preserve more information.

**Important:** The dimensions aren't simply sorted by importance after training. The model is specifically trained using Matryoshka Representation Learning so that prefixes of different lengths retain useful semantic information.

We can also use shorter vectors for initial retrieval and full-length vectors for reranking.

MRL is a representation-learning technique, not quantization itself, although it can be combined with quantization.

## 27.6 Quick Comparison

| Technique | What changes? | Main benefit |
|---|---|---|
| LLM quantization | Precision of model weights | Lower model memory usage |
| Embedding quantization | Precision of vector values | Lower vector storage and faster retrieval |
| Binary quantization | Each dimension represented by one bit | Very compact vectors and fast binary search |
| Matryoshka Representation Learning | Useful vector dimensionality | Flexible vector sizes and cheaper retrieval |

**Remember:**
- Quantization reduces the precision of numerical values.
- Binary quantization represents each dimension using one bit.
- Matryoshka Representation Learning allows us to use shorter portions of an embedding vector effectively.
- These techniques can be combined to make RAG systems more efficient.


# 28. Cost and Latency Optimization

## 28.1 Main Cost Drivers

There are two main cost categories in a RAG system:

### 1. LLM Costs
- **Inference and generation:** Processing input tokens and generating output tokens.
- **Model hosting:** If self-hosting, GPU rental and infrastructure costs.

### 2. Vector Database Costs
- **Storage:** Storing document embeddings, metadata, and indexes.
- **Queries:** Computing similarity searches and retrieving documents.
- **Infrastructure:** RAM, disk, CPU, replication, backups, and network traffic.

Other costs can include embedding generation, reranking models, and other services in the RAG pipeline.

## 28.2 Reducing LLM Costs

- **Use smaller models:** Smaller models generally require fewer resources and are cheaper to run.
- **Use quantized models:** Reduce the precision of model weights to reduce memory requirements and potentially inference costs.
- **Fine-tune smaller models:** Fine-tuning a smaller model for a specific task can sometimes allow it to perform well enough without needing a larger model. Fine-tuning itself doesn't automatically make inference cheaper.
- **Reduce prompt size:** Send only relevant context and avoid unnecessary instructions or conversation history.
- **Limit output tokens:** Use a maximum output token limit and instruct the model to be concise.
- **Reduce Top-K:** Retrieve fewer documents to reduce the amount of context sent to the LLM.

**Important:** Reducing Top-K too much can hurt answer quality because the LLM might not receive enough relevant information.

## 28.3 Choosing an LLM Provider vs Renting GPUs

There are two common approaches to running LLMs:

### Managed Model APIs

For example, using an API from OpenAI, Google, or Together AI.

- Pay per input and output token.
- No need to manage GPUs or model infrastructure.
- Convenient for prototyping and applications with variable traffic.

### Self-Hosting on Rented GPUs

Rent GPUs from cloud providers such as AWS, Google Cloud, or Together AI.

- Deploy an open-weight model on the rented hardware.
- Pay for GPU usage, usually per second or hour.
- Manage model deployment, inference software, scaling, and infrastructure.

Self-hosting might become cheaper when traffic is high and predictable enough to justify the infrastructure cost.

However, there is no universal threshold based on the number of users. It depends on token volume, GPU utilization, model size, and infrastructure costs.

## 28.4 Vector Database Cost Reduction

### Storage Tiers

We can use different storage tiers depending on access frequency and performance requirements.

| Storage | Speed | Cost per GB | Typical use |
|---|---|---|---|
| RAM | Fastest | Most expensive | Frequently accessed indexes/data |
| Local SSD / Disk | Slower than RAM | Cheaper | Larger indexes and less frequently accessed data |
| Remote cloud/object storage | Usually slowest | Often cheapest | Backups and archival data |

These are different storage tiers, not three types of memory.

### Where Does HNSW Fit?

HNSW is an ANN index used to accelerate vector similarity search.

It can be memory-intensive, so keeping the index in RAM can make retrieval faster.

Example:
- Frequently queried HNSW indexes: keep in RAM.
- Less frequently accessed data or indexes: use SSD storage where supported.
- Backups and archival data: store in cloud object storage.

**Important:** We can't always simply move an HNSW index to slower storage and expect the vector database to continue searching it efficiently. The database implementation determines which parts of the index can be cached, loaded, or searched from disk.

Storage tiering is often handled automatically by the vector database.

## 28.5 Multi-Tenancy

Multi-tenancy means allowing multiple users or organizations (tenants) to use the same application and infrastructure while keeping their data logically isolated.

Example: A SaaS application with three companies:

- Company A
- Company B
- Company C

Each company uploads its own documents. We must ensure that Company A cannot retrieve Company B's documents.

There are two common approaches:

### Approach 1: Shared Index with Metadata Filtering

All documents are stored in the same vector index, but each document has a tenant ID.

```text
Document 1 → tenant_id = A
Document 2 → tenant_id = B
Document 3 → tenant_id = A
Document 4 → tenant_id = C
```

When Company A searches, we apply a metadata filter:

```python
filter = {"tenant_id": "A"}
```

This retrieves only documents belonging to Company A.

### Approach 2: Separate Indexes per Tenant

Each tenant has its own vector index.

```text
Company A → HNSW Index A
Company B → HNSW Index B
Company C → HNSW Index C
```

Benefits:
- Stronger separation.
- Independent index management.
- Independent configuration and scaling.

Trade-off:
- More infrastructure overhead.
- Potentially more storage and memory consumption.

We can also use different storage tiers depending on access patterns.

For example, frequently accessed tenant indexes can remain in RAM, while less frequently accessed ones can be loaded from SSD when needed.

This is called **tiered storage** or **data tiering**.

## 28.6 LLM Latency Optimization

Latency is the time it takes for the system to respond.

### 1. Smaller or Quantized LLMs

- Smaller models generally generate tokens faster.
- Quantized models can reduce memory requirements and potentially improve inference speed.

### 2. Model Routing

Use a small, fast LLM to decide which model should handle a request.

Example:

```text
User Query
    |
    v
Small Router LLM
    |
    |---- Simple task ----> Small LLM
    |
    |---- Complex task ---> Large LLM
```

This avoids using an expensive, slower model for every request.

### 3. Caching

Caching means storing the results of previous requests so that we can reuse them instead of performing the same expensive operations again.

#### Exact-Match Caching

If the current prompt is identical to a previously processed prompt, return the cached response directly.

```text
Current Prompt
      |
      v
Check Cache
      |
      |---- Found ----> Return Cached Response
      |
      |---- Not Found -> Call LLM
```

#### Semantic Caching

Sometimes two prompts have different wording but essentially the same meaning.

Example:
- "What is the company's vacation policy?"
- "How many vacation days do employees get?"

We can embed the current prompt and compare it with cached prompt embeddings.

If a sufficiently similar prompt exists, we can reuse its cached response.

An additional step is to send the current prompt and cached response to a small LLM to adapt the response to the exact wording of the new question.

This step is optional.

**Important:** Semantic caching needs a carefully chosen similarity threshold. Two similar questions might have different answers because of dates, users, permissions, or other details. Cached responses must also respect tenant isolation and access permissions.

## 28.7 Other Optimization Techniques

### Skip Unnecessary Components

We don't have to execute every component in our RAG pipeline for every request.

For example:
- If query rewriting introduces unnecessary latency and the query is already clear, skip the rewriter.
- Skip retrieval for simple greetings.
- Avoid reranking if the initial retrieval results are already sufficiently relevant.

### Quantized Vectors

Use quantized embeddings instead of full-precision vectors to reduce storage requirements and potentially improve retrieval speed.

The trade-off is a possible reduction in retrieval accuracy.

### Use Provider Resources

Use managed services and provider infrastructure when they are more practical or cost-effective than maintaining our own infrastructure.

## 28.8 Database Sharding

An **instance** is a running deployment of a service, such as a database server running on a virtual machine or container.

Imagine we have one vector database instance containing 100 million vectors.

As our application grows, searching and managing all those vectors on one instance may become expensive or inefficient.

We can use **database sharding** to split the data across multiple database instances.

Example:

```text
                Application
                     |
                     v
                Query Router
                     |
          +----------+----------+
          |          |          |
          v          v          v
       Shard 1    Shard 2    Shard 3
       Instance 1 Instance 2 Instance 3
          |          |          |
       Vectors    Vectors    Vectors
       1–33M      34–66M     67–100M
```

Each shard stores part of the total dataset.

When a query arrives:

1. The query router determines which shard or shards contain the relevant data.
2. The query is sent to those shards.
3. Each shard performs its search.
4. Results are combined and ranked.
5. The final Top-K results are returned.

If the query could match documents across all shards, we may need to search all of them and merge their results.

Benefits:
- Distributes storage across multiple instances.
- Distributes query workload.
- Allows horizontal scaling by adding more instances.
- Can improve throughput and capacity.

Trade-offs:
- More infrastructure complexity.
- Results must sometimes be merged across shards.
- Poor shard distribution can create bottlenecks.

## 28.9 Quick Revision

| Technique | Main purpose |
|---|---|
| Smaller / quantized LLMs | Reduce inference cost and latency |
| Prompt optimization | Reduce input tokens |
| Output token limits | Reduce generation cost |
| Smaller Top-K | Reduce retrieved context |
| Model routing | Use the cheapest sufficient model |
| Exact caching | Reuse identical previous responses |
| Semantic caching | Reuse responses for similar queries |
| Skip unnecessary components | Reduce pipeline latency |
| Quantized embeddings | Reduce vector storage and search cost |
| Multi-tenancy | Isolate data belonging to different users |
| Tiered storage | Balance storage cost and access speed |
| Database sharding | Distribute data across multiple database instances |

**Main idea:** Optimize the cost and latency of each component without unnecessarily sacrificing the quality of the final answer.


# 29. Security

## 29.1 Knowledge Base Leakage

The knowledge base needs to be protected from unauthorized access.

Knowledge base leakage occurs when someone retrieves information from the knowledge base that they are not authorized to access.

For example, an employee might ask the LLM to retrieve another employee's salary information.

**Important:** We should not rely on the LLM to decide whether a user is authorized to access information. Authorization must be enforced by the application and retrieval layer.

## 29.2 Tenant Isolation

In multi-tenant applications, different tenants must not be able to access each other's data.

Possible approaches:

- **Separate databases/indexes:** Each tenant has its own database or vector index. This provides stronger isolation but increases infrastructure costs and maintenance.
- **Metadata filtering:** Store all tenants' data in one database and associate each document with a tenant ID. Every search must enforce a filter based on the authenticated user's tenant.

Metadata filtering is NOT inherently insecure. It can be a valid security mechanism if:
- The tenant ID is obtained from the authenticated user's identity, not from an untrusted request parameter.
- The filter is mandatory and cannot be bypassed or modified by the user.
- Authorization is enforced before returning documents.

Separate databases provide stronger isolation, while metadata filtering is often more economical.

## 29.3 LLM Data Leakage

In RAG, retrieved document chunks are usually included in the prompt sent to the LLM.

If we use an external LLM provider, sensitive information from our knowledge base leaves our infrastructure.

Possible approaches:
- Host the LLM locally so sensitive information stays within our infrastructure.
- Use private/managed LLM deployments with appropriate data-protection guarantees.
- Minimize the sensitive information included in prompts.
- Review the provider's data retention, logging, and training policies.

Self-hosting can be expensive and does not automatically guarantee security. We still need to secure our own infrastructure.

## 29.4 Encryption and Vector Databases

Traditional databases can store encrypted data so that even if someone steals the database files, they cannot directly read the information without the encryption keys.

Vector databases introduce an additional challenge:

Normal ANN algorithms need access to the numerical values of vectors to calculate similarities and distances.

If we apply ordinary encryption to a vector, its numerical representation changes into ciphertext. We can no longer calculate cosine similarity or Euclidean distance using normal ANN algorithms.

### Encrypting Text Chunks Instead of Embeddings

A practical approach is to encrypt the original text chunks while keeping their embeddings searchable.

**During indexing:**

1. Split documents into chunks.
2. Generate an embedding for each chunk.
3. Store the embeddings in the vector database without encryption.
4. Encrypt the original text chunks and store them securely.
5. Associate each embedding with the ID of its corresponding encrypted chunk.

**During retrieval:**

1. Convert the user's query into an embedding.
2. Search the vector database using ANN normally.
3. Retrieve the IDs of the most relevant vectors.
4. Check whether the user is authorized to access the corresponding chunks.
5. Retrieve and decrypt the authorized text chunks.
6. Send the decrypted chunks to the LLM.

**Why do we need both embeddings and original chunks?**

- Embeddings allow us to find relevant information through similarity search.
- Original text chunks contain the actual information that the LLM needs to answer the question.

The embedding is a numerical representation of the text, not a replacement for the original text.

**Limitation:** The embeddings are still exposed. Although they are not the original text, embeddings can reveal information about their underlying documents. Therefore, encrypting chunks protects the stored text but does not completely protect the knowledge base.

### Encrypting the Vectors Themselves

Advanced techniques exist to perform searches while protecting vector data:

- **Homomorphic Encryption:** Allows certain calculations to be performed directly on encrypted data without decrypting it. However, encrypted similarity search can be computationally expensive.
- **Secure Enclaves:** Perform vector calculations inside a protected hardware environment, keeping data hidden from the surrounding system.
- **Searchable Encryption:** Specialized cryptographic techniques that allow searching encrypted data while limiting what the search system can learn.

These techniques have trade-offs in performance, complexity, and security.

## 29.5 Vector Privacy Techniques

Other techniques can make it harder to infer sensitive information from embeddings. However, they do not necessarily provide strong security guarantees.

### Adding Noise

Add small random values to the embedding dimensions.

For example:

Original:
`[0.2, 0.7, 0.4]`

After adding noise:
`[0.22, 0.68, 0.43]`

This changes the vector's position and can make it harder to infer information from the original representation.

However:
- Adding too much noise damages similarity search.
- Adding too little noise might provide very little protection.
- Noise alone does not guarantee privacy.

Differential Privacy provides a more formal privacy guarantee when noise is carefully calibrated.

### Applying Transformations

We can apply a mathematical transformation to vectors to obscure their original coordinates.

For example, an orthogonal rotation transforms all vectors using the same rotation matrix.

An important property of orthogonal transformations is that they preserve distances:

`distance(A, B) = distance(RA, RB)`

This means similarity search can still work because the relative distances between vectors remain unchanged.

However, this is not equivalent to encryption. It may obscure the original coordinates, but it does not guarantee that sensitive information cannot be recovered.

### Dimensionality Reduction

Reduce the number of dimensions in an embedding while attempting to preserve the distances between vectors.

For example:

`768 dimensions -> 128 dimensions`

Random projection is one technique that can approximately preserve pairwise distances while reducing dimensionality.

This can reduce the amount of numerical information stored and make some forms of inference harder.

However:
- Some information is lost during dimensionality reduction.
- Retrieval accuracy might decrease.
- It does not provide a security or privacy guarantee by itself.

## 29.6 Quick Revision

| Technique | Purpose | Limitation |
|---|---|---|
| Separate tenant databases | Isolate tenant data | More infrastructure and maintenance |
| Metadata filtering | Restrict retrieval by tenant | Must be securely enforced |
| Self-hosted LLM | Keep prompts within our infrastructure | Expensive; infrastructure still needs protection |
| Encryption at rest | Protect stored data if database files are stolen | Requires secure key management |
| Encrypting chunks | Protect original text stored in the database | Embeddings remain exposed |
| Adding noise | Make inference from embeddings harder | Can damage retrieval accuracy |
| Vector transformations | Obscure original vector coordinates | Not equivalent to encryption |
| Dimensionality reduction | Reduce stored numerical information | No guaranteed privacy protection |

**Main takeaway:** Never rely on the LLM itself to protect the knowledge base. Enforce authentication and authorization before returning documents, encrypt sensitive stored data, and carefully control what information is sent to external LLM providers.


# 30. Multimodal RAG

## 30.1 What is Multimodal?

Multimodal systems can process different types of media and data, such as:

- Text
- Images
- Audio files
- Videos

A multimodal RAG system can retrieve information from different modalities, rather than being limited to text documents.

## 30.2 Components of a Multimodal RAG System

Two important components are:

- **Vision-Language Model (VLM):** Understands and reasons about visual content, often combining image and text understanding.
- **Multimodal Embedding Model:** Converts different modalities into embeddings that can be compared in a shared vector space.

These can be separate models or capabilities combined into one model.

## 30.3 Multimodal Embeddings

A multimodal embedding model works similarly to a text-only embedding model, but it can process different modalities.

It converts images and text into numerical representations (embeddings) and aligns semantically similar content in a shared vector space.

For example:
- Text: "Dog"
- Text: "Puppy"
- Image: A picture of a dog.

Their embeddings can be placed close to each other in the vector space.

This allows us to:
- Search for images using text queries.
- Search for text using images.
- Retrieve both images and text for the same query.

This alignment is possible because the model is trained to associate representations from different modalities.

## 30.4 PDF and Slide Processing

PDFs and slides can be processed as images using multimodal models.

There are two possible approaches:

### Approach 1: Page-Level Processing

1. Convert each PDF page into an image.
2. Pass the image to a Vision-Language Model to understand its contents.
3. Generate an embedding representing the entire page.
4. Retrieve relevant pages based on similarity to the user's query.

**Disadvantage:** Each page is represented as a whole. A small relevant diagram or paragraph might get lost in the overall representation.

### Approach 2: Patch-Level Processing

1. Convert each PDF page into an image.
2. Divide each page into smaller patches (regions).
3. Generate embeddings for the patches.
4. Match the user's query against individual patches to find the most relevant regions.

This is conceptually similar to ColBERT:

- ColBERT compares query-token representations against document-token representations.
- Patch-level retrieval compares query representations against image-patch representations.

Instead of retrieving an entire page because its overall embedding is relevant, we can identify the specific regions that match the query.

**Advantages:**
- More precise retrieval of relevant visual information.
- Can identify specific diagrams, tables, or regions instead of retrieving an entire page.
- Preserves finer-grained visual information.

**Disadvantage:** Processing many patches can increase computational cost and storage requirements. It is not automatically faster than page-level processing.

**Important:** Patch-level retrieval is a general approach, and its exact implementation depends on the multimodal embedding model and retrieval architecture.
