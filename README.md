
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

Then, we create a vector for each document based on this vocabulary.

These vectors can be gathered into a **sparse term-document matrix**, where:

- Each column represents a document.
- Each row represents a word.
- Each cell represents whether that word exists in that document.

Initially, we can assign:

- `1` if the word exists in the document.
- `0` if it doesn't.

**Problem:** This ignores the frequency of words. A word appearing once gets the same value as a word appearing 20 times.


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
- $\log$ = Logarithm, used to prevent the weights from becoming excessively large.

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

1. **Term-document matrix vs. inverted index:** What we described with rows representing words and columns representing documents is a term-document matrix. An inverted index is a related but different data structure that maps each term to a list of documents containing it (and potentially their positions and frequencies).

2. **TF normalization:** Dividing by the total number of words is one possible TF normalization method. There are other variants, including raw frequency and logarithmically scaled frequency.

3. **IDF formula:** The standard formula is `log(N / DF)`. Inverting the ratio and then taking its logarithm is mathematically equivalent.

4. **Zero IDF:** In the basic formula, a word appearing in every document has an IDF of zero. Some implementations use smoothing to avoid zero values and handle edge cases.

5. **Keyword search isn't necessarily just counting matching words:** TF-IDF is one way to score documents, but modern keyword search engines commonly use **BM25**, which builds on similar ideas and is generally more sophisticated.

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
