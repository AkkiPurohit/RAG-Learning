from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

text="""
# Artificial Intelligence

Artificial Intelligence (AI) is a branch of computer science that focuses on creating machines that can perform tasks requiring human intelligence.

## 1. Machine Learning

Machine Learning is a subset of Artificial Intelligence. It enables computers to learn from data and make predictions without being explicitly programmed.

### Types of Machine Learning

- **Supervised Learning:** The model learns from labeled data.
- **Unsupervised Learning:** The model finds patterns in unlabeled data.
- **Reinforcement Learning:** The model learns through rewards and penalties.

## 2. Deep Learning

Deep Learning is a subset of Machine Learning that uses artificial neural networks to process complex data.

It is commonly used in:
- Image Recognition
- Speech Recognition
- Natural Language Processing
- Self-driving Cars

## 3. Natural Language Processing

Natural Language Processing (NLP) enables computers to understand, interpret, and generate human language.

Some applications of NLP include:
- Chatbots
- Language Translation
- Text Summarization
- Sentiment Analysis

## 4. Python for AI

Python is one of the most popular programming languages for Artificial Intelligence.

Important Python libraries include:

| Library | Purpose |
|---|---|
| NumPy | Numerical Computing |
| Pandas | Data Manipulation |
| Matplotlib | Data Visualization |
| TensorFlow | Deep Learning |
| PyTorch | Neural Networks |
| LangChain | LLM Applications |

## 5. Retrieval Augmented Generation

Retrieval Augmented Generation (RAG) is a technique that combines information retrieval with Large Language Models.

The basic RAG workflow consists of:

1. Load documents.
2. Split documents into smaller chunks.
3. Convert chunks into embeddings.
4. Store embeddings in a vector database.
5. Retrieve relevant chunks based on user queries.
6. Send retrieved information to the LLM.
7. Generate the final answer.

## 6. Text Splitting in LangChain

Text splitting is an important step in building RAG applications.

RecursiveCharacterTextSplitter is a LangChain text splitter that divides large text into smaller chunks while attempting to preserve paragraphs and sentences.

Two important parameters are:

- **chunk_size:** Maximum target size of each chunk.
- **chunk_overlap:** Number of characters shared between consecutive chunks.

Text splitting improves document retrieval and helps language models process large documents efficiently.
"""

splitter=RecursiveCharacterTextSplitter.from_language(
    language=Language.MARKDOWN,
    chunk_size=600,
    chunk_overlap=0,
)

#performing the split
chunks=splitter.split_text(text)

print(len(chunks))
print(chunks[0])