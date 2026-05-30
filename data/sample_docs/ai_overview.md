# A Short Overview of Modern AI

Artificial intelligence is the field concerned with building systems that perform
tasks normally requiring human intelligence: understanding language, recognizing
images, planning, and reasoning. The current wave of progress is driven largely by
**machine learning**, where models learn patterns from data rather than following
hand-written rules.

## Neural networks and deep learning

A neural network is a stack of simple mathematical units ("neurons") whose
connection strengths are adjusted during training. "Deep learning" simply refers
to neural networks with many layers. Given enough data and compute, deep networks
learn rich, hierarchical representations — edges and textures in early layers of a
vision model, whole objects in later ones.

## Large language models

A large language model (LLM) is a deep network trained to predict the next token in
a sequence of text. Trained on enormous corpora, LLMs acquire a broad, implicit
knowledge of language and the world. They can summarize, translate, write code, and
answer questions. Their knowledge, however, is **frozen at training time** and
stored only in their weights, which leads to two well-known limitations:

- **Staleness:** the model does not know about events after its training cutoff.
- **Hallucination:** when unsure, a model may produce fluent but incorrect answers.

## Grounding models in external knowledge

These limitations motivate techniques that connect a model to *external*, current,
verifiable information at inference time. Retrieval-Augmented Generation (RAG) is the
most widely used of these techniques: instead of relying solely on what the model
memorized, the system retrieves relevant documents and asks the model to answer
based on them.
