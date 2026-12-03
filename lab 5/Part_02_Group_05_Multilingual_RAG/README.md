# Lab 05 - Part 2

## Group Members
- Manimelwadu Kaveesha - 10965248
- Watapotha Aloka - 10965211
- Manchanayaka Manchanayaka - 10965247
- SHAHH Gunathilake - 10965227

## Objective
We explored how to retrieve information from English university documents using questions in English, Sinhala, and Tamil.

## Practical Background
we extended our basic RAG system using the NSBM Computing Awards Handbook, Qwen3 embeddings and ChromaDB.

## Implementation
We prepared nine test questions acrooss three languages and compared direct multilingual retrieval, verified English translation and combined retrievl using a Streamlit application.

## Results
- Direct multilingual retrieval: 6/9 successful.
- Verified English translation: 9/9 successful.
- Combined retrieval: 7/9 successful.

We measure Hit@4, which checks whether the correct document page appears among the top four retrieve results. These rsults measure retrieval success, not generated-answer accuracy.

## Challenges & Observation
The local LLM struggled with Sinhala & Tamil translation and answer generation. Verified English translations improved retrieval, although our evaluation covered only nine predefined questions.

## Learning Outcomes
We learned how to compare multilingual retrieval methods, evaluate source relevance and identity limitations in multilingual RAG systems.