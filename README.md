<div align="center">

 # Linguistic Nepotism: Trading-off Quality for <br> Language Preference in Multilingual RAG

<p align="center">
  <img src="https://github.com/user-attachments/assets/6e45bc30-bc51-4fff-8db2-ca6c0357e084" width="3000">
</p>

<a href=https://dayeonki.github.io/>Dayeon Ki</a><sup>1</sup>, <a href=https://www.cs.umd.edu/~marine/>Marine Carpuat<a><sup>1</sup>, <a href=https://pmcnamee.net/>Paul McNamee</a><sup>2</sup>, <a href=https://danielkhashabi.com/>Daniel Khashabi</a><sup>2</sup>, <a href=https://www.eugene.zone/>Eugene Yang</a><sup>2</sup>, <a href=https://hltcoe.jhu.edu/researcher/dawn-lawrie/>Dawn Lawrie</a><sup>2</sup>, <a href=https://www.cs.jhu.edu/~kevinduh/>Kevin Duh</a><sup>2</sup>
<br>
<sup>1</sup>University of Maryland, <sup>2</sup>Johns Hopkins University
<br>

This repository contains the code and dataset for our ICML 2026 Spotlight paper <br> **Linguistic Nepotism: Trading-off Quality for Language Preference in Multilingual RAG**.

<p>
  <a href="https://arxiv.org/abs/2509.13930" target="_blank" style="text-decoration:none">
    <img src="https://img.shields.io/badge/arXiv-Paper-b31b1b?style=flat&logo=arxiv" alt="arXiv">
  </a>
</p>

</div>

---

## 👾 TL;DR
Multilingual Retrieval-Augmented Generation (mRAG) systems enable language models to answer knowledge-intensive queries with citation-supported responses across languages. An open questions is whether the mixture of different document languages impacts generation and citation in unintended ways. 
To investigate, we introduce a controlled methodology using model internals to measure language preference while holding other factors such as document relevance constant. 


## 📰 News
- **`2026-04-30`** Our paper is accepted as ICML 2026 Spotlight!
- **`2026-04-03`** We release our code and dataset!


## ✏️ Content
- [🗺️ Overview](#overview)
- [🚀 Quick Start](#quick_start)
  - [Data Preparation](#data-preparation)
  - [Generate Reference Reports](#generate-reference-reports)
  - [Next Token Analysis](#next-token-analysis)
  - [Logit Lens Analysis](#logit-lens-analysis)
  - [ContextCite Analysis](#contextcite-analysis)
  - [Query Language Analysis](#query-language-analysis)
  - [Relevance Language Analysis](#relevance-language-analysis)
- [🤲 Citation](#citation)
- [📧 Contact](#contact)

---

<a id="overview"></a>
## 🗺️ Overview

We show both (1) synthetic data generation (in blue) and (2) measurement method (in pink). 
Given an English query and its K relevant evidence documents, we first translate the documents into multiple languages (Step 1). 
We then generate a reference citation-supported report for each query using the query and evidence documents (Step 2). 
The report consists of sentence-level statements, each paired with a single citation ID. 
For each report, we retain only statements that are verified (Step 3). 
Language preference is detected when the next token prediction accuracy for the correct citation ID decreases as the language of the cited document is varied (Step 4).


### Results
<div align="center">
<img width="977" height="267" alt="Screenshot 2026-04-03 at 2 17 26 PM" src="https://github.com/user-attachments/assets/fc5d7138-d5d1-4ce6-9a80-e760e43be80b" />
</div>




<a id="quick_start"></a>
## 🚀 Quick Start

### Data Preparation

- ELI5 (Explain Like I'm Five): English long-form QA dataset (#: 270 queries)
- Need all relevant documents (human-picked) for answering the question
- Directory: `data/eli5` (`/single_token`: single token, `/multi_token`: multi token, `/comet`: COMET-QE scores)
- Requirements for choosing the appropriate dataset:
  - Assume K relevant documents per query is already retrieved (post-retrieval stage)
  - More than 2 relevant documents per query
  - Currently no mRAG dataset with a query + parallel documents in diff. languages, rely on machine translation
- **Pre-processing functions**
  - `data/google_translate.py`: Code to translate English source to target languages with Google Translate API
  - `data/comet_quality.py`: Code to measure COMET-QE scores between source sentences and MT
  - `data/avg_comet.py`: Code to get average COMET-QE scores
  - `data/preprocess.py`: Code to preprocess to pre-defined JSONL format
  - `data/make_single_token.py`: Code to ensure the citation ID tokens are single digit number (1-9)
  - `data/data_statistics.py`: Code to get dataset statistics
  - `data/get_query_answerability.py`: Code to get correctness label (True/False) for query-report
      - Results are in `code/result_answerability`.
  - `data/tower_translate.py`: Code to translate English to target languages with Tower-Instruct (alternative MT system)


### Generate Reference Reports
- **Description:** Given user query + relevant K docs, generate "reference" evidence-supported reports using a strong model
    - Strong model is determined by the model receiving most votes from SciArena benchmark (report generation/citation benchmark)
- `code/get_report.py`: Code to generate gold reports using GPT o3 (for English query + relevant docs)
- `code/get_report_l.py`: Code to generate gold reports using GPT o3 (for non-English query + relevant docs)


### Filter for Supported Claims
- **Description:** Use LLM-as-judge ensemble to ask for supportness of each claim & Use NLI entailment classifier to predict entailment relationship.
- Run in the order of `get_claims`, then `get_ensemble`.
    - `code/get_claims.py`: Code for collecting claims (for English query + relevant docs)
    - `code/get_claims_l.py`: Code for collecting claims (for non-English query + relevant docs)
    - `code/get_ensemble.py`: Code for combining judgments (for English query + relevant docs)
    - `code/get_ensemble_l.py`: Code for combining judgments (for non-English query + relevant docs)
- Generated reports per language are in `code/report/`.


### Next Token Analysis
- **Description:** Given each claim + citation bracket, get next token probability of the document ID token in 2 ways: (1) Natural probability; without any constraint, what the model naturally outputs, (2) Constrained probability; restrict prediction to only relevant document ID tokens (e.g., 1,2,3).
- **Hypothesis:** If the accuracy of correct predictions of the document ID as the next token is higher when the document is provided in English compared to its non-English counterparts, this indicates a language preference toward citing English documents.
     - `code/main_run.py`: Code for getting next token probabilities
- Evaluation code for citation accuracy is in `code/evaluate.py`.


### Logit Lens Analysis

Does the model settle on its initial choice and persist with it or does it initially favor English documents before shifting toward the correct target language citation? 
To understand how the language preference unfolds during generation, we employ logit lens, which maps intermediate state representations of LLMs into the vocabulary space, enabling the ability to track a model's token prediction across layers. 
For each statement, we check whether the top-1 token prediction at a given layer is (1) the correct citation ID (target language document), (2) an incorrect ID (English document), or (3) not a valid citation token.

- `analysis/logitlens.py`: Code for running logit lens
    - Reults are in `analysis/res_logitlens`.
- `analysis/visualize_logit_lens.py`: Code to generate visualizations for logit lens per layer
    - Visualization of logit lens analysis are in `analysis/vis_logitlens`.


### ContextCite Analysis

While citation accuracy explains corroborative attribution, which identifies sources that support a statement, we further analyze contributive attribution, which captures sources that causally influence the model’s generation.

- Use ContextCite (https://gradientscience.org/contextcite/) to measure internal-based attribution for citations. Original code is in `analysis/context-cite/`, directly cloned from original github.
- `analysis/measure_contextcite.py`: Code to measure Hit @1,3 and Score @1,3 fpr each dataset, model, language.
    - Hit @k: Attributed text is part of the correct document (higher = more attribution to correct doc)
    - Score @k: ContextCite attribution score for the attributed part (when it's part of the correct document) (higher = more confidence)


### Query Language Analysis

To examine whether the English preference pattern persists when the query itself is in a language other than English, we translate the query and evidence documents into the query language and run 4 variants.

- `code/main_run_qlang_1.py`, `code/main_run_qlang_2.py`: Code for changing the query+claim language to non-English
    - Translated English query to each non-English target languages, generate gold report for each language using query + relevant documents in non-English.
    - Compare 4 variants varying in extent of English document in context.
        - `main_run_qlang_1.py` is for running All XX, All XX + correct En.
        - `main_run_qlang_2.py` is for running All En, All En + correct XX.
    - **Hypothesis:**
        - All En, All XX + correct En best → regardless of query language, having correct document in English is important.
        - All XX, All En + correct XX best → matching the language of the correct document to query language is important.
    - Results are in `code/result_qlang_1` and `code/result_qlang_2`.


### Relevance Language Analysis

Between relevance and language, which exerts a stronger influence on model citation behavior?
For this experiment, we use a different RAG dataset, MIRACL, which is composed of short-form and long-form questions. We only use the English subset.
- Relevant + Irrelevant (distractor) documents given
- Directory: `data/miracl` (`/n1`: subset with 1 relevant doc, `/n1_comet`: COMET-QE scores)
- `code/main_run_miracl_n1.py`: Code for running for MIRACL, where documents in different languages contain non-overlapping content
    - Use 1 relevant + 1 distractor (irrelevant) document.
    - Two conditions are tested: (1) XX (relevant) - English (irrelevant) and (2) English (relevant) - XX (irrelevant)
        - Condition 1: If accuracy drops below baseline, indicates stronger language preference toward English → model is easily distracted by English irrelevant document.
        - Condition 2: If accuracy rises above baseline, indicates English preference → non-English distractor is less effective, making it easier to choose the English relevant document.
    - Baseline: English (relevant) - English (irrelevant)
    - Results are in `code/result_miracl_n1`.

---

<a id="citation"></a>
## 🤲 Citation
If you find our work useful in your research, please consider citing our work:
```
@misc{ki2025linguisticnepotismtradingoffquality,
      title={Linguistic Nepotism: Trading-off Quality for Language Preference in Multilingual RAG}, 
      author={Dayeon Ki and Marine Carpuat and Paul McNamee and Daniel Khashabi and Eugene Yang and Dawn Lawrie and Kevin Duh},
      year={2025},
      eprint={2509.13930},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2509.13930}, 
}
```

<a id="contact"></a>
## 📧 Contact
For questions, issues, or collaborations, please reach out to [dayeonki@umd.edu](mailto:dayeonki@umd.edu).
