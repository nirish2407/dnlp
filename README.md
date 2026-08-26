# DNLP SS26 Final Project

This repository contains our project for the **Deep Learning for Natural Language Processing (DNLP)** course at the University of Göttingen. The project is based on the official course handout, which can be found [here](https://docs.google.com/document/d/1pZiPDbcUVhU9ODeMUI_lXZKQWSsxr7GO/edit).

The project focuses on implementing and improving Transformer-based models for several Natural Language Processing tasks. We work with both **BERT** and **BART** and evaluate them on multiple downstream tasks.

For the BERT-based tasks, we address:
- Sentiment classification (SST)
- Paraphrase detection (QQP)
- Semantic textual similarity (STS)

For the BART-based tasks, we address:
- ETPC paraphrase-type detection
- ETPC paraphrase generation

In addition to the required tasks, we have also implemented and evaluated the two optional **BONUS** tasks specified in the project:

- **minBERT Paraphrase-Type Detection:** We implemented paraphrase-type detection using minBERT, established a baseline, and developed an improvement to enhance its performance. We also compare the performance of minBERT with BART on the ETPC paraphrase-type detection task. :contentReference[oaicite:1]{index=1}

- **Multitask Classification:** We trained a single multitask model jointly on **QQP, SST, and STS**, investigated cross-task interactions and performance trade-offs, and implemented an improvement to enhance the overall multitask performance. We compare the multitask model with models trained individually on each task and analyze how training on one dataset affects performance on the other tasks.

The repository contains our implementations, training and evaluation procedures, experiments, results, and analysis. We compare baseline approaches with our proposed improvements and investigate their effectiveness across the different tasks.

The goal of this project is not only to obtain strong performance, but also to provide a systematic evaluation and analysis of the implemented methods and improvements.

## Setup instructions

* Follow `setup.sh` to properly setup a conda environment and install dependencies.
* There is a detailed description of the code structure in [STRUCTURE.md](./STRUCTURE.md), including a description of which parts you will need to implement.
* You are only allowed to use libraries that are installed by `setup.sh` (Use `setup_gwdg.sh` if you are using the GWDG clusters).
* Libraries that give you other pre-trained models or embeddings are not allowed (e.g., `transformers`).
* Use this template to create your README file of your repository: <https://github.com/gipplab/dnlp_readme_template>

## Project Description

Please refer to the project description for a through explanation of the project and its parts.

### Acknowledgement

The project description, partial implementation, and scripts were adapted from the default final project for the Stanford [CS 224N class](https://web.stanford.edu/class/cs224n/) developed by Gabriel Poesia, John, Hewitt, Amelie Byun, John Cho, and their (large) team (Thank you!)

The BERT implementation part of the project was adapted from the "minbert" assignment developed at Carnegie Mellon University's [CS11-711 Advanced NLP](http://phontron.com/class/anlp2021/index.html),
created by Shuyan Zhou, Zhengbao Jiang, Ritam Dutt, Brendon Boldt, Aditya Veerubhotla, and Graham Neubig  (Thank you!)

Parts of the code are from the [`transformers`](https://github.com/huggingface/transformers) library ([Apache License 2.0](./LICENSE)).

Parts of the scripts and code were altered by [Jan Philip Wahle](https://jpwahle.com/) and [Terry Ruas](https://terryruas.com/).

The project was modified by [Niklas Bauer](https://github.com/ItsNiklas/) and [Tolga Ermis](https://github.com/Tollgaermis/) for the 2026 DNLP course at the University of Göttingen.
