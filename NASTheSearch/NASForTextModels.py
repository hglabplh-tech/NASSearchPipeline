# text_nas_hybrid_asag.py

import os, re, json, math, random, copy
from dataclasses import dataclass, asdict
from collections import Counter
from typing import List, Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from pypdf import PdfReader
from docx import Document
from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import chromadb
import pickle
from pathlib import Path

ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "leaky_relu": nn.LeakyReLU,
    "elu": nn.ELU,
}

WEIGHT_INITS = [
    "xavier_uniform",
    "xavier_normal",
    "kaiming_uniform",
    "kaiming_normal",
    "normal",
]

ARTIFACT_DIR = Path("./nas_artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)
# ============================================================
# 1. Data loading: PDF, CSV, DOCX, TXT
# ============================================================

def read_pdf(path):
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)

def read_docx(path):
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)

def read_csv(path, text_columns=None):
    df = pd.read_csv(path)
    if text_columns is None:
        text_columns = df.select_dtypes(include="object").columns.tolist()
    return "\n".join(df[text_columns].fillna("").astype(str).agg(" ".join, axis=1))

def read_txt(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def load_documents(folder):
    docs = []
    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        if file.endswith(".pdf"):
            text = read_pdf(path)
        elif file.endswith(".docx"):
            text = read_docx(path)
        elif file.endswith(".csv"):
            text = read_csv(path)
        elif file.endswith(".txt"):
            text = read_txt(path)
        else:
            continue

        docs.append({
            "id": file,
            "text": text,
            "source": path
        })
    return docs


# ============================================================
# 2. Vocab generation
# ============================================================

def generate_vocab(texts, vocab_size=30000, min_freq=2):
    counter = Counter()
    for text in texts:
        tokens = re.findall(r"\b\w+\b", text.lower())
        counter.update(tokens)

    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "[MASK]": 4,
    }

    for word, freq in counter.most_common(vocab_size - len(vocab)):
        if freq >= min_freq:
            vocab[word] = len(vocab)

    return vocab

def save_vocab(vocab, path="vocab.json"):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)


# ============================================================
# 3. Configurable tokenizer
# ============================================================

@dataclass
class TokenizerConfig:
    lowercase: bool
    remove_punctuation: bool
    max_length: int
    vocab_size: int
    min_freq: int
    chunk_size: int
    chunk_overlap: int


class ConfigurableTokenizer:
    def __init__(self, vocab, config: TokenizerConfig):
        self.vocab = vocab
        self.config = config

    def normalize(self, text):
        if self.config.lowercase:
            text = text.lower()
        if self.config.remove_punctuation:
            text = re.sub(r"[^\w\s]", " ", text)
        return text

    def tokenize(self, text):
        text = self.normalize(text)
        return re.findall(r"\b\w+\b", text)

    def encode(self, text):
        tokens = self.tokenize(text)[: self.config.max_length]
        ids = [self.vocab.get("[CLS]", 2)]
        ids += [self.vocab.get(t, self.vocab["[UNK]"]) for t in tokens]
        ids += [self.vocab.get("[SEP]", 3)]

        while len(ids) < self.config.max_length:
            ids.append(self.vocab["[PAD]"])

        return ids[: self.config.max_length]

    def chunk(self, text):
        tokens = self.tokenize(text)
        chunks = []
        step = self.config.chunk_size - self.config.chunk_overlap

        for i in range(0, len(tokens), step):
            chunk = tokens[i:i + self.config.chunk_size]
            if chunk:
                chunks.append(" ".join(chunk))

        return chunks


# ============================================================
# 4. Text model search space
# ============================================================

ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "leaky_relu": nn.LeakyReLU,
    "elu": nn.ELU,
}

WEIGHT_INITS = [
    "xavier_uniform",
    "xavier_normal",
    "kaiming_uniform",
    "kaiming_normal",
    "normal",
]

BASE_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
]


@dataclass
class NASConfig:
    base_model: str
    activation: str
    weight_init: str
    learning_rate: float
    dropout: float
    hidden_size: int
    tokenizer: TokenizerConfig


def random_tokenizer_config():
    return TokenizerConfig(
        lowercase=random.choice([True, False]),
        remove_punctuation=random.choice([True, False]),
        max_length=random.choice([128, 256, 384, 512]),
        vocab_size=random.choice([10000, 20000, 30000, 50000]),
        min_freq=random.choice([1, 2, 3, 5]),
        chunk_size=random.choice([128, 256, 384, 512]),
        chunk_overlap=random.choice([16, 32, 64, 96]),
    )


def random_nas_config():
    return NASConfig(
        base_model=random.choice(BASE_MODELS),
        activation=random.choice(list(ACTIVATIONS.keys())),
        weight_init=random.choice(WEIGHT_INITS),
        learning_rate=random.choice([1e-5, 3e-5, 1e-4, 3e-4]),
        dropout=random.choice([0.0, 0.1, 0.2, 0.3]),
        hidden_size=random.choice([128, 256, 512, 768]),
        tokenizer=random_tokenizer_config(),
    )


# ============================================================
# 5. ASAG model and metrics
# ============================================================

def jaccard(a, b):
    A = set(re.findall(r"\b\w+\b", a.lower()))
    B = set(re.findall(r"\b\w+\b", b.lower()))
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


class ASAGScorer:
    def __init__(self, model_name):
        self.embedder = SentenceTransformer(model_name)

    def score(self, question, reference_answer, student_answer, context=""):
        texts = [reference_answer, student_answer, context or question]
        emb = self.embedder.encode(texts, normalize_embeddings=True)

        sent_sim = float(cosine_similarity([emb[0]], [emb[1]])[0][0])
        context_sim = float(cosine_similarity([emb[1]], [emb[2]])[0][0])
        jac = jaccard(reference_answer, student_answer)

        final = 0.45 * sent_sim + 0.30 * context_sim + 0.25 * jac

        return {
            "jaccard": jac,
            "sentence_similarity": sent_sim,
            "context_similarity": context_sim,
            "final_score": final,
        }


# ============================================================
# 6. ChromaDB indexing and BERT search
# ============================================================

class ChromaVectorIndex:
    def __init__(self, collection_name, model_name):
        self.client = chromadb.PersistentClient(path="./chroma_store")
        self.collection = self.client.get_or_create_collection(collection_name)
        self.embedder = SentenceTransformer(model_name)

    def add_documents(self, chunks):
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.encode(texts, normalize_embeddings=True).tolist()

        self.collection.add(
            ids=[c["id"] for c in chunks],
            documents=texts,
            metadatas=[c["meta"] for c in chunks],
            embeddings=embeddings,
        )

    def search(self, query, top_k=5):
        q_emb = self.embedder.encode([query], normalize_embeddings=True).tolist()[0]
        return self.collection.query(
            query_embeddings=[q_emb],
            n_results=top_k
        )


# ============================================================
# 7. Full-text BM25 search
# ============================================================

class FullTextIndex:
    def __init__(self, chunks, tokenizer):
        self.chunks = chunks
        self.tokenizer = tokenizer
        self.tokenized = [tokenizer.tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query, top_k=5):
        q = self.tokenizer.tokenize(query)
        scores = self.bm25.get_scores(q)

        ranked = sorted(
            zip(self.chunks, scores),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]

        return ranked


# ============================================================
# 8. Hybrid search: BERT + full-text
# ============================================================

class HybridSearch:
    def __init__(self, chunks, tokenizer, model_name):
        self.vector = ChromaVectorIndex("hybrid_text_collection", model_name)
        self.fulltext = FullTextIndex(chunks, tokenizer)
        self.chunks = chunks

        try:
            self.vector.add_documents(chunks)
        except Exception:
            pass

    def search(self, query, top_k=5, alpha=0.65):
        vector_result = self.vector.search(query, top_k=top_k)
        bm25_result = self.fulltext.search(query, top_k=top_k)

        scores = {}

        for rank, doc_id in enumerate(vector_result["ids"][0]):
            scores[doc_id] = scores.get(doc_id, 0.0) + alpha * (1 / (rank + 1))

        for rank, item in enumerate(bm25_result):
            doc = item[0]
            scores[doc["id"]] = scores.get(doc["id"], 0.0) + (1 - alpha) * (1 / (rank + 1))

        id_to_chunk = {c["id"]: c for c in self.chunks}

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        return [
            {
                "id": doc_id,
                "score": score,
                "text": id_to_chunk[doc_id]["text"],
                "meta": id_to_chunk[doc_id]["meta"],
            }
            for doc_id, score in ranked[:top_k]
        ]


# ============================================================
# 9. Example ASAG dataset
# ============================================================

def example_asag_dataset():
    return [
        {
            "question": "What is photosynthesis?",
            "reference": "Photosynthesis is the process by which plants convert sunlight, carbon dioxide and water into glucose and oxygen.",
            "student": "Plants use sunlight to make food from water and carbon dioxide.",
            "human_score": 0.9,
        },
        {
            "question": "What is a neural network?",
            "reference": "A neural network is a machine learning model composed of layers of interconnected units that learn patterns from data.",
            "student": "It is a computer model with connected nodes that learns from examples.",
            "human_score": 0.85,
        },
        {
            "question": "What is gravity?",
            "reference": "Gravity is the force that attracts masses toward each other.",
            "student": "Gravity pulls objects together.",
            "human_score": 0.8,
        },
    ]


# ============================================================
# 10. Evaluation reward for NAS
# ============================================================

def evaluate_config(config: NASConfig, documents, asag_data):
    texts = [d["text"] for d in documents]
    vocab = generate_vocab(
        texts,
        vocab_size=config.tokenizer.vocab_size,
        min_freq=config.tokenizer.min_freq,
    )

    tokenizer = ConfigurableTokenizer(vocab, config.tokenizer)

    chunks = []
    for doc in documents:
        for i, chunk in enumerate(tokenizer.chunk(doc["text"])):
            chunks.append({
                "id": f"{doc['id']}_{i}",
                "text": chunk,
                "meta": {"source": doc["source"]}
            })

    if not chunks:
        return 0.0

    search = HybridSearch(chunks, tokenizer, config.base_model)
    asag = ASAGScorer(config.base_model)

    scores = []

    for row in asag_data:
        context_hits = search.search(row["question"], top_k=3)
        context = " ".join(h["text"] for h in context_hits)

        pred = asag.score(
            row["question"],
            row["reference"],
            row["student"],
            context=context,
        )["final_score"]

        error = abs(pred - row["human_score"])
        scores.append(1.0 - error)

    reward = sum(scores) / len(scores)

    # Simple regularization for practical model size/configuration.
    if config.tokenizer.max_length > 384:
        reward -= 0.03
    if config.tokenizer.chunk_overlap >= config.tokenizer.chunk_size:
        reward -= 0.2
    if config.dropout in [0.1, 0.2]:
        reward += 0.02
    if config.activation in ["gelu", "relu"]:
        reward += 0.02

    return max(0.0, min(1.0, reward))


# ============================================================
# 11. Genetic learning
# ============================================================

def mutate(config, rate=0.25):
    child = copy.deepcopy(config)

    if random.random() < rate:
        child.base_model = random.choice(BASE_MODELS)
    if random.random() < rate:
        child.activation = random.choice(list(ACTIVATIONS.keys()))
    if random.random() < rate:
        child.weight_init = random.choice(WEIGHT_INITS)
    if random.random() < rate:
        child.learning_rate = random.choice([1e-5, 3e-5, 1e-4, 3e-4])
    if random.random() < rate:
        child.dropout = random.choice([0.0, 0.1, 0.2, 0.3])
    if random.random() < rate:
        child.hidden_size = random.choice([128, 256, 512, 768])

    if random.random() < rate:
        child.tokenizer = random_tokenizer_config()

    return child


def crossover(a, b):
    return NASConfig(
        base_model=random.choice([a.base_model, b.base_model]),
        activation=random.choice([a.activation, b.activation]),
        weight_init=random.choice([a.weight_init, b.weight_init]),
        learning_rate=random.choice([a.learning_rate, b.learning_rate]),
        dropout=random.choice([a.dropout, b.dropout]),
        hidden_size=random.choice([a.hidden_size, b.hidden_size]),
        tokenizer=random.choice([a.tokenizer, b.tokenizer]),
    )


def genetic_search(documents, asag_data, population_size=6, generations=3):
    population = [random_nas_config() for _ in range(population_size)]

    for gen in range(generations):
        scored = [
            (cfg, evaluate_config(cfg, documents, asag_data))
            for cfg in population
        ]

        scored.sort(key=lambda x: x[1], reverse=True)
        elites = scored[:2]

        print(f"\nGA generation {gen + 1}")
        for cfg, score in elites:
            print(score, cfg)

        new_pop = [e[0] for e in elites]

        while len(new_pop) < population_size:
            p1, p2 = random.sample([e[0] for e in elites], 2)
            new_pop.append(mutate(crossover(p1, p2)))

        population = new_pop

    return elites


# ============================================================
# 12. Reinforcement learning refinement
# ============================================================

class RLController(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = nn.Parameter(torch.randn(1, 64))

        self.model_head = nn.Linear(64, len(BASE_MODELS))
        self.act_head = nn.Linear(64, len(ACTIVATIONS))
        self.dropout_head = nn.Linear(64, 4)
        self.length_head = nn.Linear(64, 4)
        self.chunk_head = nn.Linear(64, 4)

    def choose(self, head, choices):
        logits = head(self.state)
        dist = torch.distributions.Categorical(logits=logits)
        idx = dist.sample()
        return choices[idx.item()], dist.log_prob(idx)

    def sample(self):
        logps = []

        base_model, lp = self.choose(self.model_head, BASE_MODELS)
        logps.append(lp)

        activation, lp = self.choose(self.act_head, list(ACTIVATIONS.keys()))
        logps.append(lp)

        dropout, lp = self.choose(self.dropout_head, [0.0, 0.1, 0.2, 0.3])
        logps.append(lp)

        max_length, lp = self.choose(self.length_head, [128, 256, 384, 512])
        logps.append(lp)

        chunk_size, lp = self.choose(self.chunk_head, [128, 256, 384, 512])
        logps.append(lp)

        tokenizer = TokenizerConfig(
            lowercase=True,
            remove_punctuation=True,
            max_length=max_length,
            vocab_size=30000,
            min_freq=2,
            chunk_size=chunk_size,
            chunk_overlap=32,
        )

        cfg = NASConfig(
            base_model=base_model,
            activation=activation,
            weight_init="xavier_uniform",
            learning_rate=3e-5,
            dropout=dropout,
            hidden_size=256,
            tokenizer=tokenizer,
        )

        return cfg, torch.stack(logps).sum()


def rl_refine(documents, asag_data, seed_score, episodes=8):
    controller = RLController()
    optimizer = optim.Adam(controller.parameters(), lr=1e-3)

    baseline = seed_score
    best_cfg = None
    best_score = seed_score

    for ep in range(episodes):
        cfg, logp = controller.sample()
        reward = evaluate_config(cfg, documents, asag_data)

        advantage = reward - baseline
        loss = -logp * advantage

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        baseline = 0.9 * baseline + 0.1 * reward

        if reward > best_score:
            best_cfg = cfg
            best_score = reward

        print(f"RL episode {ep + 1}: reward={reward}")

    return best_cfg, best_score


# ============================================================
# 13. Complete pipeline
# ============================================================

def run_pipeline(data_folder="./example_docs"):
    documents = load_documents(data_folder)

    if not documents:
        def run_pipeline(data_folder="./example_docs"):
            documents = load_documents(data_folder)

            if not documents:
                documents = [
                    {
                        "id": "demo.txt",
                        "source": "generated",
                        "text": """
                        Photosynthesis lets plants convert sunlight, water and carbon dioxide into glucose and oxygen.
                        Neural networks are models with layers of connected units that learn from data.
                        Gravity is a force that attracts masses toward each other.
                        """
                    }
                ]

            asag_data = example_asag_dataset()

            print("Step 1: genetic NAS")
            elites = genetic_search(documents, asag_data)

            best_seed, seed_score = elites[0]

            print("\nStep 2: reinforcement NAS refinement")
            best_rl, best_score = rl_refine(
                documents,
                asag_data,
                seed_score=seed_score,
            )

            final_cfg = best_rl or best_seed
            final_score = best_score if best_rl else seed_score

            print("\nStep 3: final vocab generation")
            texts = [d["text"] for d in documents]

            vocab = generate_vocab(
                texts,
                vocab_size=final_cfg.tokenizer.vocab_size,
                min_freq=final_cfg.tokenizer.min_freq,
            )

            print("\nStep 4: save vocab, model, config, and NAS training suggestion")
            artifact_paths = save_postprocess_artifacts(
                final_cfg=final_cfg,
                vocab=vocab,
                score=final_score,
            )

            print("\nFinal NAS configuration:")
            print(json.dumps(asdict(final_cfg), indent=2))

            print("\nArtifact paths:")
            print(json.dumps(artifact_paths, indent=2))

            return final_cfg, artifact_paths

class NASResultModel(nn.Module):
    """
    Small trainable head representing the final searched configuration.
    Used to persist activation, dropout, hidden size, and weight initialization.
    """
    def __init__(self, config: NASConfig, input_dim=384):
        super().__init__()

        act = ACTIVATIONS[config.activation]()

        self.net = nn.Sequential(
            nn.Linear(input_dim, config.hidden_size),
            act,
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size, 1),
            nn.Sigmoid()
        )

        self.apply_weight_init(config.weight_init)

    def apply_weight_init(self, init_name):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if init_name == "xavier_uniform":
                    nn.init.xavier_uniform_(module.weight)
                elif init_name == "xavier_normal":
                    nn.init.xavier_normal_(module.weight)
                elif init_name == "kaiming_uniform":
                    nn.init.kaiming_uniform_(module.weight)
                elif init_name == "kaiming_normal":
                    nn.init.kaiming_normal_(module.weight)
                elif init_name == "normal":
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.net(x)

def save_postprocess_artifacts(final_cfg, vocab, score):
    ARTIFACT_DIR.mkdir(exist_ok=True)

    vocab_path = ARTIFACT_DIR / "vocab.json"
    config_path = ARTIFACT_DIR / "final_nas_config.json"
    model_path = ARTIFACT_DIR / "result_model.pt"
    report_path = ARTIFACT_DIR / "training_suggestion.json"

    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(asdict(final_cfg), f, indent=2, ensure_ascii=False)

    result_model = NASResultModel(final_cfg)
    torch.save(
        {
            "model_state_dict": result_model.state_dict(),
            "nas_config": asdict(final_cfg),
            "score": score,
        },
        model_path,
    )

    suggestion = make_training_suggestion(final_cfg, score)

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(suggestion, f, indent=2, ensure_ascii=False)

    print("\nSaved post-process artifacts:")
    print(vocab_path)
    print(config_path)
    print(model_path)
    print(report_path)

    return {
        "vocab": str(vocab_path),
        "config": str(config_path),
        "model": str(model_path),
        "training_suggestion": str(report_path),
    }

def make_training_suggestion(cfg: NASConfig, score: float):
    model = cfg.base_model

    if "MiniLM" in model:
        batch_size = 32
        epochs = 3
        warmup_ratio = 0.1
    elif "mpnet" in model:
        batch_size = 16
        epochs = 4
        warmup_ratio = 0.08
    else:
        batch_size = 24
        epochs = 3
        warmup_ratio = 0.1

    if score < 0.75:
        epochs += 2
        hard_negative_mining = True
    else:
        hard_negative_mining = False

    return {
        "selected_base_model": cfg.base_model,
        "recommended_training_task": "hybrid retrieval + ASAG scoring",
        "training_strategy": {
            "phase_1": "fine-tune sentence-transformer with question/context positive pairs",
            "phase_2": "train ASAG scorer with reference answer, student answer, and retrieved context",
            "phase_3": "evaluate hybrid BERT + BM25 retrieval using Recall@K and MRR",
            "phase_4": "evaluate ASAG using MAE, Pearson, Spearman, and Jaccard agreement",
        },
        "hyperparameters": {
            "learning_rate": cfg.learning_rate,
            "batch_size": batch_size,
            "epochs": epochs,
            "dropout": cfg.dropout,
            "hidden_size": cfg.hidden_size,
            "activation": cfg.activation,
            "weight_init": cfg.weight_init,
            "warmup_ratio": warmup_ratio,
            "max_length": cfg.tokenizer.max_length,
            "chunk_size": cfg.tokenizer.chunk_size,
            "chunk_overlap": cfg.tokenizer.chunk_overlap,
        },
        "tokenizer_recommendation": {
            "lowercase": cfg.tokenizer.lowercase,
            "remove_punctuation": cfg.tokenizer.remove_punctuation,
            "vocab_size": cfg.tokenizer.vocab_size,
            "min_freq": cfg.tokenizer.min_freq,
        },
        "data_recommendation": {
            "retrieval_pairs": "question -> best document chunks",
            "asag_rows": "question, reference_answer, student_answer, human_score",
            "negative_examples": "irrelevant chunks and weak answers",
            "hard_negative_mining": hard_negative_mining,
        },
        "estimated_quality": score,
    }
if __name__ == "__main__":
    run_pipeline("./example_docs")

## nas_artifacts/vocab.json
## nas_artifacts/final_nas_config.json
## nas_artifacts/result_model.pt
## nas_artifacts/training_suggestion.json