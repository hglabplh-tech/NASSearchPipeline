# multitask_nas_ga_rl.py

import random
import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim


# ============================================================
# Search spaces
# ============================================================

MODEL_FAMILIES = [
    "CNN",
    "RNN",
    "LSTM",
    "BERT_SEARCH",
    "ASAG",
    "CHAT",
    "IMAGE_GENERATOR"
]

ACTIVATIONS = [
    "relu",
    "tanh",
    "sigmoid",
    "gelu",
    "elu",
    "leaky_relu"
]

HIDDEN_SIZES = [64, 128, 256, 512]
NUM_LAYERS = [1, 2, 3, 4]
DROPOUTS = [0.0, 0.1, 0.2, 0.3]
LEARNING_RATES = [1e-4, 3e-4, 1e-3]
WEIGHT_DECAYS = [0.0, 1e-5, 1e-4]
EMBED_DIMS = [128, 256, 384]
LATENT_DIMS = [64, 128, 256]


# ============================================================
# Architecture definition
# ============================================================

@dataclass
class Architecture:
    family: str
    hidden_size: int
    num_layers: int
    activation: str
    dropout: float
    learning_rate: float
    weight_decay: float
    embed_dim: int
    latent_dim: int

    def __str__(self):
        return (
            f"{self.family} | hidden={self.hidden_size} | "
            f"layers={self.num_layers} | act={self.activation} | "
            f"dropout={self.dropout} | lr={self.learning_rate} | "
            f"wd={self.weight_decay} | embed={self.embed_dim} | "
            f"latent={self.latent_dim}"
        )


def random_architecture(family):
    return Architecture(
        family=family,
        hidden_size=random.choice(HIDDEN_SIZES),
        num_layers=random.choice(NUM_LAYERS),
        activation=random.choice(ACTIVATIONS),
        dropout=random.choice(DROPOUTS),
        learning_rate=random.choice(LEARNING_RATES),
        weight_decay=random.choice(WEIGHT_DECAYS),
        embed_dim=random.choice(EMBED_DIMS),
        latent_dim=random.choice(LATENT_DIMS),
    )


# ============================================================
# Preselection
# ============================================================

def preselect_family(problem_type: str):
    problem_type = problem_type.lower()

    if problem_type in ["image_classification", "vision"]:
        return "CNN"

    if problem_type in ["sequence", "timeseries"]:
        return random.choice(["RNN", "LSTM"])

    if problem_type in ["text_search", "semantic_search"]:
        return "BERT_SEARCH"

    if problem_type in ["answer_grading", "asag"]:
        return "ASAG"

    if problem_type in ["chat", "text_generation"]:
        return "CHAT"

    if problem_type in ["image_generation", "generator"]:
        return "IMAGE_GENERATOR"

    return random.choice(MODEL_FAMILIES)


# ============================================================
# Activation factory
# ============================================================

def get_activation(name):
    return {
        "relu": nn.ReLU(),
        "tanh": nn.Tanh(),
        "sigmoid": nn.Sigmoid(),
        "gelu": nn.GELU(),
        "elu": nn.ELU(),
        "leaky_relu": nn.LeakyReLU(0.1),
    }[name]


# ============================================================
# Model definitions
# ============================================================

class CNNModel(nn.Module):
    def __init__(self, arch, num_classes=10):
        super().__init__()

        act = get_activation(arch.activation)

        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            act,
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            get_activation(arch.activation),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.LazyLinear(arch.hidden_size),
            get_activation(arch.activation),
            nn.Dropout(arch.dropout),
            nn.Linear(arch.hidden_size, num_classes)
        )

    def forward(self, x):
        return self.net(x)


class RNNModel(nn.Module):
    def __init__(self, arch, input_size=128, num_classes=10):
        super().__init__()

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=arch.hidden_size,
            num_layers=arch.num_layers,
            batch_first=True,
            dropout=arch.dropout if arch.num_layers > 1 else 0.0
        )

        self.fc = nn.Linear(arch.hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1])


class LSTMModel(nn.Module):
    def __init__(self, arch, input_size=128, num_classes=10):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=arch.hidden_size,
            num_layers=arch.num_layers,
            batch_first=True,
            dropout=arch.dropout if arch.num_layers > 1 else 0.0
        )

        self.fc = nn.Linear(arch.hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])


class BertSearchModel(nn.Module):
    """
    Lightweight BERT-style semantic search encoder.
    Produces embeddings for query/document similarity.
    """

    def __init__(self, arch, vocab_size=30000):
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=arch.embed_dim,
            nhead=4,
            dim_feedforward=arch.hidden_size,
            dropout=arch.dropout,
            activation="gelu",
            batch_first=True
        )

        self.embedding = nn.Embedding(vocab_size, arch.embed_dim)
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=arch.num_layers
        )

        self.projection = nn.Linear(arch.embed_dim, arch.embed_dim)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        x = self.encoder(x)
        pooled = x[:, 0]
        return nn.functional.normalize(self.projection(pooled), dim=-1)


class ASAGModel(nn.Module):
    """
    Automatic Short Answer Grading.
    Input: question embedding, reference answer embedding, student answer embedding.
    Output: score between 0 and 1.
    """

    def __init__(self, arch):
        super().__init__()

        self.encoder = BertSearchModel(arch)

        self.scorer = nn.Sequential(
            nn.Linear(arch.embed_dim * 3, arch.hidden_size),
            get_activation(arch.activation),
            nn.Dropout(arch.dropout),
            nn.Linear(arch.hidden_size, 1),
            nn.Sigmoid()
        )

    def forward(self, question_ids, reference_ids, answer_ids):
        q = self.encoder(question_ids)
        r = self.encoder(reference_ids)
        a = self.encoder(answer_ids)

        x = torch.cat([q, r, a], dim=-1)
        return self.scorer(x)


class ChatModel(nn.Module):
    """
    Small transformer language model for chat-style generation.
    """

    def __init__(self, arch, vocab_size=30000):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, arch.embed_dim)

        layer = nn.TransformerEncoderLayer(
            d_model=arch.embed_dim,
            nhead=4,
            dim_feedforward=arch.hidden_size,
            dropout=arch.dropout,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=arch.num_layers
        )

        self.lm_head = nn.Linear(arch.embed_dim, vocab_size)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        x = self.transformer(x)
        return self.lm_head(x)


class ImageGenerator(nn.Module):
    """
    Simple generator network.
    Latent vector -> generated 28x28 image.
    """

    def __init__(self, arch):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(arch.latent_dim, arch.hidden_size),
            get_activation(arch.activation),

            nn.Linear(arch.hidden_size, arch.hidden_size * 2),
            get_activation(arch.activation),

            nn.Linear(arch.hidden_size * 2, 28 * 28),
            nn.Sigmoid()
        )

    def forward(self, z):
        img = self.net(z)
        return img.view(-1, 1, 28, 28)


def build_model(arch):
    if arch.family == "CNN":
        return CNNModel(arch)

    if arch.family == "RNN":
        return RNNModel(arch)

    if arch.family == "LSTM":
        return LSTMModel(arch)

    if arch.family == "BERT_SEARCH":
        return BertSearchModel(arch)

    if arch.family == "ASAG":
        return ASAGModel(arch)

    if arch.family == "CHAT":
        return ChatModel(arch)

    if arch.family == "IMAGE_GENERATOR":
        return ImageGenerator(arch)

    raise ValueError(f"Unknown family: {arch.family}")


# ============================================================
# Dummy evaluation
# Replace this with real training/evaluation
# ============================================================

def evaluate_architecture(arch, device):
    """
    This is a placeholder reward function.

    In production:
    - CNN: validation accuracy
    - RNN/LSTM: sequence classification accuracy
    - BERT_SEARCH: retrieval MAP / MRR / Recall@K
    - ASAG: Pearson / Spearman / RMSE
    - CHAT: perplexity / reward model score
    - IMAGE_GENERATOR: FID / CLIP score / discriminator score
    """

    model = build_model(arch).to(device)

    params = sum(p.numel() for p in model.parameters())

    score = 0.0

    if arch.activation in ["gelu", "relu", "leaky_relu"]:
        score += 0.2

    if arch.dropout in [0.1, 0.2]:
        score += 0.2

    if arch.num_layers in [2, 3]:
        score += 0.2

    if arch.hidden_size in [128, 256]:
        score += 0.2

    if params < 10_000_000:
        score += 0.2

    score += random.uniform(-0.05, 0.05)

    return max(0.0, min(1.0, score))


# ============================================================
# Genetic algorithm
# ============================================================

def mutate(arch, mutation_rate=0.3):
    child = copy.deepcopy(arch)

    if random.random() < mutation_rate:
        child.hidden_size = random.choice(HIDDEN_SIZES)

    if random.random() < mutation_rate:
        child.num_layers = random.choice(NUM_LAYERS)

    if random.random() < mutation_rate:
        child.activation = random.choice(ACTIVATIONS)

    if random.random() < mutation_rate:
        child.dropout = random.choice(DROPOUTS)

    if random.random() < mutation_rate:
        child.learning_rate = random.choice(LEARNING_RATES)

    if random.random() < mutation_rate:
        child.weight_decay = random.choice(WEIGHT_DECAYS)

    if random.random() < mutation_rate:
        child.embed_dim = random.choice(EMBED_DIMS)

    if random.random() < mutation_rate:
        child.latent_dim = random.choice(LATENT_DIMS)

    return child


def crossover(a, b):
    return Architecture(
        family=random.choice([a.family, b.family]),
        hidden_size=random.choice([a.hidden_size, b.hidden_size]),
        num_layers=random.choice([a.num_layers, b.num_layers]),
        activation=random.choice([a.activation, b.activation]),
        dropout=random.choice([a.dropout, b.dropout]),
        learning_rate=random.choice([a.learning_rate, b.learning_rate]),
        weight_decay=random.choice([a.weight_decay, b.weight_decay]),
        embed_dim=random.choice([a.embed_dim, b.embed_dim]),
        latent_dim=random.choice([a.latent_dim, b.latent_dim])
    )


def genetic_search(
    family,
    device,
    population_size=10,
    generations=5,
    elite_size=3
):
    population = [
        random_architecture(family)
        for _ in range(population_size)
    ]

    for generation in range(generations):
        scored = []

        for arch in population:
            score = evaluate_architecture(arch, device)
            scored.append((arch, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        print(f"\nGA generation {generation + 1}")

        for arch, score in scored[:elite_size]:
            print(score, arch)

        elites = [x[0] for x in scored[:elite_size]]
        next_population = elites[:]

        while len(next_population) < population_size:
            p1, p2 = random.sample(elites, 2)
            child = mutate(crossover(p1, p2))
            child.family = family
            next_population.append(child)

        population = next_population

    return scored[:elite_size]


# ============================================================
# Reinforcement learning controller
# ============================================================

class RLController(nn.Module):
    def __init__(self):
        super().__init__()

        self.state = nn.Parameter(torch.randn(1, 64))

        self.hidden_head = nn.Linear(64, len(HIDDEN_SIZES))
        self.layer_head = nn.Linear(64, len(NUM_LAYERS))
        self.activation_head = nn.Linear(64, len(ACTIVATIONS))
        self.dropout_head = nn.Linear(64, len(DROPOUTS))
        self.lr_head = nn.Linear(64, len(LEARNING_RATES))
        self.weight_decay_head = nn.Linear(64, len(WEIGHT_DECAYS))
        self.embed_head = nn.Linear(64, len(EMBED_DIMS))
        self.latent_head = nn.Linear(64, len(LATENT_DIMS))

    def choose(self, head, choices):
        logits = head(self.state)
        dist = torch.distributions.Categorical(logits=logits)
        idx = dist.sample()
        return choices[idx.item()], dist.log_prob(idx)

    def sample_architecture(self, family):
        log_probs = []

        hidden_size, lp = self.choose(self.hidden_head, HIDDEN_SIZES)
        log_probs.append(lp)

        num_layers, lp = self.choose(self.layer_head, NUM_LAYERS)
        log_probs.append(lp)

        activation, lp = self.choose(self.activation_head, ACTIVATIONS)
        log_probs.append(lp)

        dropout, lp = self.choose(self.dropout_head, DROPOUTS)
        log_probs.append(lp)

        lr, lp = self.choose(self.lr_head, LEARNING_RATES)
        log_probs.append(lp)

        wd, lp = self.choose(self.weight_decay_head, WEIGHT_DECAYS)
        log_probs.append(lp)

        embed_dim, lp = self.choose(self.embed_head, EMBED_DIMS)
        log_probs.append(lp)

        latent_dim, lp = self.choose(self.latent_head, LATENT_DIMS)
        log_probs.append(lp)

        arch = Architecture(
            family=family,
            hidden_size=hidden_size,
            num_layers=num_layers,
            activation=activation,
            dropout=dropout,
            learning_rate=lr,
            weight_decay=wd,
            embed_dim=embed_dim,
            latent_dim=latent_dim
        )

        return arch, torch.stack(log_probs).sum()


def rl_refinement(
    family,
    genetic_elites,
    device,
    episodes=20
):
    controller = RLController().to(device)
    optimizer = optim.Adam(controller.parameters(), lr=1e-3)

    best_arch, best_score = genetic_elites[0]
    baseline = best_score

    for episode in range(episodes):
        arch, log_prob = controller.sample_architecture(family)

        score = evaluate_architecture(arch, device)
        advantage = score - baseline

        loss = -log_prob * advantage

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        baseline = 0.9 * baseline + 0.1 * score

        if score > best_score:
            best_arch = arch
            best_score = score

        print(f"\nRL episode {episode + 1}")
        print("score:", score)
        print(arch)

    return best_arch, best_score


# ============================================================
# Main pipeline
# ============================================================

def run_pipeline(problem_type):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\nStep 1: model preselection")
    family = preselect_family(problem_type)
    print("Selected family:", family)

    print("\nStep 2: genetic search")
    genetic_elites = genetic_search(
        family=family,
        device=device,
        population_size=10,
        generations=5,
        elite_size=3
    )

    print("\nStep 3: reinforcement learning refinement")
    best_arch, best_score = rl_refinement(
        family=family,
        genetic_elites=genetic_elites,
        device=device,
        episodes=20
    )

    print("\nFinal result")
    print(best_arch)
    print("score:", best_score)


if __name__ == "__main__":
    run_pipeline("text_search")

    # Other examples:
    # run_pipeline("image_classification")
    # run_pipeline("sequence")
    # run_pipeline("asag")
    # run_pipeline("chat")
    # run_pipeline("image_generation")