from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import (
    FiltrationConfig,
    EvolutionConfig,
    ContextConstructionConfig,
)
from deepeval.synthesizer.types import Evolution


from dotenv import load_dotenv

import numpy as np
import os

from grupo_mexico_evals.embedding import ThrottledOpenAIEmbedder
from grupo_mexico_evals.judge import OpenAIJudge

load_dotenv()


def balanced_evolution_weights() -> dict[Evolution, float]:
    """Equal weight per evolution type (1 / number of types), so every type is used as often."""
    evolutions = list(Evolution)
    return {evolution: 1 / len(evolutions) for evolution in evolutions}


rng = np.random.default_rng()
synthesizer = Synthesizer(
    model=OpenAIJudge("gpt-6-luna"),  # deepeval's GPT whitelist rejects this model name
    max_concurrent=25,  # lower than deepeval's default of 100, to stay under API rate limits
    filtration_config=FiltrationConfig(
        synthetic_input_quality_threshold=0.6,
        max_quality_retries=3,
    ),
    evolution_config=EvolutionConfig(
        num_evolutions=2,
        evolutions=balanced_evolution_weights(),
    ),
)

# deepeval only loads .pdf, .txt and .docx; .md files raise "Unsupported file format"
SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".docx")

all_document_paths = [
    os.path.join("./data/processed", name)
    for name in sorted(os.listdir("./data/processed"))
    if name.lower().endswith(SUPPORTED_EXTENSIONS)
]

# Random size from 50 to the total number of documents, then a random subset of that size.
sample_size = int(rng.integers(200, len(all_document_paths) + 1))
document_paths = [
    all_document_paths[i]
    for i in rng.choice(len(all_document_paths), size=sample_size, replace=False)
]

goldens = synthesizer.generate_goldens_from_docs(
    document_paths=document_paths,
    include_expected_output=True,
    max_goldens_per_context=1,
    context_construction_config=ContextConstructionConfig(
        max_contexts_per_document=1,
        embedder=ThrottledOpenAIEmbedder(max_concurrent=25),  # chunking embeds every document
    ),
)

synthesizer.save_as(file_type="csv", directory="./data/usable", file_name="rh_goldens")
