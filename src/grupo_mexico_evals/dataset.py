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

load_dotenv()


def random_evolution_weights(rng: np.random.Generator) -> dict[Evolution, float]:
    """Random weight per evolution, drawn uniformly from the simplex (sums to 1)."""
    evolutions = list(Evolution)
    weights = rng.dirichlet(np.ones(len(evolutions)))
    return dict(zip(evolutions, weights.tolist()))


rng = np.random.default_rng()
synthesizer = Synthesizer(
    model="gpt-6-luna",
    filtration_config=FiltrationConfig(
        synthetic_input_quality_threshold=0.6,
        max_quality_retries=3,
    ),
    evolution_config=EvolutionConfig(
        num_evolutions=2,
        evolutions=random_evolution_weights(rng),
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
sample_size = int(rng.integers(50, len(all_document_paths) + 1))
document_paths = [
    all_document_paths[i]
    for i in rng.choice(len(all_document_paths), size=sample_size, replace=False)
]

goldens = synthesizer.generate_goldens_from_docs(
    document_paths=document_paths,
    include_expected_output=True,
    max_goldens_per_context=1,
    context_construction_config=ContextConstructionConfig(max_contexts_per_document=1),
)

synthesizer.save_as(file_type="csv", directory="./data/usable", file_name="rh_goldens_questions")
