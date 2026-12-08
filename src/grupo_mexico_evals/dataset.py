import argparse
import os

import numpy as np
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import (
    FiltrationConfig,
    EvolutionConfig,
    ContextConstructionConfig,
)
from deepeval.synthesizer.types import Evolution
from dotenv import load_dotenv

from grupo_mexico_evals.embedding import ThrottledOpenAIEmbedder
from grupo_mexico_evals.judge import OpenAIJudge

load_dotenv()

# only .txt documents are used for goldens
SUPPORTED_EXTENSIONS = (".txt",)


def balanced_evolution_weights(rng: np.random.Generator, jitter: float = 0.1) -> dict[Evolution, float]:
    """Base weight 1 / number of types, each nudged by up to +/- jitter (relative), then normalized to sum to 1."""
    evolutions = list(Evolution)
    base = 1 / len(evolutions)
    raw = {e: base * (1 + rng.uniform(-jitter, jitter)) for e in evolutions}
    total = sum(raw.values())
    return {e: w / total for e, w in raw.items()}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate eval goldens from processed documents.")
    parser.add_argument(
        "-s",
        "--source",
        required=True,
        help="folder with the documents to generate goldens from",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        required=True,
        help="folder the goldens CSV is saved to",
    )
    parser.add_argument(
        "-n",
        "--file-name",
        default="rh_goldens",
        help="name of the goldens CSV, without extension (default: %(default)s)",
    )
    parser.add_argument(
        "-l",
        "--samples",
        type=int,
        default=None,
        help="number of documents to sample at random (default: all documents in the source)",
    )
    parser.add_argument(
        "-c",
        "--contexts-per-doc",
        type=int,
        default=1,
        help="contexts extracted from each document (default: %(default)s)",
    )
    parser.add_argument(
        "-q",
        "--quality-threshold",
        type=float,
        default=0.6,
        help="minimum quality score for a synthetic input to be kept (default: %(default)s)",
    )
    parser.add_argument(
        "-r",
        "--quality-retries",
        type=int,
        default=3,
        help="retries per input when its quality is below the threshold (default: %(default)s)",
    )
    parser.add_argument(
        "-e",
        "--evolutions",
        type=int,
        default=2,
        help="evolution steps applied to each golden (default: %(default)s)",
    )
    parser.add_argument(
        "-j",
        "--concurrency",
        type=int,
        default=25,
        help="max concurrent synthesizer requests to the judge model (default: %(default)s)",
    )
    parser.add_argument(
        "-J",
        "--embed-concurrency",
        type=int,
        default=25,
        help="max concurrent embedding requests while chunking documents (default: %(default)s)",
    )
    parser.add_argument(
        "-u",
        "--jitter",
        type=float,
        default=0.1,
        help="random change to each evolution weight, relative to 1/n, e.g. 0.1 = +/-10%% (default: %(default)s)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed for the random document sample, for reproducible runs (default: random)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)

    synthesizer = Synthesizer(
        model=OpenAIJudge("gpt-6-luna"),  # deepeval's GPT whitelist rejects this model name
        max_concurrent=args.concurrency,  # deepeval's default is 100; lower it to stay under API rate limits
        filtration_config=FiltrationConfig(
            synthetic_input_quality_threshold=args.quality_threshold,
            max_quality_retries=args.quality_retries,
        ),
        evolution_config=EvolutionConfig(
            num_evolutions=args.evolutions,
            evolutions=balanced_evolution_weights(rng, args.jitter),
        ),
    )

    all_document_paths = [
        os.path.join(args.source, name)
        for name in sorted(os.listdir(args.source))
        if name.lower().endswith(SUPPORTED_EXTENSIONS)
    ]

    if args.samples is None:
        document_paths = all_document_paths
    else:
        if not 1 <= args.samples <= len(all_document_paths):
            raise SystemExit(
                f"--samples must be between 1 and {len(all_document_paths)} (documents found)"
            )
        document_paths = [
            all_document_paths[i]
            for i in rng.choice(len(all_document_paths), size=args.samples, replace=False)
        ]

    synthesizer.generate_goldens_from_docs(
        document_paths=document_paths,
        include_expected_output=True,
        max_goldens_per_context=1,
        context_construction_config=ContextConstructionConfig(
            max_contexts_per_document=args.contexts_per_doc,
            embedder=ThrottledOpenAIEmbedder(max_concurrent=args.embed_concurrency),  # chunking embeds every document
        ),
    )

    synthesizer.save_as(file_type="csv", directory=args.output_dir, file_name=args.file_name)


if __name__ == "__main__":
    main()
