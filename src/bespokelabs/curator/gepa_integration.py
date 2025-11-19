"""GEPA Integration Module for Bespokelabs Curator.

This module provides integration with the GEPA library for prompt optimization and dataset generation.
The workflow includes:
1. Generate a small initial dataset
2. Split it into training and test sets
3. Perform prompt optimization using GEPA
4. Generate the full dataset with optimized prompts
"""

import json
import logging
import typing as t
from dataclasses import dataclass, field

from datasets import Dataset

from bespokelabs.curator.llm import LLM

logger = logging.getLogger("curator.gepa")


class _GepaLLM(LLM):
    """Internal LLM class for GEPA integration that uses a system prompt."""

    def __init__(self, *, system: str, **kw):
        super().__init__(**kw)  # Forward all kwargs to Curator's LLM
        self.system = system

    def prompt(self, input: dict) -> str:
        user = json.dumps(input, ensure_ascii=False)
        return f"{self.system}\n\n{user}"

    def parse(self, input: dict, response: t.Any) -> dict:
        return {**input, **(response if isinstance(response, dict) else {"response": response})}


@dataclass
class GepaConfig:
    """Configuration for GEPA integration."""

    # Dataset generation parameters
    initial_dataset_size: int = 100
    train_ratio: float = 0.7
    test_ratio: float = 0.3
    full_dataset_size: int = 1000

    # GEPA-specific parameters
    adapter: t.Any = None  # GEPA adapter instance
    reflection_lm: str = "openai/gpt-4o-mini"  # Model for reflection in GEPA
    max_metric_calls: int = 50  # Maximum metric calls for GEPA optimization
    gepa_params: t.Dict[str, t.Any] = field(default_factory=dict)  # Additional GEPA parameters

    # LLM parameters for dataset generation
    model: str = "gpt-4"
    temperature: float = 0.7


class GEPAIntegration:
    """Main class for GEPA integration with Bespokelabs Curator.

    This class handles the complete workflow of dataset generation, optimization, and final dataset creation.
    """

    def __init__(self, config: GepaConfig = None):
        """Initialize the GEPA integration.

        Args:
            config: Configuration object containing parameters for the workflow
        """
        self.config = config or GepaConfig()
        self.initial_dataset = None
        self.train_dataset = None
        self.test_dataset = None
        self.optimized_prompt = None
        self.full_dataset = None

    def generate_initial_dataset(self, prompt_template: str, dataset_size: int = None, response_format: t.Type = None, **kwargs) -> Dataset:
        """Generate the initial small dataset.

        Args:
            prompt_template: Template for generating the dataset (can be a string or dict with "system_prompt")
            dataset_size: Size of the dataset to generate (defaults to config value)
            response_format: Optional Pydantic model for structured output
            **kwargs: Additional parameters for dataset generation

        Returns:
            Generated dataset as a Hugging Face Dataset object
        """
        size = dataset_size or self.config.initial_dataset_size
        logger.info(f"Generating initial dataset with {size} samples")

        # Extract system prompt from template (can be string or dict)
        if isinstance(prompt_template, dict):
            system_prompt = prompt_template.get("system_prompt", "")
        else:
            # For string templates, use as-is (will be formatted with input)
            system_prompt = str(prompt_template)

        # Create input dataset
        dataset_inputs = [{"index": i, **kwargs} for i in range(size)]

        # Use Curator's LLM to generate the initial dataset
        llm = _GepaLLM(
            system=system_prompt,
            model_name=self.config.model,
            generation_params={"temperature": self.config.temperature},
            response_format=response_format if response_format else None,
        )

        # Generate the initial dataset
        response = llm(dataset=dataset_inputs)

        # Extract the dataset from CuratorResponse
        self.initial_dataset = response.dataset
        logger.info(f"Successfully generated initial dataset with {len(self.initial_dataset)} samples")

        return self.initial_dataset

    def split_dataset(self, dataset: Dataset = None, train_ratio: float = None, test_ratio: float = None) -> t.Tuple[Dataset, Dataset]:
        """Split the dataset into training and test sets.

        Args:
            dataset: Dataset to split (defaults to initial dataset)
            train_ratio: Proportion of data for training (defaults to config value)
            test_ratio: Proportion of data for testing (defaults to config value)

        Returns:
            Tuple of (train_dataset, test_dataset)
        """
        dataset = dataset or self.initial_dataset
        if dataset is None:
            raise ValueError("No dataset provided and no initial dataset available")

        train_ratio = train_ratio or self.config.train_ratio
        test_ratio = test_ratio or self.config.test_ratio

        if abs(train_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError(f"Train ratio ({train_ratio}) and test ratio ({test_ratio}) must sum to 1.0")

        # Calculate split indices
        total_size = len(dataset)
        train_size = int(total_size * train_ratio)

        # Split the dataset
        train_dataset = dataset.select(range(train_size))
        test_dataset = dataset.select(range(train_size, total_size))

        self.train_dataset = train_dataset
        self.test_dataset = test_dataset

        logger.info(f"Dataset split: {len(train_dataset)} training samples, {len(test_dataset)} test samples")

        return train_dataset, test_dataset

    def optimize_prompts(self, train_dataset: Dataset = None, test_dataset: Dataset = None, seed_prompt: t.Union[str, dict] = None, **gepa_params) -> str:
        """Perform prompt optimization using GEPA.

        Args:
            train_dataset: Training dataset for optimization (defaults to split dataset)
            test_dataset: Test dataset for validation (defaults to split dataset)
            seed_prompt: Initial prompt to optimize (can be string or dict with "system_prompt")
            **gepa_params: Additional parameters to pass to GEPA

        Returns:
            Optimized prompt string
        """
        train_dataset = train_dataset or self.train_dataset
        test_dataset = test_dataset or self.test_dataset

        if train_dataset is None or test_dataset is None:
            raise ValueError("Training and test datasets are required for prompt optimization")

        # Import the GEPA library
        try:
            import gepa
        except ImportError as e:
            raise ImportError("GEPA is required for this module. Install it with: pip install gepa-ai") from e

        # Prepare seed candidate
        if seed_prompt is None:
            # Use a default seed prompt
            seed_candidate = {"system_prompt": "You are a helpful assistant."}
        elif isinstance(seed_prompt, str):
            seed_candidate = {"system_prompt": seed_prompt}
        elif isinstance(seed_prompt, dict):
            seed_candidate = seed_prompt
        else:
            raise ValueError("seed_prompt must be a string or dict with 'system_prompt' key")

        # Convert HuggingFace Datasets to list of dicts for GEPA
        # GEPA expects trainset/valset as list of dicts with "input" key
        # Use direct indexing to avoid expensive pandas round-trip
        train_size = len(train_dataset)
        trainset = [{"input": train_dataset[i]} for i in range(train_size)]
        valset = [{"input": test_dataset[i]} for i in range(len(test_dataset))]

        # Require adapter - user must provide one that understands their data shape
        adapter = self.config.adapter
        if adapter is None:
            raise ValueError(
                "You must supply a GEPA adapter that understands your data rows. " "Example: GepaConfig(adapter=MyMathAdapter(model='gpt-4o-mini'))"
            )

        # Merge GEPA parameters
        gepa_config = {
            "reflection_lm": self.config.reflection_lm,
            "max_metric_calls": self.config.max_metric_calls,
            **self.config.gepa_params,
            **gepa_params,
        }

        logger.info("Starting prompt optimization with GEPA")

        # Perform the actual optimization using GEPA
        gepa_result = gepa.optimize(
            seed_candidate=seed_candidate,
            trainset=trainset,
            valset=valset,
            task_lm=None,
            adapter=adapter,
            **gepa_config,
        )

        # Extract optimized prompt from result
        self.optimized_prompt = gepa_result.best_candidate.get("system_prompt", "").strip()
        if not self.optimized_prompt:
            raise RuntimeError("GEPA returned an empty prompt. " "This usually means the adapter always scored ≤0 or max_metric_calls=0.")

        logger.info("GEPA optimization complete")

        return self.optimized_prompt

    def generate_full_dataset(self, optimized_prompt: str = None, full_dataset_size: int = None, response_format: t.Type = None, **kwargs) -> Dataset:
        """Generate the full dataset using optimized prompts.

        Args:
            optimized_prompt: Optimized prompt string (defaults to optimized prompt from optimization)
            full_dataset_size: Size of the full dataset to generate (defaults to config value)
            response_format: Optional Pydantic model for structured output
            **kwargs: Additional parameters for dataset generation

        Returns:
            Generated full dataset as a Hugging Face Dataset object
        """
        optimized_prompt = optimized_prompt or self.optimized_prompt
        size = full_dataset_size or self.config.full_dataset_size

        if optimized_prompt is None:
            raise ValueError("Optimized prompt is required for full dataset generation")

        logger.info(f"Generating full dataset with {size} samples using optimized prompt")

        # Create input dataset
        dataset_inputs = [{"index": i, **kwargs} for i in range(size)]

        # Use Curator's LLM with optimized prompt to generate the full dataset
        llm = _GepaLLM(
            system=optimized_prompt,
            model_name=self.config.model,
            generation_params={"temperature": self.config.temperature},
            response_format=response_format if response_format else None,
        )

        # Generate the full dataset
        response = llm(dataset=dataset_inputs)

        # Extract the dataset from CuratorResponse
        self.full_dataset = response.dataset
        logger.info(f"Successfully generated full dataset with {len(self.full_dataset)} samples")

        return self.full_dataset

    def run_complete_workflow(self, prompt_template: str, seed_prompt: t.Union[str, dict] = None, response_format: t.Type = None, **kwargs) -> Dataset:
        """Run the complete GEPA workflow: generate initial dataset, split, optimize, and generate full dataset.

        Args:
            prompt_template: Template for initial dataset generation
            seed_prompt: Initial prompt for GEPA optimization (defaults to prompt_template)
            response_format: Optional Pydantic model for structured output
            **kwargs: Additional parameters for the workflow

        Returns:
            Final full dataset generated with optimized prompts
        """
        logger.info("Starting complete GEPA workflow")

        # Step 1: Generate initial dataset
        initial_dataset = self.generate_initial_dataset(prompt_template, response_format=response_format, **kwargs)

        # Step 2: Split dataset
        train_dataset, test_dataset = self.split_dataset(initial_dataset)

        # Step 3: Optimize prompts using GEPA
        # Use seed_prompt if provided, otherwise use prompt_template
        seed = seed_prompt if seed_prompt is not None else prompt_template
        optimized_prompt = self.optimize_prompts(train_dataset, test_dataset, seed_prompt=seed, **kwargs)

        # Step 4: Generate full dataset with optimized prompts
        full_dataset = self.generate_full_dataset(optimized_prompt, response_format=response_format, **kwargs)

        logger.info("Completed GEPA workflow successfully")

        return full_dataset


def run_gepa_optimization(
    prompt_template: str,
    initial_dataset_size: int = 100,
    train_ratio: float = 0.7,
    test_ratio: float = 0.3,
    full_dataset_size: int = 1000,
    model: str = "gpt-4",
    temperature: float = 0.7,
    seed_prompt: t.Union[str, dict] = None,
    adapter: t.Any = None,
    reflection_lm: str = "openai/gpt-4o-mini",
    max_metric_calls: int = 50,
    response_format: t.Type = None,
    **gepa_params,
) -> Dataset:
    """High-level function to run the complete GEPA optimization workflow.

    This function generates an initial dataset using Curator, optimizes the prompt
    using GEPA, and then generates a full dataset with the optimized prompt.

    Args:
        prompt_template: Template for initial dataset generation
        initial_dataset_size: Size of the initial small dataset
        train_ratio: Proportion of data for training (default 0.7)
        test_ratio: Proportion of data for testing (default 0.3)
        full_dataset_size: Size of the final full dataset
        model: LLM model to use for generation
        temperature: Temperature for LLM generation
        seed_prompt: Initial prompt for GEPA optimization (defaults to prompt_template)
        adapter: GEPA adapter instance (required - must understand your data shape)
        reflection_lm: Model for reflection in GEPA
        max_metric_calls: Maximum metric calls for GEPA optimization
        response_format: Optional Pydantic model for structured output
        **gepa_params: Additional parameters to pass to GEPA

    Returns:
        Final full dataset generated with optimized prompts

    Example:
        >>> from bespokelabs.curator.gepa_integration import run_gepa_optimization
        >>> from gepa.adapters.default_adapter.default_adapter import DefaultAdapter
        >>>
        >>> # Create an adapter that understands your data
        >>> adapter = DefaultAdapter(model="gpt-4o-mini")
        >>>
        >>> # Run the optimization workflow
        >>> ds = run_gepa_optimization(
        ...     prompt_template="Generate a funny joke about {topic}",
        ...     initial_dataset_size=50,
        ...     full_dataset_size=300,
        ...     model="gpt-4o-mini",
        ...     adapter=adapter,
        ... )
        >>> print(ds[0])
    """
    # Create configuration
    config = GepaConfig(
        initial_dataset_size=initial_dataset_size,
        train_ratio=train_ratio,
        test_ratio=test_ratio,
        full_dataset_size=full_dataset_size,
        model=model,
        temperature=temperature,
        adapter=adapter,
        reflection_lm=reflection_lm,
        max_metric_calls=max_metric_calls,
        gepa_params=gepa_params,
    )

    # Create GEPA integration instance
    gepa = GEPAIntegration(config=config)

    # Run the complete workflow
    return gepa.run_complete_workflow(prompt_template, seed_prompt=seed_prompt, response_format=response_format, **gepa_params)
