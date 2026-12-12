import click
import yaml
import logging
import os
import time

from peptide_extractor.pipeline import (
    retrive_ncbi_by_query,
    deduplicate_by_doi,
    find_abstracts_by_doi,
    remove_empty_abstract_title_papers,
    run_bulk_relevance_screening,
    fetch_paper_fulltexts,
    run_peptide_extraction,
    run_evaluation,
    run_visualization,
)
from peptide_extractor.providers import NCBIProvider, OpenAlexProvider
from peptide_extractor.db.paper_metadata import PaperStatus
from peptide_extractor.db.peptide_entry import ExtractionMode
from peptide_extractor.logging_utils import step_logger
from peptide_extractor.visualization import VisualizationOperation

logger = logging.getLogger(__name__)


KNOWN_STEPS = (
    "search",
    "deduplicate",
    "find_abstracts",
    "clean_empty",
    "relevance",
    "fetch",
    "fetch_fulltext",
    "extraction",
    "evaluation",
    "visualization",
)

# Columns that select papers / entries; if a step's kwargs set none of them, a safe default is used
_PAPER_SELECTORS = ("id", "pmid", "doi", "pmcid", "status", "dataset_subset", "run_identifier", "search_query")
_ENTRY_SELECTORS = ("id", "paper_id", "pmid", "run_identifier", "extraction_mode")


def load_config(config_path):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise click.UsageError(f"Config '{config_path}' must be a YAML mapping.")
    steps = cfg.get("steps") or []
    unknown = [step for step in steps if step not in KNOWN_STEPS]
    if unknown:
        # A typo would otherwise silently skip the step.
        raise click.UsageError(
            f"Unknown step(s) {unknown} in '{config_path}'. Known steps: {list(KNOWN_STEPS)}"
        )
    return cfg


def _section(cfg: dict, name: str) -> dict:
    """A step's config section; an empty YAML section (`relevance:`) loads as None."""
    value = cfg.get(name)
    return value if isinstance(value, dict) else {}


def _with_default_selector(kwargs: dict, selectors: tuple, default: dict, step: str) -> dict:
    """Restrict a step to ``default`` unless the config already selects records."""
    if any(key in kwargs for key in selectors):
        return kwargs
    logger.info(f"[{step}] no record filter in config; defaulting to {default}")
    return {**kwargs, **default}


def _evaluation_filters(kwargs: dict, extraction_run_id: "int | None") -> dict:
    """Entry filters for the evaluation step.

    Without a filter the golden (manual) rows would be evaluated too, one LLM call each; after an
    extraction step in the same run only that run's entries (not every earlier run again).
    ``run_identifier`` in the config selects entries; run_evaluation calls that ``entry_run_identifier``
    because its own ``run_identifier`` names the evaluation run.
    """
    default = {"extraction_mode": ExtractionMode.LLM}
    if extraction_run_id is not None:
        default["run_identifier"] = extraction_run_id
    filters = _with_default_selector(kwargs, _ENTRY_SELECTORS, default, "evaluation")
    if "run_identifier" in filters:
        filters["entry_run_identifier"] = filters.pop("run_identifier")
    return filters


@click.group()
def cli():
    """Peptide Extractor CLI"""
    pass


@cli.command(name="run_pipeline")
@click.option(
    "-c",
    "--config",
    type=click.Path(exists=True),
    required=True,
    help="Path to the configuration YAML file.",
)
@click.option(
    "--log-to-file/--no-log-to-file",
    default=None,
    help="Store logs for each step in docs/logs/[step]/{run_identifier}.log",
)
def run_pipeline(config, log_to_file):
    """Run the peptide extraction pipeline based on a config file."""
    cfg = load_config(config)

    # Set up basic logging
    log_level = getattr(
        logging, str(cfg.get("log_level", "INFO")).upper(), logging.INFO
    )
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )

    # Determine whether file logging is enabled globally
    if log_to_file is None:
        global_log_to_file = bool(
            cfg.get("log_to_file", cfg.get("save_logs", cfg.get("file_logging", False)))
        )
    else:
        global_log_to_file = bool(log_to_file)

    def is_step_log_enabled(step_name: str) -> bool:
        step_cfg = _section(cfg, step_name)
        if isinstance(step_cfg, dict):
            for k in ("log_to_file", "save_logs", "file_logging"):
                if k in step_cfg:
                    return bool(step_cfg[k])
        return global_log_to_file

    ncbi_api_key = os.getenv("NCBI_API_KEY")
    open_alex_api_key = os.getenv("OPEN_ALEX_API_KEY")

    ncbi_provider = NCBIProvider(
        api_key=ncbi_api_key, batch_size=cfg.get("ncbi_batch_size", 100)
    )
    open_alex_provider = OpenAlexProvider(api_key=open_alex_api_key)

    steps = cfg.get("steps") or []
    logger.info(f"Loaded config from '{config}'. Steps to execute: {steps}")
    # step -> number of failed items; reported at the end and turned into exit code 1
    step_failures: dict[str, int] = {}
    extraction_run_id: "int | None" = None  # evaluation defaults to this run's entries

    if "search" in steps:
        search_cfg = _section(cfg, "search")
        run_identifier = search_cfg.get("run_identifier") or int(time.time())
        step_enabled = is_step_log_enabled("search")
        with step_logger("search", run_identifier, enabled=step_enabled):
            logger.info("Running query search...")
            queries = search_cfg.get("queries", [])
            db = search_cfg.get("db", "pmc")
            retrive_ncbi_by_query(
                ncbi_provider,
                db=db,
                query_list=queries,
                run_identifier=run_identifier,
                log_to_file=step_enabled,
                max_results=search_cfg.get("max_results"),
            )

    if "deduplicate" in steps:
        dd_cfg = _section(cfg, "deduplicate")
        run_identifier = dd_cfg.get("run_identifier") or int(time.time())
        step_enabled = is_step_log_enabled("deduplicate")
        with step_logger("deduplicate", run_identifier, enabled=step_enabled):
            logger.info("Deduplicating by DOI...")
            normalize = dd_cfg.get("normalize", True)
            remove_empty = dd_cfg.get("remove_empty", True)
            removed = deduplicate_by_doi(normalize=normalize, remove_empty=remove_empty)
            logger.info(f"Removed {removed} papers with duplicate doi")

    if "find_abstracts" in steps:
        fa_cfg = _section(cfg, "find_abstracts")
        run_identifier = fa_cfg.get("run_identifier") or int(time.time())
        step_enabled = is_step_log_enabled("find_abstracts")
        with step_logger("find_abstracts", run_identifier, enabled=step_enabled):
            logger.info("Finding missing abstracts...")
            find_abstracts_by_doi(open_alex_api_key)

    if "clean_empty" in steps:
        ce_cfg = _section(cfg, "clean_empty")
        run_identifier = ce_cfg.get("run_identifier") or int(time.time())
        step_enabled = is_step_log_enabled("clean_empty")
        with step_logger("clean_empty", run_identifier, enabled=step_enabled):
            logger.info("Removing papers with empty abstract or title...")
            removed = remove_empty_abstract_title_papers()
            logger.info(f"Removed {removed} papers with empty abstract or title")

    if "relevance" in steps:
        rel_cfg = _section(cfg, "relevance")
        run_identifier = rel_cfg.get("run_identifier") or int(time.time())
        step_enabled = is_step_log_enabled("relevance")
        retry_opts = {
            k: rel_cfg[k] for k in ("max_retries", "retry_delay") if k in rel_cfg
        }
        with step_logger("relevance", run_identifier, enabled=step_enabled):
            logger.info("Running relevance screening...")
            start_time = time.time()
            success, fails, identifier = run_bulk_relevance_screening(
                model_name=rel_cfg.get("model_name", "gemini-3.5-flash-lite"),
                provider=rel_cfg.get("provider", "google"),
                delay_seconds=rel_cfg.get("delay_seconds", 3),
                batch_size=rel_cfg.get("batch_size", 50),
                run_identifier=run_identifier,
                log_to_file=step_enabled,
                base_url=rel_cfg.get("base_url"),
                **retry_opts,
                # Without a filter every paper (also already screened ones) would be re-screened.
                **_with_default_selector(
                    dict(rel_cfg.get("kwargs") or {}),
                    _PAPER_SELECTORS,
                    {"status": PaperStatus.NOT_PROCESSED},
                    "relevance",
                ),
            )
            end_time = time.time()
            logger.info(
                f"Relevance: {len(success)} papers screened, {len(fails)} failed, "
                f"Identifier: {identifier}, Time: {end_time - start_time:.1f}s"
            )
            if fails:
                step_failures["relevance"] = len(fails)

    if "fetch_fulltext" in steps or "fetch" in steps:
        ft_cfg = _section(cfg, "fetch") or _section(cfg, "fetch_fulltext")
        run_identifier = ft_cfg.get("run_identifier") or int(time.time())
        step_enabled = is_step_log_enabled("fetch") or is_step_log_enabled("fetch_fulltext")
        retry_opts = {
            k: ft_cfg[k] for k in ("max_retries", "retry_delay") if k in ft_cfg
        }
        fetch_kwargs = _with_default_selector(
            dict(ft_cfg.get("kwargs") or {}),
            _PAPER_SELECTORS,
            {"status": PaperStatus.USABLE},
            "fetch",
        )
        if "content_format" in ft_cfg:
            fetch_kwargs.setdefault("content_format", ft_cfg["content_format"])
        elif "format" in ft_cfg:
            fetch_kwargs.setdefault("content_format", ft_cfg["format"])
        if "skip_existing_content" in ft_cfg:
            fetch_kwargs.setdefault("skip_existing_content", ft_cfg["skip_existing_content"])
        with step_logger("fetch", run_identifier, enabled=step_enabled):
            logger.info("Fetching fulltexts...")
            success, fails, identifier = fetch_paper_fulltexts(
                ncbi_provider=ncbi_provider,
                open_alex_provider=open_alex_provider,
                run_identifier=run_identifier,
                log_to_file=step_enabled,
                **retry_opts,
                **fetch_kwargs,
            )
            logger.info(
                f"Fetch Fulltext Success: {success}, Fails: {fails}, Identifier: {identifier}"
            )
            if fails:
                step_failures["fetch_fulltext"] = len(fails) if isinstance(fails, (list, tuple, set)) else int(fails)

    if "extraction" in steps:
        ext_cfg = _section(cfg, "extraction")
        run_identifier = ext_cfg.get("run_identifier") or int(time.time())
        step_enabled = is_step_log_enabled("extraction")
        retry_opts = {
            k: ext_cfg[k] for k in ("max_retries", "retry_delay") if k in ext_cfg
        }
        ext_kwargs = _with_default_selector(
            dict(ext_cfg.get("kwargs") or {}),
            _PAPER_SELECTORS,
            {"status": PaperStatus.USABLE},
            "extraction",
        )
        for opt in (
            "content_format",
            "pass_pdf_directly",
            "tables_as_images",
            "images_as_images",
            "table_image_layout",
            "factored_extraction",
            "table_provider",
            "table_model_name",
            "agentic",
            "reviewer_provider",
            "reviewer_model_name",
            "max_refinement_rounds",
            "peptideminer_protocol",
            "hybrid_protocol",
            "agentic_config",
            "skip_extracted",
        ):
            if opt in ext_cfg:
                ext_kwargs.setdefault(opt, ext_cfg[opt])
        if isinstance(ext_kwargs.get("agentic_config"), dict):
            from peptide_extractor.agentic.schemas import AgenticExtractionConfig

            ext_kwargs["agentic_config"] = AgenticExtractionConfig(
                **{
                    "provider": ext_cfg.get("provider", "google"),
                    "model_name": ext_cfg.get("model_name", "gemini-3.5-flash-lite"),
                    **ext_kwargs["agentic_config"],
                }
            )
        with step_logger("extraction", run_identifier, enabled=step_enabled):
            logger.info("Running extraction...")
            start_time = time.time()
            fails, identifier = run_peptide_extraction(
                provider=ext_cfg.get("provider", "google"),
                model_name=ext_cfg.get("model_name", "gemini-3.5-flash-lite"),
                delay_seconds=ext_cfg.get("delay_seconds", 4),
                run_identifier=run_identifier,
                log_to_file=step_enabled,
                **retry_opts,
                **ext_kwargs,
            )
            end_time = time.time()
            logger.info(
                f"Extraction failed for papers with IDs: {fails}, Identifier: {identifier}, Time: {end_time - start_time}"
            )
            extraction_run_id = identifier
            if fails:
                step_failures["extraction"] = len(fails)

    if "evaluation" in steps:
        eval_cfg = _section(cfg, "evaluation")
        run_identifier = eval_cfg.get("run_identifier") or int(time.time())
        step_enabled = is_step_log_enabled("evaluation")
        retry_opts = {
            k: eval_cfg[k] for k in ("max_retries", "retry_delay") if k in eval_cfg
        }
        with step_logger("evaluation", run_identifier, enabled=step_enabled):
            logger.info("Running evaluation...")
            start_time = time.time()
            fails, identifier = run_evaluation(
                run_identifier=run_identifier,
                log_to_file=step_enabled,
                provider=eval_cfg.get("provider"),
                model_name=eval_cfg.get("model_name"),
                base_url=eval_cfg.get("base_url"),
                **retry_opts,
                **_evaluation_filters(dict(eval_cfg.get("kwargs") or {}), extraction_run_id),
            )
            end_time = time.time()
            logger.info(
                f"Evaluation failed for peptide entries with IDs: {fails}, Identifier: {identifier}, Time: {end_time - start_time}"
            )
            if fails:
                step_failures["evaluation"] = len(fails)

    if "visualization" in steps:
        viz_cfg = _section(cfg, "visualization")
        viz_run_id = viz_cfg.get("run_identifier") or int(time.time())
        step_enabled = is_step_log_enabled("visualization")
        with step_logger("visualization", viz_run_id, enabled=step_enabled):
            logger.info("Running visualization...")
            start_time = time.time()
            results, identifier = run_visualization(
                operations=viz_cfg.get("operations", []),
                model=viz_cfg.get("model") or viz_cfg.get("data_type"),
                output_dir=viz_cfg.get("output_dir"),
                save=viz_cfg.get("save", True),
                show=viz_cfg.get("show", False),
                file_format=viz_cfg.get("file_format", "png"),
                dpi=viz_cfg.get("dpi", 150),
                limit=viz_cfg.get("limit"),
                offset=viz_cfg.get("offset", 0),
                plot_kwargs=viz_cfg.get("plot_kwargs"),
                viz_run_identifier=viz_run_id,
                log_to_file=step_enabled,
                **(viz_cfg.get("kwargs") or {}),
            )
            end_time = time.time()
            logger.info(
                f"Visualization generated {len(results)} diagrams, Identifier: {identifier}, Time: {end_time - start_time}"
            )

    if step_failures:
        summary = ", ".join(f"{step}: {n} failed" for step, n in step_failures.items())
        logger.error(f"Pipeline finished with failures ({summary}); see the step logs above.")
        raise SystemExit(1)
    logger.info("Pipeline finished without failures.")


@cli.command(name="visualize")
@click.option(
    "-m",
    "--model",
    required=True,
    help="Target DB table/model name (e.g. peptide_entry, extraction_evaluation, paper_relevance, paper_metadata).",
)
@click.option(
    "-o",
    "--operation",
    "operations",
    multiple=True,
    required=True,
    type=click.Choice([op.value for op in VisualizationOperation], case_sensitive=False),
    help="Visualization operation(s) to run. Can be specified multiple times.",
)
@click.option(
    "--run-id",
    "run_ids",
    multiple=True,
    type=int,
    help="Optional run_identifier(s) to filter records.",
)
@click.option(
    "--output-dir",
    type=click.Path(),
    default=None,
    help="Directory to save generated diagrams.",
)
@click.option(
    "--format",
    "file_format",
    default="png",
    show_default=True,
    help="Output image format.",
)
@click.option("--show/--no-show", default=False, help="Display plots interactively.")
def visualize_cmd(model, operations, run_ids, output_dir, file_format, show):
    """Generate visualizations from database records."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )
    db_kwargs = {}
    if run_ids:
        db_kwargs["run_identifier"] = list(run_ids) if len(run_ids) > 1 else run_ids[0]

    results, identifier = run_visualization(
        operations=list(operations),
        model=model,
        output_dir=output_dir,
        save=True,
        show=show,
        file_format=file_format,
        **db_kwargs,
    )
    for op, res in results.items():
        click.echo(f"[{op.value}] records={res.record_count} -> {res.output_path}")


from peptide_extractor.experiments.cli import experiment  # noqa: E402

cli.add_command(experiment)

if __name__ == "__main__":
    cli()
