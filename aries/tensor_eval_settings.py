from dataclasses import dataclass

try:
    import opt_einsum as oe
except ImportError:
    oe = None


@dataclass(frozen=True)
class TensorEvalSettings:
    einsum_engine: str = "auto"
    cache_einsum_path: bool = True
    evaluation_strategy: str = "einsum"

    def __post_init__(self):
        if self.einsum_engine not in {"auto", "numpy", "opt_einsum"}:
            raise ValueError(
                "einsum_engine must be one of 'auto', 'numpy', or 'opt_einsum'"
            )
        if self.evaluation_strategy not in {"einsum", "einsum_dag"}:
            raise ValueError(
                "evaluation_strategy must be one of 'einsum' or 'einsum_dag'"
            )

    def resolved_einsum_engine(self):
        if self.einsum_engine == "auto":
            return "opt_einsum" if oe is not None else "numpy"
        if self.einsum_engine == "opt_einsum" and oe is None:
            raise RuntimeError("opt_einsum was requested but is not installed; run pip install '.[symbolic]'")
        return self.einsum_engine
