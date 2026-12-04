from dataclasses import dataclass


@dataclass(frozen=True)
class BudgetResult:
    method: str
    budget: int
    iqm: float
    lower: float | None = None
    upper: float | None = None


@dataclass(frozen=True)
class AblationResult:
    name: str
    iqm: float
    lower: float
    upper: float


@dataclass(frozen=True)
class EngineResult:
    engine: str
    in_domain: float
    out_of_domain: float
    none: float


@dataclass(frozen=True)
class CostResult:
    method: str
    pretraining_gpu_hours: float
    trainable_millions: float
    frozen_millions: float
    downstream_gpu_hours: float


BUDGET_RESULTS = (
    BudgetResult("behavior_cloning", 10, 0.027),
    BudgetResult("behavior_cloning", 25, 0.065),
    BudgetResult("behavior_cloning", 50, 0.115),
    BudgetResult("behavior_cloning", 100, 0.151),
    BudgetResult("behavior_cloning", 200, 0.198),
    BudgetResult("vjepa_frozen", 10, 0.052),
    BudgetResult("vjepa_frozen", 25, 0.106),
    BudgetResult("vjepa_frozen", 50, 0.162),
    BudgetResult("vjepa_frozen", 100, 0.261),
    BudgetResult("vjepa_frozen", 200, 0.298),
    BudgetResult("surgvista_frozen", 10, 0.054),
    BudgetResult("surgvista_frozen", 25, 0.118),
    BudgetResult("surgvista_frozen", 50, 0.221),
    BudgetResult("surgvista_frozen", 100, 0.326),
    BudgetResult("surgvista_frozen", 200, 0.376),
    BudgetResult("dreamer_class", 10, 0.059),
    BudgetResult("dreamer_class", 25, 0.125),
    BudgetResult("dreamer_class", 50, 0.202),
    BudgetResult("dreamer_class", 100, 0.258),
    BudgetResult("dreamer_class", 200, 0.325),
    BudgetResult("tdmpc2_class", 10, 0.062),
    BudgetResult("tdmpc2_class", 25, 0.160),
    BudgetResult("tdmpc2_class", 50, 0.226),
    BudgetResult("tdmpc2_class", 100, 0.295),
    BudgetResult("tdmpc2_class", 200, 0.350),
    BudgetResult("dex", 10, 0.144),
    BudgetResult("dex", 25, 0.359),
    BudgetResult("dex", 50, 0.544),
    BudgetResult("dex", 100, 0.749),
    BudgetResult("dex", 200, 0.812),
    BudgetResult("latent_actions", 10, 0.170),
    BudgetResult("latent_actions", 25, 0.368),
    BudgetResult("latent_actions", 50, 0.498),
    BudgetResult("latent_actions", 100, 0.637),
    BudgetResult("latent_actions", 200, 0.658),
    BudgetResult("dsp", 10, 0.216),
    BudgetResult("dsp", 25, 0.465),
    BudgetResult("dsp", 50, 0.693),
    BudgetResult("dsp", 100, 0.849),
    BudgetResult("dsp", 200, 0.910),
    BudgetResult("surgdreamer", 10, 0.425),
    BudgetResult("surgdreamer", 25, 0.745),
    BudgetResult("surgdreamer", 50, 0.804),
    BudgetResult("surgdreamer", 100, 0.806),
    BudgetResult("surgdreamer", 200, 0.785),
)

ABLATION_RESULTS = (
    AblationResult("full", 0.745, 0.725, 0.760),
    AblationResult("no_entropy", 0.677, 0.648, 0.702),
    AblationResult("continuous", 0.650, 0.627, 0.672),
    AblationResult("pixel_decoder", 0.638, 0.621, 0.652),
    AblationResult("no_imagination", 0.563, 0.541, 0.585),
    AblationResult("no_rcm", 0.481, 0.456, 0.507),
    AblationResult("no_rcm_no_imagination", 0.349, 0.329, 0.369),
    AblationResult("no_pretraining", 0.152, 0.138, 0.168),
)

ENGINE_RESULTS = (
    EngineResult("SurRoL", 0.745, 0.425, 0.166),
    EngineResult("LapGym", 0.562, 0.375, 0.146),
    EngineResult("ORBIT-Surgical", 0.659, 0.399, 0.161),
)

COST_RESULTS = (
    CostResult("SurgVISTA frozen", 0.0, 12.0, 121.0, 0.4),
    CostResult("Latent actions", 1096.0, 198.0, 307.0, 3.4),
    CostResult("SurgDreamer", 1180.0, 214.0, 307.0, 3.1),
    CostResult("pixel decoder", 2640.0, 391.0, 307.0, 4.6),
    CostResult("DEX", 0.0, 9.0, 0.0, 5.8),
    CostResult("DSP", 0.0, 34.0, 0.0, 7.4),
)


def result(method: str, budget: int) -> BudgetResult:
    for row in BUDGET_RESULTS:
        if row.method == method and row.budget == budget:
            return row
    raise KeyError((method, budget))


def ablation(name: str) -> AblationResult:
    for row in ABLATION_RESULTS:
        if row.name == name:
            return row
    raise KeyError(name)


def engine(name: str) -> EngineResult:
    for row in ENGINE_RESULTS:
        if row.engine == name:
            return row
    raise KeyError(name)


def cost(method: str) -> CostResult:
    for row in COST_RESULTS:
        if row.method == method:
            return row
    raise KeyError(method)
