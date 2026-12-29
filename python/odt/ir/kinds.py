"""The graph kinds of a program IR (a graph's kind is its ``type`` attribute).

Builders write these attributes and ``validate`` checks them, so the tables here
are the one place both sides read. Module graphs (``<p>/<model>/<module>``) carry
torch2ir's module types and are not listed: they are found through the model.
"""

import re

PROGRAM = "program"
MODULE = "module"
QUANT = "quant"
LOSS = "loss"
OPTIMIZER = "optimizer"
DATASET = "dataset"
LOOP = "loop"

REQUIRED: dict[str, frozenset[str]] = {
    PROGRAM: frozenset(
        {"name", "model", "loss", "optimizer", "data", "loop", "quant", "seed"}
    ),
    MODULE: frozenset({"order"}),
    QUANT: frozenset({"objects", "default"}),
    LOSS: frozenset({"fn", "backward_reduction", "model"}),
    OPTIMIZER: frozenset(
        {
            "algorithm",
            "model",
            "lr",
            "momentum",
            "weight_decay",
            "state_q",
            "update_math",
            "write_back_rounding",
        }
    ),
    DATASET: frozenset({"item_shape", "labels", "splits"}),
    # eval and test are optional: a builder stores no value instead of None
    LOOP: frozenset({"kind", "train", "stop_on_non_finite_loss"}),
}

# what a part's nested values and kind-specific options need; validate checks them
# so a reader of a validated IR never meets a missing value
LABELS_REQUIRED = frozenset({"given", "as", "classes"})
SPLIT_REQUIRED = frozenset({"batch", "shuffle", "reshuffle_per_epoch", "drop_last"})
INIT_REQUIRED = frozenset({"source", "key_index"})
INIT_SOURCES = ("keep", "init")
REDUCTIONS = ("mean", "sum")  # loss backward_reduction: reduction_t MEAN, SUM

# attribute -> kind of the graph its key string must name
REFERENCES: dict[str, dict[str, str]] = {
    PROGRAM: {
        "model": MODULE,
        "loss": LOSS,
        "optimizer": OPTIMIZER,
        "data": DATASET,
        "loop": LOOP,
        "quant": QUANT,
    },
    LOSS: {"model": MODULE},
    OPTIMIZER: {"model": MODULE},
}

# attributes holding a split reference "<p>/data:<split>"
SPLIT_REFERENCES: dict[str, tuple[str, ...]] = {
    LOOP: ("train", "eval", "test"),
}

CROSS_ENTROPY = "cross_entropy"
# the `origin` of the Softmax node the loss builder appends to the model
LOSS_ORIGIN = "loss"
# that node's name and its module graph's last key segment
LOSS_SOFTMAX = "loss_softmax"

# values of the part attributes the builders write and ir2c reads
EPOCH_LOOP = "epoch"  # loop.kind
FINETUNE_LOOP = "finetune"  # loop.kind
SGD = "sgd"  # optimizer.algorithm
CLASS_INDEX = "class_index"  # dataset labels.given: one int class per item
ONE_HOT = "one_hot"  # dataset labels.as: the C side trains on one-hot rows
FLOAT32 = "FLOAT32"  # quant default, optimizer state_q and update_math
SR_HALF_AWAY = "SR_HALF_AWAY"  # the C optimizers' write-back rounding default

# the quant part's objects and a module's quant annotation (spec 4.2): an object is a
# storage format the annotations name; v1 has packed symmetric (SYM) objects only
GEMM_TYPES = ("conv1d", "linear")  # the module types a quant annotation may sit on
SYM = "SYM"  # quant object kind
QUANT_OBJECT_REQUIRED = frozenset({"kind"})
QUANT_KIND_REQUIRED: dict[str, frozenset[str]] = {SYM: frozenset({"bits", "rounding"})}
# SYM needs 2 bits for a grid (qMax = 2^(bits-1) - 1); its one forward, SYM_INT32, caps the
# operand at 12 bits (an int32 accumulator)
SYM_BITS = (2, 12)
# the object's rounding requantizes the parameters at Init, where no rng stream exists, so a
# stochastic mode would stop the program; the optimizer's write-back rounding is its own
SYM_ROUNDINGS = ("HALF_AWAY", "HALF_EVEN")
SYM_DEFAULT_ROUNDING = "HALF_AWAY"  # b.sym's default; its object name carries no suffix
# a module's quant: its forward arithmetic, the objects its weight (and bias, when it has
# one) are stored in, and the storage of its wires and parameter grads
NODE_QUANT_REQUIRED = frozenset({"forward_math", "weight", "wires", "grads"})
SYM_INT32 = "SYM_INT32"  # quant forward_math: the SYM_INT32 arithmetic
F32 = "f32"  # quant wires and grads: FLOAT32 storage

# a loop kind's options (section 6)
LOOP_KIND_REQUIRED: dict[str, frozenset[str]] = {
    EPOCH_LOOP: frozenset({"epochs"}),
    FINETUNE_LOOP: frozenset({"stages"}),
}
# one stage of a finetune loop: its epochs and the model nodes it trains frozen
STAGE_REQUIRED = frozenset({"epochs", "freeze"})

# C17 and C23 keywords; no C standard is pinned, and gcc 15 defaults to C23
C_KEYWORDS = frozenset(
    """
    auto break case char const continue default do double else enum extern float
    for goto if inline int long register restrict return short signed sizeof
    static struct switch typedef union unsigned void volatile while _Alignas
    _Alignof _Atomic _Bool _Complex _Generic _Imaginary _Noreturn _Static_assert
    _Thread_local alignas alignof bool constexpr false nullptr static_assert
    thread_local true typeof typeof_unqual _BitInt _Decimal32 _Decimal64
    _Decimal128
    """.split()
)

_C_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


# Stems a program name must not take: ir2c names its C symbols <p>_t, <p>Data_t and
# <p>Init/Train/Evaluate/Predict/Free/OneHotLabels, so a stem X with a framework typedef
# X_t (or XData_t) or a framework function XInit, XFree, ... would clash. Taken from
# src/**/include/*.h with:
#   typedefs: every typedef'd <X>_t (struct, enum, plain and function-pointer typedefs),
#     and <X> of every <X>Data_t
#   functions: every `<X>(Init|Train|Evaluate|Predict|Free|OneHotLabels)(`
# python/tests/ir/test_ir.py re-derives the list and fails when it drifts.
FRAMEWORK_STEMS = frozenset(
    """
    adamW adaptiveAvgPool1dConfig adaptiveAvgPool1dInit adaptiveAvgPool1dLayer
    adaptiveWindow1d addConfig addLayer arithmetic arithmeticType asymQConfig
    avgPool1dConfig avgPool1dInit avgPool1dLayer backwardFn batch batchNorm1dConfig
    batchNorm1dInit batchNorm1dLayer batchView bernoulliFillMaskFn bfpGroupRange
    bfpQConfig bfpQr bfpRawContract bfpRawQConfig bfpRowCursor bfpScalar
    bfpShiftRounding bias bnMomentumMode bsScheduler bsSchedulerType calcOutputShapeFn
    calculateGradsFn classificationReport clsPosEmbedConfig clsPosEmbedInit
    clsPosEmbedLayer computeLrFn computeMeanDivisorFn computeMeanScaleFn conv1dConfig
    conv1dInit conv1dLayer conv1dTransposedConfig conv1dTransposedInit
    conv1dTransposedLayer conv1dWeightNorm conv2dConfig conv2dInit conv2dLayer
    convTransposeTap conversionFunction cosineAnnealingLr csv csvData dataEntry
    dataLoader dataStorage dataset distribution distributionType dropoutConfig
    dropoutLayer dtype epochCallbackFn epochInfo epochStats exemplarBuffer exponentialBs
    exponentialLr flattenLayer floatElementArithmeticFunc forwardFn geluConfig geluLayer
    gemmOperand getBatchFn getLrFn getSampleFn globalAvgPool2dConfig
    globalAvgPool2dLayer grad graphBuilder groupNormConfig groupNormInit groupNormLayer
    inferenceStats inferenceWithLossFn initScheme kernel kernel2d lastStepConfig
    lastStepLayer layer layerConfig layerExec layerFunctions layerNormConfig
    layerNormInit layerNormLayer layerQuant layerType linearConfig linearInit
    linearLayer linearWarmupLr lossBwdFn lossBwdScratchFn lossConfig lossFuncType
    lossFunctions lossFwdFn lossFwdScratchFn lrScheduler lrSchedulerFunctions
    lrSchedulerType maxPool1dConfig maxPool1dInit maxPool1dLayer mhaConfig mhaInit
    mhaLayer model momentumFold nonFloat32FieldFn npyHeader odtEvent odtHookFn odtScale
    odtScaleRound odtScratch opArm opBackwardFn opBackwardScratchFn opBind opDesc
    opForwardFn opForwardScratchFn opFunctions opKernelFn opMode opReads opShapeFn
    opSpec opStageKind optimImpl optimizer optimizerFunctions optimizerType outputMode
    paddingType pairwiseSumFloat32 paramRef paramRole paramSelectFn paramVisitFn
    parameter ppcaReplay ppcaReplayConfig ppcaReplaySet ppcaWorkspace
    ppcaWorkspaceLayout qtype quantLayer quantization quantizationConfig reduction
    relu6Layer reluConfig reluLayer rematArena rematBeginFn rematBfpGroups rematCheck
    rematDeinitFn rematDoneFn rematEndFn rematHeap rematMode rematNextFn rematNodeOps
    rematOperand rematOperands rematPlan rematPlanPolicy rematPlanSpec rematProgram
    rematRange rematReport rematResolve rematScheduler rematSchedulerFunctions
    rematSchedulerType rematStep rematStepKind rematWalk rematWire rematWireFact
    rematWireKind rematWireTable replayLoaderConfig replayMode rngKey rngStream
    roundingMode sample selectTokenConfig selectTokenLayer setLrFn sgd shape
    softmaxConfig softmaxLayer sparsity sparsityType stateDictBuffers stateDictEntry
    states stepBs stepFn stepLr symAccumSite symCodeDomain symGridBounds symGroupCursor
    symGroupFold symGroupRowPiece symGroupRowWalk symGroupedWeight symInt32QConfig
    symQConfig tensor tensorArray tensorRecordHeader traceSink trainable trainingCall
    trainingRng trainingRunOptions trainingRunResult trainingStats transformFn
    validateRandom warmupCosineLr weightInit windowGeometry1d windowGeometry2d
    windowSlice1d windowSlice2d zeroFn
    """.split()
)

# the C library's <X>_t typedefs the generated files can see (stddef, stdint, stdlib,
# stdio, time)
C_LIBRARY_STEMS = frozenset(
    """
    size ssize ptrdiff wchar max_align div ldiv lldiv fpos time clock off mbstate
    int8 int16 int32 int64 uint8 uint16 uint32 uint64 intptr uintptr intmax uintmax
    int_least8 int_least16 int_least32 int_least64 uint_least8 uint_least16
    uint_least32 uint_least64 int_fast8 int_fast16 int_fast32 int_fast64
    uint_fast8 uint_fast16 uint_fast32 uint_fast64
    """.split()
)


def program_name_problem(name: str) -> str | None:
    """Why ``name`` cannot name a program (it prefixes every generated C symbol),
    or None when it can."""
    if problem := c_name_problem(name):
        return problem
    if name in FRAMEWORK_STEMS or name in C_LIBRARY_STEMS:
        return (
            f"{name!r} would make ir2c's {name}_t or {name}Init clash with a C framework "
            "or library name"
        )
    return None


def c_name_problem(name: str) -> str | None:
    """Why ``name`` cannot prefix generated C symbols, or None when it can."""
    if not _C_IDENTIFIER.fullmatch(name):
        return f"{name!r} is not a C identifier"
    if name in C_KEYWORDS:
        return f"{name!r} is a C keyword"
    return None
