"""The rules for IR names that become C names, and the tables they check against.

A program name prefixes every symbol of ir2c's ``<p>.h`` and ``<p>.c`` and names those
files; split and quant object names become struct fields, node names the stems of
file-scope identifiers. Each must mean in C what ir2c means by it in the translation
unit the generated files share with the C library and the framework headers: no keyword,
no reserved identifier, no macro or enum constant those headers or the framework's build
define, and for a program no framework typedef stem or tag, no framework or C library
header's file name and no macro of every program's header that these tables hold. The C
library part comes twice: ISO C's names in the tables here, and what the headers declare
beyond them in the compilers' default modes on the supported platforms in
``odt.ir.sysnames``, checked after them. validate and the builder refuse a name that
breaks one of these; the clashes between programs, and between a loop kind's macros and
these tables, are validate's (``odt.ir.header_names``).
"""

import re

from . import sysnames

# C17 and C23 keywords, and asm, which gcc and clang take as one in their GNU modes, the
# default ones; no C standard is pinned, and gcc 15 defaults to C23
C_KEYWORDS = frozenset(
    """
    asm auto break case char const continue default do double else enum extern float
    for goto if inline int long register restrict return short signed sizeof
    static struct switch typedef union unsigned void volatile while _Alignas
    _Alignof _Atomic _Bool _Complex _Generic _Imaginary _Noreturn _Static_assert
    _Thread_local alignas alignof bool constexpr false nullptr static_assert
    thread_local true typeof typeof_unqual _BitInt _Decimal32 _Decimal64
    _Decimal128
    """.split()
)

_C_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


# Stems a program name must not take against the framework (the clashes between programs
# are odt.ir.header_names'): a stem X with a framework typedef X_t (or XData_t) or a
# framework function XInit, XFree, ... (or XOneHotLabels, a static of <p>.c) would clash
# with ir2c's <p>_t, <p>Data_t and <p>Init/Train/Evaluate/Predict/Free/OneHotLabels. Taken
# from src/**/include/*.h with:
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
# stdio); time_t and clock_t come through <sys/types.h> in the compilers' default modes,
# <time.h> itself is not included (sysnames holds sys/types.h's others)
C_LIBRARY_STEMS = frozenset(
    """
    size ssize ptrdiff wchar max_align div ldiv lldiv fpos time clock off mbstate
    int8 int16 int32 int64 uint8 uint16 uint32 uint64 intptr uintptr intmax uintmax
    int_least8 int_least16 int_least32 int_least64 uint_least8 uint_least16
    uint_least32 uint_least64 int_fast8 int_fast16 int_fast32 int_fast64
    uint_fast8 uint_fast16 uint_fast32 uint_fast64
    """.split()
)

# The framework headers' file names without .h, in lower case: ir2c writes <p>.h, and
# with the framework's include directories on the path an #include of either file can
# find the other; the file systems of macOS and Windows ignore case. Taken from the
# file names of src/**/include/*.h; python/tests/ir/test_ir.py re-derives the list.
FRAMEWORK_HEADERS = frozenset(
    """
    adamw adamwapi adaptiveavgpool1d adaptivepool1dapi adaptivewindow1d add addapi
    addlayer arithmetic arithmetictype attentionkernel avgpool1d axpby batchnorm1d
    batchnorm1dapi batchview bernoulli bfpkernelsupport bfpsoftmaxexp bsscheduler
    calculategradssequential checkedsize clsposembed clsposembedapi codewire common
    comparison conv1d conv1dapi conv1dkernel conv1dtransposed conv1dtransposedapi
    conv1dweightnorm conv2d conv2dapi conv2dgradkernel conv2dkernel
    convtranspose1dkernel crossentropy csvhelper dataloader dataloaderapi dataset
    datastorage deserialize distributions div dropout dropoutapi dtypes dyadicscale
    executeop exemplarbuffer flatten flattenapi gelu geluapi gemmfloat32 globalavgpool2d
    globalpool2dapi groupnorm groupnormapi inferenceapi jacobieig kernel laststep
    laststepapi layer layercommon layerconfigaccess layerexec layernorm layernormapi
    layerquant layerweightsapi layerwireguards linear linearapi lossfunction losstype
    lrscheduler matmul matmulreference maxpool1d memprofile minmax model modelgraphapi
    modelvalidationapi mse mul multiheadattention multiheadattentionapi normconfigguard
    normparamfactory npyloader npyloaderapi odthook optable optimizer optimizerapi
    optimizerkeys pairwisesum parameterwalk pointwisefused pool1dapi poolsymguard
    ppcareplay ppcareplayapi ppcareplayserialize quantization quantizationapi
    quantizationlayer quantlayerapi reduce relu reluapi rematcheck rematplan
    rematscheduler rematscratch rng rounding rowbroadcast scalecanon scratch selecttoken
    selecttokenapi serialize serialwire sgd sgdapi slidingwindow1d slidingwindow2d
    softmax softmaxapi softmaxrowfloat32 square stackgather statedictapi storageapi sub
    symaccumguard symgridbounds symgroupcursor symgroupedweight symgroupfold tensor
    tensorapi tensorconversion tensorrecord tensorrows traceapi trainingbatchdefault
    trainingcall trainingepochdefault trainingloopapi updateop
    """.split()
)

# Every #define (object- or function-like, include guards too) and every enum constant
# of src/**/include/*.h, the names <p>.h sees through its includes: the preprocessor
# would rewrite a generated name equal to a macro, and ir2c's macro <P>_<suffix> would
# rewrite a framework name it equals (STEP_LR, an lrSchedulerType_t constant). An IR
# name equal to an enum constant is refused as well; none needs to be one.
# python/tests/ir/test_ir.py re-derives the list and fails when it drifts.
FRAMEWORK_CONSTANTS = frozenset(
    """
    ADAM_W ADAM_W_API_H ADAM_W_H ADAPTIVE_AVGPOOL1D ADAPTIVE_POOL1D_API_H ADD ARITH_BFP
    ARITH_FLOAT32 ARITH_SYM_INT32 ARITH_TYPE_COUNT ASYM AVGPOOL1D BATCHNORM1D
    BATCH_VIEW_MAX_RANK BERNOULLI_H BFP BFP_KERNEL_SUPPORT_H BFP_NO_LIVE_EXP BFP_RAW
    BFP_RAW_BACKWARD_ACC BFP_RAW_BACKWARD_DX BFP_RAW_FORWARD BFP_RAW_NONE
    BFP_SHIFT_HALF_AWAY BFP_SHIFT_SR BFP_SHIFT_TRUNC BFP_SOFTMAX_A
    BFP_SOFTMAX_EXP_FRAC_BITS BFP_SOFTMAX_EXP_H BFP_SOFTMAX_QB BFP_SOFTMAX_QC
    BFP_SOFTMAX_QE_MAX BFP_SOFTMAX_QFLOOR BFP_SOFTMAX_QLN2 BFP_SOFTMAX_RAW_FRAC_BITS
    BFP_SOFTMAX_ZMAX BFP_WALK_NOINLINE BIAS_DEFAULT BIAS_FALSE BIAS_TRUE
    BN_MOMENTUM_CUMULATIVE BN_MOMENTUM_DEFAULT BN_MOMENTUM_VALUE BOOL BS_SCHEDULER_H
    CALCULATE_GRADS_SEQUENTIAL_H CAUSAL CLS_POS_EMBED CONV1D CONV1DAPI_H
    CONV1D_TRANSPOSED CONV1D_TRANSPOSED_API_H CONV2D CONV2DAPI_H COSINE_ANNEALING_LR
    CROSSENTROPY_H CROSS_ENTROPY CSVHELPER_H DATALOADERAPI_H DATALOADER_H DATASET_H
    DESERIALIZE_H DLEVEL DROPOUT ELASTIC_AI_RUNTIME_ENV5_DTYPES_H ENV5_RUNTIME_ADD_H
    ENV5_RUNTIME_ARITHMETIC_TYPE_H ENV5_RUNTIME_COMPARISONS_H ENV5_RUNTIME_DATASTORAGE_H
    ENV5_RUNTIME_DIV_H ENV5_RUNTIME_EXECUTE_OP_H ENV5_RUNTIME_LINEAR_H
    ENV5_RUNTIME_MATMUL_H ENV5_RUNTIME_MUL_H ENV5_RUNTIME_PAIRWISE_SUM_H
    ENV5_RUNTIME_QUANTIZATION_H ENV5_RUNTIME_REDUCE_H ENV5_RUNTIME_RELU_H
    ENV5_RUNTIME_SOFTMAX_H ENV5_RUNTIME_SQUARE_H ENV5_RUNTIME_SUB_H
    ENV5_RUNTIME_TENSOR_MATH_H EXECUTE_OP_MAX_INPUTS EXPLICIT EXPONENTIAL_BS
    EXPONENTIAL_LR FLATTEN FLOAT32 FLOAT_32 GELU GEMM_FLOAT32_KC GEMM_FLOAT32_MR
    GEMM_FLOAT32_NC GEMM_FLOAT32_NR GLOBAL_AVGPOOL2D GLOBAL_POOL2D_API_H GRAPH_INPUT
    GROUPNORM HALF_AWAY HALF_EVEN INFERENCE_H INIT_DEFAULT INIT_KAIMING_UNIFORM
    INIT_TRUNC_NORMAL INIT_XAVIER_UNIFORM INT32 INT_32 KAIMING_NORMAL KAIMING_UNIFORM
    LAST_STEP LAYERNORM LAYER_COMMON_H LAYER_QUANT_H LAYER_TYPE_COUNT
    LAYER_WEIGHTS_API_H LINEAR LINEAR_WARMUP_LR LOSSFUNCTION_H LOSSTYPE_H LR_SCHEDULER_H
    MAXPOOL1D MAX_ROW_SIZE MEM_PROFILE_H MFOLD_B MFOLD_OFF MINMAX_H MODELSTORAGE_H
    MODEL_CHAIN MODEL_MAX_ARITY MSE MSE_H MULTI_HEAD_ATTENTION NORMAL NPYLOADERAPI_H
    NPYLOADER_H NPY_MAX_DIMS NPY_MAX_HEADER_BYTES ODTS_TENSOR_RECORD_MAX_RANK
    ODTS_TENSOR_RECORD_VERSION ODT_ADAPTIVE_AVG_POOL_1D_H ODT_ADAPTIVE_WINDOW_1D_H
    ODT_ADD_API_H ODT_ADD_LAYER_H ODT_ATTENTION_KERNEL_H ODT_AVG_POOL_1D_H ODT_AXPBY_H
    ODT_BATCHNORM1D_API_H ODT_BATCHNORM1D_H ODT_BATCH_VIEW_H ODT_CHECKED_SIZE_H
    ODT_CLS_POS_EMBED_API_H ODT_CLS_POS_EMBED_H ODT_CODE_WIRE_H ODT_COMMON_H
    ODT_CONV1D_H ODT_CONV1D_KERNEL_H ODT_CONV1D_TRANSPOSED_H ODT_CONV1D_WEIGHT_NORM_H
    ODT_CONV2D_GRAD_KERNEL_H ODT_CONV2D_H ODT_CONV2D_KERNEL_H ODT_CONVERSION_CHUNK_ELEMS
    ODT_CONV_TRANSPOSE_1D_KERNEL_H ODT_DISTRIBUTIONS_H ODT_DROPOUT_API_H ODT_DROPOUT_H
    ODT_DYADIC_SCALE_H ODT_EVENT_BACKWARD_BEGIN ODT_EVENT_BACKWARD_END
    ODT_EVENT_FORWARD_BEGIN ODT_EVENT_FORWARD_END ODT_EVENT_OPTIMIZER_BEGIN
    ODT_EVENT_OPTIMIZER_END ODT_EXEMPLAR_BUFFER_H ODT_FLATTEN_API_H ODT_FLATTEN_H
    ODT_GELU_API_H ODT_GELU_H ODT_GEMM_FLOAT32_H ODT_GLOBAL_AVG_POOL_2D_H
    ODT_GROUPNORM_API_H ODT_GROUPNORM_H ODT_GROUP_FOLD_FRAC_BITS_MAX
    ODT_GROUP_FOLD_FRAC_BITS_MIN ODT_GROUP_FOLD_MAX_X_BITS ODT_GROUP_FOLD_SEED_LIMIT
    ODT_HAVE_OVERFLOW_BUILTINS ODT_HOOK_H ODT_JACOBI_EIG_H ODT_KERNEL_H
    ODT_LAST_STEP_API_H ODT_LAST_STEP_H ODT_LAYERNORM_API_H ODT_LAYERNORM_H
    ODT_LAYER_CONFIG_ACCESS_H ODT_LAYER_EXEC_H ODT_LAYER_H ODT_LAYER_WIRE_GUARDS_H
    ODT_LINEAR_H ODT_MATMUL_REFERENCE_H ODT_MAX_POOL_1D_H ODT_MODEL_GRAPH_API_H
    ODT_MODEL_H ODT_MODEL_VALIDATION_API_H ODT_MULTI_HEAD_ATTENTION_API_H
    ODT_MULTI_HEAD_ATTENTION_H ODT_NORM_CONFIG_GUARD_H ODT_NORM_PARAM_FACTORY_H
    ODT_OPTIMIZER_KEYS_H ODT_OP_TABLE_H ODT_PARAMETER_WALK_H ODT_POOL_SYM_GUARD_H
    ODT_PPCA_REPLAY_API_H ODT_PPCA_REPLAY_H ODT_PPCA_REPLAY_SERIALIZE_H
    ODT_QUANT_LAYER_API_H ODT_RELU_H ODT_REMAT_CHECK_H ODT_REMAT_MAX_RANGES
    ODT_REMAT_PLAN_H ODT_REMAT_SCHEDULER_H ODT_REMAT_SCRATCH_H ODT_ROW_BROADCAST_H
    ODT_SCALE_CANON_H ODT_SCALE_CEIL ODT_SCALE_E_MAX ODT_SCALE_E_MIN ODT_SCALE_FLOOR
    ODT_SCALE_M_MAX ODT_SCALE_M_MIN ODT_SCALE_NEAREST ODT_SCALE_ONE ODT_SCALE_POW2
    ODT_SCRATCH_ALIGN ODT_SCRATCH_H ODT_SELECT_TOKEN_API_H ODT_SELECT_TOKEN_H
    ODT_SERIAL_WIRE_H ODT_SLIDING_WINDOW_1D_H ODT_SLIDING_WINDOW_2D_H
    ODT_SOFTMAX_ROW_FLOAT32_H ODT_SYM_GRAD_QMAXBITS ODT_SYM_GRID_BOUNDS_H
    ODT_SYM_GROUP_CURSOR_H ODT_SYM_OPERAND_QMAXBITS ODT_TENSOR_H ODT_UPDATE_OP_H ONES
    OPTIMIZER_API_H OPTIMIZER_H OP_MEASURE_BACKWARD OP_MEASURE_FORWARD OP_MODE_ACC
    OP_MODE_META OP_MODE_READ OP_MODE_WRITE OP_READS_ALWAYS OP_READS_IF_TRAINABLE
    OP_READS_NEVER OP_STAGE_AT_ANCHOR OP_STAGE_ON_TARGET_GRID OP_TABLE_ROWS
    OUT_ACC_DYNAMIC_RESCALE OUT_ACC_FIXED_SCALE OUT_WRITE PAIRWISE_SUM_BLOCK
    PAIRWISE_SUM_MAX_LEVELS PARAM_ROLE_BIAS PARAM_ROLE_EMBEDDING PARAM_ROLE_NORM_SCALE
    PARAM_ROLE_NORM_SHIFT PARAM_ROLE_WEIGHT PARAM_ROLE_WEIGHT_NORM_G POINTWISE_FUSED_H
    POOL1D_API_H POOL_SYM_VALUESUM_QMAXBITS PRINT_DEBUG PRINT_ERROR PRINT_INFO
    QUANTIZATION QUANTIZATIONAPI_H QUANTIZATIONLAYER_H REDUCTION_MEAN REDUCTION_SUM RELU
    RELU6 REMAT_ARENA REMAT_HEAP REMAT_MODE_EVAL REMAT_MODE_TRAIN REMAT_NONE
    REMAT_PLAN_LIVENESS REMAT_PLAN_RETAIN_LIST REMAT_PLAN_SEQUENCE REMAT_PLAN_STORE_ALL
    REMAT_STEP_BACKWARD REMAT_STEP_FORWARD REMAT_STEP_LOSS_BACKWARD
    REMAT_STEP_LOSS_FORWARD REMAT_STEP_REFORWARD REMAT_STEP_SUM REMAT_WIRE_ACT
    REMAT_WIRE_GRAD REMAT_WIRE_PART REPLAY_MODE_CLASS_MEAN REPLAY_MODE_EXEMPLAR
    REPLAY_MODE_PPCA_SAMPLE RNG_H RNG_TAG_ACC RNG_TAG_BACKWARD RNG_TAG_CALL
    RNG_TAG_CLASS RNG_TAG_CL_REPLAY RNG_TAG_CONVERT RNG_TAG_DROPOUT_BRIDGE
    RNG_TAG_DROPOUT_MASK RNG_TAG_EVAL RNG_TAG_FORWARD RNG_TAG_INIT RNG_TAG_KERNEL
    RNG_TAG_LAYER RNG_TAG_LOSS RNG_TAG_NORM_DX RNG_TAG_OP RNG_TAG_OUT RNG_TAG_PARAM
    RNG_TAG_SAMPLE RNG_TAG_SCALE RNG_TAG_SHUFFLE RNG_TAG_SHUFFLE_EVAL RNG_TAG_SLOT
    RNG_TAG_SOFTMAX_SHIFT RNG_TAG_SPEC_AUGMENT RNG_TAG_STAGE RNG_TAG_STEP RNG_TAG_UPDATE
    ROUNDING_H SAME SELECT_TOKEN SERIALIZE_FORMAT_VERSION SGD_API_H SGD_H SGD_M SOFTMAX
    SOFTMAXAPI_H SOURCE_FILE SPARSITY_TYPE_1 SPARSITY_TYPE_2 SR_HALF_AWAY STACK_GATHER_H
    STATE_DICT_API_H STEP_BS STEP_LR STORAGEAPI_H SYM SYM_ACCUM_ALWAYS_INLINE
    SYM_ACCUM_GUARD_H SYM_ACCUM_NOINLINE SYM_CODES_ASYM_IMAGE SYM_CODES_TWOS_COMPLEMENT
    SYM_GROUPED_WEIGHT_H SYM_GROUP_FOLD_H SYM_INT32 TENSORRECORD_H TENSOR_CONVERSION_H
    TENSOR_H TENSOR_ROWS_H TRACE_API_H TRAINABLE_DEFAULT TRAINABLE_FALSE TRAINABLE_TRUE
    TRAINING_BATCH_DEFAULT_H TRAINING_CALL_H TRAINING_EPOCH_DEFAULT_H
    TRAINING_LOOP_API_H TRUNC_NORMAL UINT_8 UNIFORM VALID WARMUP_COSINE_LR XAVIER_NORMAL
    XAVIER_UNIFORM ZEROS
    """.split()
)

# The macros the framework's CMake build passes on, so a generated program built against
# the framework sees them too: the preprocessor would rewrite a generated name equal to one
# (a split DEBUG_MODE_ERROR gives the field `const dataset_t *true`). Taken from
# src/**/CMakeLists.txt: the INTERFACE and PUBLIC items of target_compile_definitions,
# which reach every target that links theirs, and the items of add_compile_definitions and
# add_definitions' -D items, which reach every target below their directory. Those behind
# an option or a generator expression count, as a preset can turn each on; PRIVATE ones
# reach only the framework's own sources. python/tests/ir/test_ir.py re-derives the list
# and fails when it drifts.
FRAMEWORK_DEFINITIONS = frozenset(
    """
    BUILDING_FOR_REMOTE DEBUG_MODE_DEBUG DEBUG_MODE_ERROR DEBUG_MODE_INFO
    ODT_MEM_PROFILE ODT_REMAT_CHECK ODT_REMAT_VERIFY ODT_SCALE_STRICT TRACK_INSTRUCTIONS
    """.split()
)

# Every struct, union and enum tag the framework headers declare: ir2c declares struct <p>
# and struct <p>Data, and C gives the three kinds of tag one namespace. FRAMEWORK_STEMS
# holds the tags whose typedef is <X>_t; this table holds the others too (Tensor.h's
# typedef struct sparsityConfig {...} sparsityConfig). Taken from src/**/include/*.h
# without comments and string literals as every identifier after struct, union or enum
# (definitions, forward declarations and uses alike); python/tests/ir/test_ir.py
# re-derives the list and fails when it drifts.
FRAMEWORK_TAGS = frozenset(
    """
    DataStorage Entry adamW adaptiveAvgPool1dConfig adaptiveAvgPool1dInit
    adaptiveWindow1d addConfig arithmetic arithmeticType asymQConfig avgPool1dConfig
    avgPool1dInit batch batchNorm1dConfig batchNorm1dInit batchView bfpQConfig bfpQr
    bfpRawContract bfpRawQConfig bfpRowCursor bfpScalar bfpShiftRounding bsScheduler
    classificationReport clsPosEmbedConfig clsPosEmbedInit conv1dConfig conv1dInit
    conv1dTransposedConfig conv1dTransposedInit conv1dWeightNorm conv2dConfig conv2dInit
    convTransposeTap csvData dataLoader dataset dropoutConfig epochInfo epochStats
    geluConfig gemmOperand globalAvgPool2dConfig graphBuilder groupNormConfig
    groupNormInit inferenceStats initScheme kernel kernel2d lastStepConfig layer
    layerConfig layerExec layerFunctions layerNormConfig layerNormInit layerQuant
    layerType linearConfig linearInit lossConfig lossFuncType lossFunctions lrScheduler
    lrSchedulerFunctions maxPool1dConfig maxPool1dInit mhaConfig mhaInit model
    odtScratch opArm opBind opDesc opFunctions opMode opReads opSpec opStageKind
    optimImpl optimizer optimizerFunctions paramRef parameter qtype quantization
    quantizationConfig reduction reluConfig rematBfpGroups rematCheck rematMode
    rematNodeOps rematOperand rematOperands rematPlan rematPlanPolicy rematPlanSpec
    rematProgram rematRange rematReport rematScheduler rematSchedulerFunctions
    rematSchedulerType rematStep rematStepKind rematWalk rematWire rematWireFact
    rematWireKind rematWireTable rngKey rngStream roundingMode sample selectTokenConfig
    sgd shape softmaxConfig sparsity sparsityConfig stateDictBuffers stateDictEntry
    states symAccumSite symCodeDomain symGridBounds symGroupFold symGroupedWeight
    symInt32QConfig symQConfig tensor tensorArray trainingCall trainingRng
    trainingRunOptions trainingRunResult trainingStats weightInit windowGeometry1d
    windowGeometry2d windowSlice1d windowSlice2d
    """.split()
)

# The object-like macros C17 and C23 define in the headers the generated files and the
# framework headers include; no C standard is pinned, and gcc 15 defaults to C23. By
# header: NULL (stddef, string, stdlib, stdio), then C17's stdbool, stdint, stdlib, stdio,
# math, limits, then C23's additions to stdint, stdlib, math (core 7.12, Annex H's
# interchange-type names need a feature macro), limits; last linux and unix, which gcc
# predefines in its GNU modes, its default ones. C23's other additions to these headers
# are reserved names (__STDC_VERSION_STDIO_H__, _PRINTF_NAN_LEN_MAX).
# Object-like only: a function-like macro (isnan, offsetof) expands only before a (, and
# no IR name is followed by one in the generated C.
C_MACROS = frozenset(
    """
    NULL
    bool true false __bool_true_false_are_defined
    INT8_MIN INT16_MIN INT32_MIN INT64_MIN INT8_MAX INT16_MAX INT32_MAX INT64_MAX
    UINT8_MAX UINT16_MAX UINT32_MAX UINT64_MAX
    INT_LEAST8_MIN INT_LEAST16_MIN INT_LEAST32_MIN INT_LEAST64_MIN
    INT_LEAST8_MAX INT_LEAST16_MAX INT_LEAST32_MAX INT_LEAST64_MAX
    UINT_LEAST8_MAX UINT_LEAST16_MAX UINT_LEAST32_MAX UINT_LEAST64_MAX
    INT_FAST8_MIN INT_FAST16_MIN INT_FAST32_MIN INT_FAST64_MIN
    INT_FAST8_MAX INT_FAST16_MAX INT_FAST32_MAX INT_FAST64_MAX
    UINT_FAST8_MAX UINT_FAST16_MAX UINT_FAST32_MAX UINT_FAST64_MAX
    INTPTR_MIN INTPTR_MAX UINTPTR_MAX INTMAX_MIN INTMAX_MAX UINTMAX_MAX
    PTRDIFF_MIN PTRDIFF_MAX SIG_ATOMIC_MIN SIG_ATOMIC_MAX SIZE_MAX
    WCHAR_MIN WCHAR_MAX WINT_MIN WINT_MAX
    EXIT_FAILURE EXIT_SUCCESS RAND_MAX MB_CUR_MAX
    _IOFBF _IOLBF _IONBF BUFSIZ EOF FOPEN_MAX FILENAME_MAX L_tmpnam
    SEEK_CUR SEEK_END SEEK_SET TMP_MAX stderr stdin stdout
    HUGE_VAL HUGE_VALF HUGE_VALL INFINITY NAN
    FP_INFINITE FP_NAN FP_NORMAL FP_SUBNORMAL FP_ZERO FP_FAST_FMA FP_FAST_FMAF FP_FAST_FMAL
    FP_ILOGB0 FP_ILOGBNAN MATH_ERRNO MATH_ERREXCEPT math_errhandling
    CHAR_BIT SCHAR_MIN SCHAR_MAX UCHAR_MAX CHAR_MIN CHAR_MAX MB_LEN_MAX
    SHRT_MIN SHRT_MAX USHRT_MAX INT_MIN INT_MAX UINT_MAX LONG_MIN LONG_MAX ULONG_MAX
    LLONG_MIN LLONG_MAX ULLONG_MAX
    INT8_WIDTH INT16_WIDTH INT32_WIDTH INT64_WIDTH
    UINT8_WIDTH UINT16_WIDTH UINT32_WIDTH UINT64_WIDTH
    INT_LEAST8_WIDTH INT_LEAST16_WIDTH INT_LEAST32_WIDTH INT_LEAST64_WIDTH
    UINT_LEAST8_WIDTH UINT_LEAST16_WIDTH UINT_LEAST32_WIDTH UINT_LEAST64_WIDTH
    INT_FAST8_WIDTH INT_FAST16_WIDTH INT_FAST32_WIDTH INT_FAST64_WIDTH
    UINT_FAST8_WIDTH UINT_FAST16_WIDTH UINT_FAST32_WIDTH UINT_FAST64_WIDTH
    INTPTR_WIDTH UINTPTR_WIDTH INTMAX_WIDTH UINTMAX_WIDTH PTRDIFF_WIDTH
    SIG_ATOMIC_WIDTH SIZE_WIDTH WCHAR_WIDTH WINT_WIDTH
    ONCE_FLAG_INIT
    FP_INT_UPWARD FP_INT_DOWNWARD FP_INT_TOWARDZERO FP_INT_TONEARESTFROMZERO
    FP_INT_TONEAREST FP_LLOGB0 FP_LLOGBNAN
    DEC_INFINITY DEC_NAN HUGE_VAL_D32 HUGE_VAL_D64 HUGE_VAL_D128
    FP_FAST_FMAD32 FP_FAST_FMAD64 FP_FAST_FMAD128
    FP_FAST_FADD FP_FAST_FADDL FP_FAST_DADDL FP_FAST_FSUB FP_FAST_FSUBL FP_FAST_DSUBL
    FP_FAST_FMUL FP_FAST_FMULL FP_FAST_DMULL FP_FAST_FDIV FP_FAST_FDIVL FP_FAST_DDIVL
    FP_FAST_FFMA FP_FAST_FFMAL FP_FAST_DFMAL FP_FAST_FSQRT FP_FAST_FSQRTL FP_FAST_DSQRTL
    FP_FAST_D32ADDD64 FP_FAST_D32ADDD128 FP_FAST_D64ADDD128
    FP_FAST_D32SUBD64 FP_FAST_D32SUBD128 FP_FAST_D64SUBD128
    FP_FAST_D32MULD64 FP_FAST_D32MULD128 FP_FAST_D64MULD128
    FP_FAST_D32DIVD64 FP_FAST_D32DIVD128 FP_FAST_D64DIVD128
    FP_FAST_D32FMAD64 FP_FAST_D32FMAD128 FP_FAST_D64FMAD128
    FP_FAST_D32SQRTD64 FP_FAST_D32SQRTD128 FP_FAST_D64SQRTD128
    BOOL_MAX BOOL_WIDTH CHAR_WIDTH SCHAR_WIDTH UCHAR_WIDTH SHRT_WIDTH USHRT_WIDTH
    INT_WIDTH UINT_WIDTH LONG_WIDTH ULONG_WIDTH LLONG_WIDTH ULLONG_WIDTH BITINT_MAXWIDTH
    linux unix
    """.split()
)

# The macros CMake's build types define for every source they compile, the generated files
# included: Release, RelWithDebInfo and MinSizeRel add -DNDEBUG, the C standard's switch
# that turns assert off, and presets build Release. CMake defines them, not src/, so no
# drift test derives them.
BUILD_TYPE_MACROS = frozenset({"NDEBUG"})

# Every C17 and C23 standard header, without .h, compared like FRAMEWORK_HEADERS: -I
# directories are searched before the system ones for <...> includes too, so ir2c's
# <p>.h would stand in for the library header in every file, the framework's included.
C_LIBRARY_HEADERS = frozenset(
    """
    assert complex ctype errno fenv float inttypes iso646 limits locale math setjmp
    signal stdalign stdarg stdatomic stdbit stdbool stdckdint stddef stdint stdio stdlib
    stdnoreturn string tgmath threads time uchar wchar wctype
    """.split()
)
# sysnames.HEADERS in lower case, compared like FRAMEWORK_HEADERS (the macOS SDK's
# Availability.h is availability.h on its file system)
_PLATFORM_HEADERS = frozenset(h.lower() for h in sysnames.HEADERS)

# Every macro the generated files see besides their own: no macro ir2c defines may be one
SEEN_MACROS = (
    FRAMEWORK_CONSTANTS | FRAMEWORK_DEFINITIONS | C_MACROS | BUILD_TYPE_MACROS
    | sysnames.MACROS
)

_ON_PLATFORMS = "on glibc, macOS or newlib"

# C11 7.1.3: a name starting with __ or with _ and a capital letter is reserved for any use
_RESERVED = re.compile(r"_[A-Z_]")

# The suffixes of the macros <P>_<suffix> ir2c's <p>.h defines for every program, P being
# the name in upper case (NUM_EDGES only for a DAG, counted for every program); a loop
# kind adds its own (kinds.LOOP_MACROS).
HEADER_MACROS = (
    "NUM_CLASSES", "NUM_LAYERS", "NUM_EDGES", "SEED", "BATCH", "LR", "MOMENTUM",
    "WEIGHT_DECAY",
)


def program_macros(name: str) -> frozenset[str]:
    """The macros ir2c's ``<name>.h`` defines whatever the program holds: its
    ``HEADER_MACROS`` and its include guard. ``program_name_problem`` holds them against
    ``SEEN_MACROS`` when the name is given, before the parts are; ``odt.ir.header_names``
    adds the loop kind's."""
    upper = name.upper()
    return frozenset({f"{upper}_{s}" for s in HEADER_MACROS} | {f"ODT_IR2C_{upper}_H"})


def program_name_problem(name: str) -> str | None:
    """Why ``name`` cannot name a program (it prefixes every generated C symbol and
    names the generated files), or None when it can."""
    if problem := c_name_problem(name):
        return problem
    if name.startswith("_"):
        return (
            f"{name!r} starts with _, which C reserves for file-scope names such as "
            f"ir2c's {name}_t"
        )
    if name in FRAMEWORK_STEMS or name in C_LIBRARY_STEMS:
        return (
            f"{name!r} would make ir2c's {name}_t or {name}Init clash with a C framework "
            "or library name"
        )
    lower = name.lower()
    if lower in FRAMEWORK_HEADERS or lower in C_LIBRARY_HEADERS:
        whose = "a framework" if lower in FRAMEWORK_HEADERS else "a C standard library"
        return (
            f"{name!r} would make ir2c write {name}.h, the file name of {whose} header "
            "(macOS and Windows file systems ignore case)"
        )
    if used := program_macros(name) & SEEN_MACROS:
        return (
            f"{name!r} would make ir2c's {name}.h define {', '.join(sorted(used))}, which "
            "the framework or C library headers use already"
        )
    for stem in (name, f"{name}Data"):
        if stem in sysnames.TYPEDEF_STEMS:
            return (
                f"{name!r} would make ir2c's {stem}_t clash with a typedef the C library "
                f"headers declare {_ON_PLATFORMS}"
            )
        if stem in sysnames.TAGS:
            return (
                f"{name!r} would make ir2c's struct {stem} clash with a struct, union or "
                f"enum tag the C library headers declare {_ON_PLATFORMS}"
            )
    if lower in _PLATFORM_HEADERS:
        return (
            f"{name!r} would make ir2c write {name}.h, the file name of a header the C "
            f"library headers include {_ON_PLATFORMS} (macOS and Windows file systems "
            "ignore case)"
        )
    for stem in (name, f"{name}Data"):
        if stem in FRAMEWORK_TAGS:
            return (
                f"{name!r} would make ir2c's struct {stem} clash with a struct, union or "
                "enum tag the framework headers declare"
            )
    return None


def c_name_problem(name: str) -> str | None:
    """Why ``name`` cannot be or prefix a generated C name, or None when it can."""
    if not _C_IDENTIFIER.fullmatch(name):
        return f"{name!r} is not a C identifier"
    if name in C_KEYWORDS:
        return f"{name!r} is a C keyword"
    if _RESERVED.match(name):
        return (
            f"{name!r} is a reserved identifier (C reserves names starting with __ or "
            "with _ and a capital letter)"
        )
    if name == "_":
        return (
            f"{name!r} is a lone underscore; the names ir2c builds from it (_Set, _Loader, "
            "_Q) start with _ and a capital letter, which C reserves"
        )
    if name in C_MACROS:
        return f"{name!r} is a C library or compiler macro; the generated C would expand it"
    if name in FRAMEWORK_CONSTANTS:
        return f"{name!r} is a framework macro or enum constant, which the generated C sees"
    if name in FRAMEWORK_DEFINITIONS:
        return (
            f"{name!r} is a macro the framework's build defines for every program that "
            "links it; the generated C would expand it"
        )
    if name in BUILD_TYPE_MACROS:
        return (
            f"{name!r} is the C standard's assert switch, which CMake's release build "
            "types define for every source; the generated C would expand it"
        )
    if name in sysnames.MACROS:
        return (
            f"{name!r} is a macro the C library headers define {_ON_PLATFORMS}; the "
            "generated C would expand it"
        )
    return None
