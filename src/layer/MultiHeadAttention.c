#define SOURCE_FILE "MULTI_HEAD_ATTENTION"

#include <math.h>
#include <stdlib.h>

#include "ArithmeticType.h"
#include "AttentionKernel.h"
#include "CheckedSize.h"
#include "Common.h"
#include "ExecuteOp.h"
#include "GemmFloat32.h"
#include "Layer.h"
#include "LayerExec.h"
#include "LayerWireGuards.h"
#include "MultiHeadAttention.h"
#include "Reduce.h"
#include "Scratch.h"
#include "Tensor.h"

static bool mhaIsArithmetic(arithmeticType_t type) {
    return type == ARITH_FLOAT32 || type == ARITH_SYM_INT32 || type == ARITH_BFP;
}

static size_t mhaProduct(size_t a, size_t b, const char *who) {
    size_t product;
    if (!checkedMulSize(a, b, &product)) {
        PRINT_ERROR("%s: a buffer size overflows size_t", who);
        exit(1);
    }
    return product;
}

/* rank is 2 or 3. */
static void mhaRequireShape(const tensor_t *t, size_t rank, const size_t *dims, const char *who,
                            const char *name) {
    bool ok = t->shape->numberOfDimensions == rank;
    for (size_t d = 0; ok && d < rank; d++) {
        ok = t->shape->dimensions[d] == dims[d] && t->shape->orderOfDimensions[d] == d;
    }
    if (!ok) {
        if (rank == 3) {
            PRINT_ERROR("%s: %s must be a dense [%zu, %zu, %zu] tensor", who, name, dims[0],
                        dims[1], dims[2]);
        } else {
            PRINT_ERROR("%s: %s must be a dense [%zu, %zu] tensor", who, name, dims[0], dims[1]);
        }
        exit(1);
    }
}

static void mhaRequireBuffer(const tensor_t *t, size_t rank, const size_t *dims, const char *who,
                             const char *name) {
    mhaRequireShape(t, rank, dims, who, name);
    if (t->quantization->type != FLOAT32) {
        PRINT_ERROR("%s: %s must be FLOAT32 (got dtype %d)", who, name, (int)t->quantization->type);
        exit(1);
    }
}

static void mhaRequireBiasLength(const parameter_t *bias, size_t length, const char *who,
                                 const char *name) {
    if (bias != NULL && calcNumberOfElementsByTensor(bias->param) != length) {
        PRINT_ERROR("%s: %s must have %zu elements, got %zu", who, name, length,
                    calcNumberOfElementsByTensor(bias->param));
        exit(1);
    }
}

void mhaValidateConfig(const mhaConfig_t *cfg, const char *who) {
    size_t h = cfg->numHeads, d = cfg->embedDim, t = cfg->seqLen;
    if (h == 0 || d % h != 0) {
        PRINT_ERROR("%s: numHeads %zu does not divide embedDim %zu", who, h, d);
        exit(1);
    }
    if (d == 0 || t == 0 || cfg->maxRows == 0) {
        PRINT_ERROR("%s: embedDim, seqLen and maxRows must be > 0 (got %zu, %zu, %zu)", who, d, t,
                    cfg->maxRows);
        exit(1);
    }
    if (!mhaIsArithmetic(cfg->forwardMath.type) || !mhaIsArithmetic(cfg->weightGradMath.type) ||
        !mhaIsArithmetic(cfg->biasGradMath.type) || !mhaIsArithmetic(cfg->propLossMath.type)) {
        PRINT_ERROR("%s: every math slot must be ARITH_FLOAT32, ARITH_SYM_INT32 or ARITH_BFP", who);
        exit(1);
    }
    size_t threeD = mhaProduct(3u, d, who);
    mhaRequireShape(cfg->wQkv->param, 2, (size_t[]){d, threeD}, who, "wQkv");
    mhaRequireShape(cfg->wOut->param, 2, (size_t[]){d, d}, who, "wOut");
    mhaRequireBiasLength(cfg->bQkv, threeD, who, "bQkv");
    mhaRequireBiasLength(cfg->bOut, d, who, "bOut");
    size_t rows = mhaProduct(cfg->maxRows, t, who);
    mhaRequireBuffer(cfg->qkv, 2, (size_t[]){rows, threeD}, who, "qkv");
    if (!cfg->recomputeProbs) {
        mhaRequireBuffer(cfg->probs, 3, (size_t[]){mhaProduct(cfg->maxRows, h, who), t, t}, who,
                         "probs");
    }
    mhaRequireBuffer(cfg->context, 2, (size_t[]){rows, d}, who, "context");
}

/* OP(k) of each funnel op of this layer, for layerExecOpKey. Part of the value contract:
 * append, never renumber. */
enum {
    MHA_OP_QKV_FORWARD = 0,
    MHA_OP_CORE_FORWARD = 1,
    MHA_OP_OUT_FORWARD = 2,
    MHA_OP_OUT_WEIGHT_GRAD = 3,
    MHA_OP_OUT_BIAS_GRAD = 4,
    MHA_OP_CONTEXT_GRAD = 5,
    MHA_OP_CORE_BACKWARD = 6,
    MHA_OP_QKV_WEIGHT_GRAD = 7,
    MHA_OP_QKV_BIAS_GRAD = 8,
    MHA_OP_PROP_LOSS = 9,
};

/* The first `rows` rows of a dense row-major buffer as a [rows, cols] matrix, sharing data and
 * quantization: an [N, T, D] wire as its [N T, D] token rows, or the live part of a buffer sized
 * for maxRows. */
typedef struct mhaMatrix {
    tensor_t tensor;
    shape_t shape;
    size_t dims[2];
    size_t order[2];
} mhaMatrix_t;

static tensor_t *mhaMatrixOf(mhaMatrix_t *m, const tensor_t *src, size_t rows, size_t cols) {
    m->dims[0] = rows;
    m->dims[1] = cols;
    setOrderOfDimsForNewTensor(2, m->order);
    m->shape =
        (shape_t){.numberOfDimensions = 2, .dimensions = m->dims, .orderOfDimensions = m->order};
    m->tensor = *src;
    m->tensor.shape = &m->shape;
    return &m->tensor;
}

/* A [rows, cols] matrix with like's dtype over data: the backward's region-backed buffers, shaped
 * as the saved state they are the gradient of. A sizing function passes data NULL, so the header
 * aliases no operand. */
static tensor_t *mhaMatrixOver(mhaMatrix_t *m, const tensor_t *like, size_t rows, size_t cols,
                               void *data) {
    tensor_t *t = mhaMatrixOf(m, like, rows, cols);
    t->data = data;
    return t;
}

static size_t mhaRowsBytes(size_t rows, size_t cols) {
    return odtScratchRound(rows * cols * sizeof(float));
}

/* The projection kernels. Every weight is [in, out] (y = x . W), so the forward reads it as
 * stored and the backward through gemm's transposed operand; nothing is copied. */

/* ops = {a [R, K], w [K, M], optional bias [M]}; rawOut [R, M] = a . w + bias. */
static void mhaProjectKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                             const void *ctx, rngStream_t *rs) {
    (void)auxOut;
    (void)ctx;
    (void)rs;
    size_t rows = ops[0]->shape->dimensions[0];
    size_t k = ops[0]->shape->dimensions[1];
    size_t m = ops[1]->shape->dimensions[1];
    gemmFloat32((gemmOperand_t){.data = (const float *)ops[0]->data, .ld = k, .transposed = false},
                (gemmOperand_t){.data = (const float *)ops[1]->data, .ld = m, .transposed = false},
                (float *)rawOut->data, m, rows, m, k, n > 2 ? (const float *)ops[2]->data : NULL);
}

/* ops = {dOut [R, M], in [R, K]}; rawOut [K, M] = in^T . dOut, summed over all R token rows. */
static void mhaWeightGradKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    size_t rows = ops[0]->shape->dimensions[0];
    size_t m = ops[0]->shape->dimensions[1];
    size_t k = ops[1]->shape->dimensions[1];
    gemmFloat32((gemmOperand_t){.data = (const float *)ops[1]->data, .ld = k, .transposed = true},
                (gemmOperand_t){.data = (const float *)ops[0]->data, .ld = m, .transposed = false},
                (float *)rawOut->data, m, k, m, rows, NULL);
}

/* ops = {dOut [R, M]}; rawOut [M] = the column sums. */
static void mhaBiasGradKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                              const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    channelSumFloat32((const float *)ops[0]->data, ops[0]->shape->dimensions[0],
                      ops[0]->shape->dimensions[1], 1, (float *)rawOut->data);
}

/* ops = {dOut [R, M], w [K, M]}; rawOut [R, K] = dOut . w^T. */
static void mhaPropKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                          const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)ctx;
    (void)rs;
    size_t rows = ops[0]->shape->dimensions[0];
    size_t m = ops[0]->shape->dimensions[1];
    size_t k = ops[1]->shape->dimensions[0];
    gemmFloat32((gemmOperand_t){.data = (const float *)ops[0]->data, .ld = m, .transposed = false},
                (gemmOperand_t){.data = (const float *)ops[1]->data, .ld = m, .transposed = true},
                (float *)rawOut->data, k, rows, k, m, NULL);
}

/* The attention core, one sample at a time on the attention kernels. Store mode: probs is the
 * config's buffer and advances by one sample's [h, T, T]. Recompute mode: probs is NULL and the
 * kernel takes one sample's [h, T, T] from scratch (the call's region; NULL = the stack). */
typedef struct mhaCoreCtx {
    size_t seqLen, embedDim, numHeads;
    float qkScale;
    bool recomputeProbs;
    float *probs;
    /* The run paths must pass the op bind's region here too: the bind check does not see it. */
    odtScratch_t *scratch;
} mhaCoreCtx_t;

/* One sample's [h, T, T] probabilities, the slab recompute mode takes. */
static size_t mhaSlabBytes(const mhaCoreCtx_t *c) {
    return odtScratchRound(c->numHeads * c->seqLen * c->seqLen * sizeof(float));
}

static size_t mhaCoreForwardKernelScratch(tensor_t *const *operands, size_t n, const void *ctx) {
    (void)operands;
    (void)n;
    const mhaCoreCtx_t *c = ctx;
    return c->recomputeProbs ? mhaSlabBytes(c) : 0;
}

/* dScores [T, T], and the recompute slab above it. */
static size_t mhaCoreBackwardKernelScratch(tensor_t *const *operands, size_t n, const void *ctx) {
    const mhaCoreCtx_t *c = ctx;
    return odtScratchRound(c->seqLen * c->seqLen * sizeof(float)) +
           mhaCoreForwardKernelScratch(operands, n, ctx);
}

/* Takes the kernel's scratch (its mhaCore*KernelScratch bytes) from c->scratch, or returns stack,
 * the caller's VLA of as many bytes; the caller releases to *mark before it returns. */
static float *mhaKernelTake(const mhaCoreCtx_t *c, size_t bytes, float *stack, size_t *mark,
                            const char *who) {
    if (c->scratch == NULL) {
        return stack;
    }
    *mark = odtScratchMark(c->scratch);
    return (float *)odtScratchTake(c->scratch, bytes, who);
}

static void mhaKernelRelease(const mhaCoreCtx_t *c, size_t mark) {
    if (c->scratch != NULL) {
        odtScratchRelease(c->scratch, mark);
    }
}

static float *mhaSampleProbs(const mhaCoreCtx_t *c, float *slab, size_t sample) {
    if (c->recomputeProbs) {
        return slab;
    }
    return c->probs + sample * c->numHeads * c->seqLen * c->seqLen;
}

/* ops = {qkv [R, 3D]}; rawOut context [R, D]; ctx writes the probs. */
static void mhaCoreForwardKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                 const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)rs;
    const mhaCoreCtx_t *c = ctx;
    size_t t = c->seqLen, d = c->embedDim;
    size_t samples = ops[0]->shape->dimensions[0] / t;
    const float *qkv = (const float *)ops[0]->data;
    float *context = (float *)rawOut->data;
    size_t bytes = mhaCoreForwardKernelScratch(NULL, 0, c);
    float stack[c->scratch == NULL && bytes > 0 ? bytes / sizeof(float) : 1];
    size_t mark = 0;
    float *slab = mhaKernelTake(c, bytes, stack, &mark, "MultiHeadAttention probs");
    for (size_t s = 0; s < samples; s++) {
        attentionForwardFloat32(qkv + s * t * 3u * d, t, d, c->numHeads, c->qkScale,
                                mhaSampleProbs(c, slab, s), context + s * t * d);
    }
    mhaKernelRelease(c, mark);
}

/* ops = {qkv [R, 3D], dContext [R, D]}; rawOut dQkv [R, 3D]. */
static void mhaCoreBackwardKernel(tensor_t **ops, size_t n, tensor_t *rawOut, tensor_t *auxOut,
                                  const void *ctx, rngStream_t *rs) {
    (void)n;
    (void)auxOut;
    (void)rs;
    const mhaCoreCtx_t *c = ctx;
    size_t t = c->seqLen, d = c->embedDim;
    size_t samples = ops[0]->shape->dimensions[0] / t;
    const float *qkv = (const float *)ops[0]->data;
    const float *dContext = (const float *)ops[1]->data;
    float *dQkv = (float *)rawOut->data;
    size_t bytes = mhaCoreBackwardKernelScratch(NULL, 0, c);
    float stack[c->scratch == NULL ? bytes / sizeof(float) : 1];
    size_t mark = 0;
    float *dScores = mhaKernelTake(c, bytes, stack, &mark, "MultiHeadAttention dScores");
    float *slab = (float *)((uint8_t *)dScores + odtScratchRound(t * t * sizeof(float)));
    for (size_t s = 0; s < samples; s++) {
        const float *sampleQkv = qkv + s * t * 3u * d;
        float *probs = mhaSampleProbs(c, slab, s);
        if (c->recomputeProbs) {
            attentionProbsFloat32(sampleQkv, t, d, c->numHeads, c->qkScale, probs);
        }
        attentionBackwardFloat32(sampleQkv, probs, dContext + s * t * d, t, d, c->numHeads,
                                 c->qkScale, dScores, dQkv + s * t * 3u * d);
    }
    mhaKernelRelease(c, mark);
}

/* scratch: the call's region (NULL = the stack); a sizing function passes NULL. */
static mhaCoreCtx_t mhaCoreCtxOf(const mhaConfig_t *cfg, odtScratch_t *scratch) {
    size_t dh = cfg->embedDim / cfg->numHeads;
    return (mhaCoreCtx_t){.seqLen = cfg->seqLen,
                          .embedDim = cfg->embedDim,
                          .numHeads = cfg->numHeads,
                          .qkScale = 1.0f / sqrtf((float)dh),
                          .recomputeProbs = cfg->recomputeProbs,
                          .probs = cfg->recomputeProbs ? NULL : (float *)cfg->probs->data,
                          .scratch = scratch};
}

/* FLOAT32 only: the SYM and BFP arms are absent, so executeOpDesc exits naming the op. The
 * projection and projection-dx descriptors serve both projections (QKV and out). */
static const opDesc_t mhaProjectOp = {
    .name = "MultiHeadAttention forward (projection)",
    .arm = {[ARITH_FLOAT32] = {.fn = mhaProjectKernel}},
    .stage = OP_STAGE_AT_ANCHOR,
};

static const opDesc_t mhaCoreForwardOp = {
    .name = "MultiHeadAttention forward (attention core)",
    .arm = {[ARITH_FLOAT32] = {.fn = mhaCoreForwardKernel,
                               .kernelScratch = mhaCoreForwardKernelScratch}},
    .stage = OP_STAGE_AT_ANCHOR,
};

static const opDesc_t mhaWeightGradOp = {
    .name = "MultiHeadAttention backward (weightGrad)",
    .arm = {[ARITH_FLOAT32] = {.fn = mhaWeightGradKernel}},
    .stage = OP_STAGE_AT_ANCHOR,
};

static const opDesc_t mhaBiasGradOp = {
    .name = "MultiHeadAttention backward (biasGrad)",
    .arm = {[ARITH_FLOAT32] = {.fn = mhaBiasGradKernel}},
    .stage = OP_STAGE_AT_ANCHOR,
};

static const opDesc_t mhaProjectDxOp = {
    .name = "MultiHeadAttention backward (projection dx)",
    .arm = {[ARITH_FLOAT32] = {.fn = mhaPropKernel}},
    .stage = OP_STAGE_AT_ANCHOR,
};

static const opDesc_t mhaCoreBackwardOp = {
    .name = "MultiHeadAttention backward (attention core)",
    .arm = {[ARITH_FLOAT32] = {.fn = mhaCoreBackwardKernel,
                               .kernelScratch = mhaCoreBackwardKernelScratch}},
    .stage = OP_STAGE_AT_ANCHOR,
};

void mhaCalcOutputShape(layer_t *layer, shape_t *inputShape, shape_t *outputShape) {
    const mhaConfig_t *cfg = layer->config->mha;
    if (inputShape->numberOfDimensions != 3 || inputShape->dimensions[1] != cfg->seqLen ||
        inputShape->dimensions[2] != cfg->embedDim) {
        PRINT_ERROR("MultiHeadAttention expects an input [batch, %zu, %zu] (rank %zu given)",
                    cfg->seqLen, cfg->embedDim, inputShape->numberOfDimensions);
        exit(1);
    }
    if (inputShape->dimensions[0] > cfg->maxRows) {
        PRINT_ERROR("MultiHeadAttention: %zu rows exceed maxRows %zu", inputShape->dimensions[0],
                    cfg->maxRows);
        exit(1);
    }
    outputShape->numberOfDimensions = 3;
    for (size_t d = 0; d < 3; d++) {
        outputShape->dimensions[d] = inputShape->dimensions[d];
    }
    setOrderOfDimsForNewTensor(3, outputShape->orderOfDimensions);
}

/* Gates the input x and, unless NULL, one more [N, T, D] wire (both dense, identity order);
 * returns the token rows N T. */
static size_t mhaRequireWire(layer_t *layer, tensor_t *x, tensor_t *wire, const char *where,
                             const char *what) {
    size_t dims[3];
    size_t order[3];
    shape_t expected = {.dimensions = dims, .orderOfDimensions = order};
    mhaCalcOutputShape(layer, x->shape, &expected);
    layerRequireDenseWire(x, &expected, where, "input");
    if (wire != NULL) {
        layerRequireDenseWire(wire, &expected, where, what);
    }
    return dims[0] * dims[1];
}

static void mhaForwardOps(layer_t *layer, tensor_t *input, tensor_t *output,
                          const layerExec_t *exec) {
    const mhaConfig_t *cfg = layer->config->mha;
    size_t rows = mhaRequireWire(layer, input, output, "MultiHeadAttention forward", "output");
    size_t d = cfg->embedDim;
    mhaMatrix_t xRows, qkvRows, contextRows, yRows;
    tensor_t *x = mhaMatrixOf(&xRows, input, rows, d);
    tensor_t *qkv = mhaMatrixOf(&qkvRows, cfg->qkv, rows, 3u * d);
    tensor_t *context = mhaMatrixOf(&contextRows, cfg->context, rows, d);
    tensor_t *y = mhaMatrixOf(&yRows, output, rows, d);
    mhaCoreCtx_t core = mhaCoreCtxOf(cfg, layerExecScratch(exec));
    tensor_t *bQkv = cfg->bQkv != NULL ? cfg->bQkv->param : NULL;
    tensor_t *bOut = cfg->bOut != NULL ? cfg->bOut->param : NULL;
    rngKey_t opKey;

    executeOpDesc(&mhaProjectOp,
                  &(opBind_t){
                      .inputs = {x, cfg->wQkv->param, bQkv},
                      .nInputs = bQkv != NULL ? 3 : 2,
                      .arithmetic = cfg->forwardMath,
                      .mode = OUT_WRITE,
                      .key = layerExecOpKey(exec, RNG_TAG_FORWARD, MHA_OP_QKV_FORWARD, &opKey),
                      .scratch = layerExecScratch(exec),
                  },
                  qkv);
    executeOpDesc(&mhaCoreForwardOp,
                  &(opBind_t){
                      .inputs = {qkv},
                      .nInputs = 1,
                      .arithmetic = cfg->forwardMath,
                      .mode = OUT_WRITE,
                      .ctx = &core,
                      .key = layerExecOpKey(exec, RNG_TAG_FORWARD, MHA_OP_CORE_FORWARD, &opKey),
                      .scratch = layerExecScratch(exec),
                  },
                  context);
    executeOpDesc(&mhaProjectOp,
                  &(opBind_t){
                      .inputs = {context, cfg->wOut->param, bOut},
                      .nInputs = bOut != NULL ? 3 : 2,
                      .arithmetic = cfg->forwardMath,
                      .mode = OUT_WRITE,
                      .key = layerExecOpKey(exec, RNG_TAG_FORWARD, MHA_OP_OUT_FORWARD, &opKey),
                      .scratch = layerExecScratch(exec),
                  },
                  y);
}

void mhaForward(layer_t *layer, tensor_t *input, tensor_t *output, const layerExec_t *exec) {
    mhaForwardOps(layer, input, output, exec);
}

static void mhaWeightAndBiasGrads(const mhaConfig_t *cfg, tensor_t *dOut, tensor_t *in,
                                  parameter_t *weight, parameter_t *bias, uint32_t weightOp,
                                  uint32_t biasOp, const layerExec_t *exec) {
    rngKey_t opKey;
    executeOpDesc(&mhaWeightGradOp,
                  &(opBind_t){
                      .inputs = {dOut, in},
                      .nInputs = 2,
                      .arithmetic = cfg->weightGradMath,
                      .mode = cfg->weightGradAccMode,
                      .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, weightOp, &opKey),
                      .scratch = layerExecScratch(exec),
                  },
                  weight->grad);
    if (bias != NULL) {
        executeOpDesc(&mhaBiasGradOp,
                      &(opBind_t){
                          .inputs = {dOut},
                          .nInputs = 1,
                          .arithmetic = cfg->biasGradMath,
                          .mode = cfg->biasGradAccMode,
                          .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, biasOp, &opKey),
                          .scratch = layerExecScratch(exec),
                      },
                      bias->grad);
    }
}

static void mhaBackwardOps(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad,
                           tensor_t *propLoss, const layerExec_t *exec) {
    const mhaConfig_t *cfg = layer->config->mha;
    size_t rows =
        mhaRequireWire(layer, forwardInput, lossGrad, "MultiHeadAttention backward", "loss");
    if (propLoss != NULL) {
        (void)mhaRequireWire(layer, forwardInput, propLoss, "MultiHeadAttention backward",
                             "propLoss");
    }
    if (cfg->frozen && propLoss == NULL) {
        return;
    }
    size_t d = cfg->embedDim;
    odtScratch_t *scratch = layerExecScratch(exec);
    mhaMatrix_t xRows, dyRows, qkvRows, contextRows, dQkvRows, dContextRows;
    tensor_t *x = mhaMatrixOf(&xRows, forwardInput, rows, d);
    tensor_t *dy = mhaMatrixOf(&dyRows, lossGrad, rows, d);
    tensor_t *qkv = mhaMatrixOf(&qkvRows, cfg->qkv, rows, 3u * d);
    tensor_t *context = mhaMatrixOf(&contextRows, cfg->context, rows, d);
    mhaCoreCtx_t core = mhaCoreCtxOf(cfg, scratch);
    rngKey_t opKey;

    if (!cfg->frozen) {
        mhaWeightAndBiasGrads(cfg, dy, context, cfg->wOut, cfg->bOut, MHA_OP_OUT_WEIGHT_GRAD,
                              MHA_OP_OUT_BIAS_GRAD, exec);
    }
    /* dQkv below dContext, so dContext goes back to the region once the core has read it. */
    float dQkvStack[scratch == NULL ? rows * 3u * d : 1];
    float dContextStack[scratch == NULL ? rows * d : 1];
    size_t dQkvMark = 0;
    size_t dContextMark = 0;
    void *dQkvData = dQkvStack;
    void *dContextData = dContextStack;
    if (scratch != NULL) {
        dQkvMark = odtScratchMark(scratch);
        dQkvData = odtScratchTake(scratch, mhaRowsBytes(rows, 3u * d), "MultiHeadAttention dQkv");
        dContextMark = odtScratchMark(scratch);
        dContextData =
            odtScratchTake(scratch, mhaRowsBytes(rows, d), "MultiHeadAttention dContext");
    }
    tensor_t *dQkv = mhaMatrixOver(&dQkvRows, cfg->qkv, rows, 3u * d, dQkvData);
    tensor_t *dContext = mhaMatrixOver(&dContextRows, cfg->context, rows, d, dContextData);
    executeOpDesc(&mhaProjectDxOp,
                  &(opBind_t){
                      .inputs = {dy, cfg->wOut->param},
                      .nInputs = 2,
                      .arithmetic = cfg->propLossMath,
                      .mode = OUT_WRITE,
                      .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, MHA_OP_CONTEXT_GRAD, &opKey),
                      .scratch = layerExecScratch(exec),
                  },
                  dContext);
    executeOpDesc(&mhaCoreBackwardOp,
                  &(opBind_t){
                      .inputs = {qkv, dContext},
                      .nInputs = 2,
                      .arithmetic = cfg->propLossMath,
                      .mode = OUT_WRITE,
                      .ctx = &core,
                      .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, MHA_OP_CORE_BACKWARD, &opKey),
                      .scratch = layerExecScratch(exec),
                  },
                  dQkv);
    if (scratch != NULL) {
        odtScratchRelease(scratch, dContextMark);
    }
    if (!cfg->frozen) {
        mhaWeightAndBiasGrads(cfg, dQkv, x, cfg->wQkv, cfg->bQkv, MHA_OP_QKV_WEIGHT_GRAD,
                              MHA_OP_QKV_BIAS_GRAD, exec);
    }
    if (propLoss != NULL) {
        mhaMatrix_t dxRows;
        executeOpDesc(&mhaProjectDxOp,
                      &(opBind_t){
                          .inputs = {dQkv, cfg->wQkv->param},
                          .nInputs = 2,
                          .arithmetic = cfg->propLossMath,
                          .mode = OUT_WRITE,
                          .key = layerExecOpKey(exec, RNG_TAG_BACKWARD, MHA_OP_PROP_LOSS, &opKey),
                          .scratch = layerExecScratch(exec),
                      },
                      mhaMatrixOf(&dxRows, propLoss, rows, d));
    }
    if (scratch != NULL) {
        odtScratchRelease(scratch, dQkvMark);
    }
}

void mhaBackward(layer_t *layer, tensor_t *forwardInput, tensor_t *lossGrad, tensor_t *propLoss,
                 const layerExec_t *exec) {
    mhaBackwardOps(layer, forwardInput, lossGrad, propLoss, exec);
}

/* The token rows N T of an [N, T, D] wire. */
static size_t mhaRowsOf(const tensor_t *x) {
    return x->shape->dimensions[0] * x->shape->dimensions[1];
}

size_t mhaForwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *out) {
    (void)k;
    const mhaConfig_t *cfg = layer->config->mha;
    size_t rows = mhaRowsOf(in[0]);
    size_t d = cfg->embedDim;
    mhaMatrix_t xRows, qkvRows, contextRows, yRows;
    tensor_t *x = mhaMatrixOf(&xRows, in[0], rows, d);
    tensor_t *qkv = mhaMatrixOf(&qkvRows, cfg->qkv, rows, 3u * d);
    tensor_t *context = mhaMatrixOf(&contextRows, cfg->context, rows, d);
    tensor_t *bQkv = cfg->bQkv != NULL ? cfg->bQkv->param : NULL;
    tensor_t *bOut = cfg->bOut != NULL ? cfg->bOut->param : NULL;
    mhaCoreCtx_t core = mhaCoreCtxOf(cfg, NULL);
    size_t bytes = executeOpDescScratchBytes(&mhaProjectOp,
                                             &(opBind_t){
                                                 .inputs = {x, cfg->wQkv->param, bQkv},
                                                 .nInputs = bQkv != NULL ? 3 : 2,
                                                 .arithmetic = cfg->forwardMath,
                                                 .mode = OUT_WRITE,
                                             },
                                             qkv);
    bytes = odtScratchMax(bytes, executeOpDescScratchBytes(&mhaCoreForwardOp,
                                                           &(opBind_t){
                                                               .inputs = {qkv},
                                                               .nInputs = 1,
                                                               .arithmetic = cfg->forwardMath,
                                                               .mode = OUT_WRITE,
                                                               .ctx = &core,
                                                           },
                                                           context));
    return odtScratchMax(bytes,
                         executeOpDescScratchBytes(&mhaProjectOp,
                                                   &(opBind_t){
                                                       .inputs = {context, cfg->wOut->param, bOut},
                                                       .nInputs = bOut != NULL ? 3 : 2,
                                                       .arithmetic = cfg->forwardMath,
                                                       .mode = OUT_WRITE,
                                                   },
                                                   mhaMatrixOf(&yRows, out, rows, d)));
}

/* The two grad ops of one projection, as mhaWeightAndBiasGrads emits them. */
static size_t mhaGradsScratchBytes(const mhaConfig_t *cfg, tensor_t *dOut, tensor_t *in,
                                   parameter_t *weight, parameter_t *bias) {
    size_t bytes = executeOpDescScratchBytes(&mhaWeightGradOp,
                                             &(opBind_t){
                                                 .inputs = {dOut, in},
                                                 .nInputs = 2,
                                                 .arithmetic = cfg->weightGradMath,
                                                 .mode = cfg->weightGradAccMode,
                                             },
                                             weight->grad);
    if (bias != NULL) {
        bytes = odtScratchMax(bytes, executeOpDescScratchBytes(&mhaBiasGradOp,
                                                               &(opBind_t){
                                                                   .inputs = {dOut},
                                                                   .nInputs = 1,
                                                                   .arithmetic = cfg->biasGradMath,
                                                                   .mode = cfg->biasGradAccMode,
                                                               },
                                                               bias->grad));
    }
    return bytes;
}

/* The body holds dQkv from the context grad to the end and dContext on top of it through the core
 * backward; the out-projection grads run before either is taken. */
size_t mhaBackwardScratchBytes(layer_t *layer, tensor_t *const *in, uint8_t k, tensor_t *dy,
                               tensor_t *const *dx, const uint8_t *dxMode) {
    (void)k;
    (void)dxMode;
    const mhaConfig_t *cfg = layer->config->mha;
    if (cfg->frozen && dx[0] == NULL) {
        return 0;
    }
    size_t rows = mhaRowsOf(in[0]);
    size_t d = cfg->embedDim;
    mhaMatrix_t xRows, dyRows, qkvRows, contextRows, dQkvRows, dContextRows;
    tensor_t *x = mhaMatrixOf(&xRows, in[0], rows, d);
    tensor_t *dyM = mhaMatrixOf(&dyRows, dy, rows, d);
    tensor_t *qkv = mhaMatrixOf(&qkvRows, cfg->qkv, rows, 3u * d);
    tensor_t *context = mhaMatrixOf(&contextRows, cfg->context, rows, d);
    tensor_t *dQkv = mhaMatrixOver(&dQkvRows, cfg->qkv, rows, 3u * d, NULL);
    tensor_t *dContext = mhaMatrixOver(&dContextRows, cfg->context, rows, d, NULL);
    mhaCoreCtx_t core = mhaCoreCtxOf(cfg, NULL);
    size_t bytes = 0;
    if (!cfg->frozen) {
        bytes = mhaGradsScratchBytes(cfg, dyM, context, cfg->wOut, cfg->bOut);
    }
    size_t underContext =
        odtScratchMax(executeOpDescScratchBytes(&mhaProjectDxOp,
                                                &(opBind_t){
                                                    .inputs = {dyM, cfg->wOut->param},
                                                    .nInputs = 2,
                                                    .arithmetic = cfg->propLossMath,
                                                    .mode = OUT_WRITE,
                                                },
                                                dContext),
                      executeOpDescScratchBytes(&mhaCoreBackwardOp,
                                                &(opBind_t){
                                                    .inputs = {qkv, dContext},
                                                    .nInputs = 2,
                                                    .arithmetic = cfg->propLossMath,
                                                    .mode = OUT_WRITE,
                                                    .ctx = &core,
                                                },
                                                dQkv));
    size_t dQkvBytes = mhaRowsBytes(rows, 3u * d);
    bytes = odtScratchMax(bytes, dQkvBytes + mhaRowsBytes(rows, d) + underContext);
    size_t underQkv = 0;
    if (!cfg->frozen) {
        underQkv = mhaGradsScratchBytes(cfg, dQkv, x, cfg->wQkv, cfg->bQkv);
    }
    if (dx[0] != NULL) {
        mhaMatrix_t dxRows;
        underQkv = odtScratchMax(underQkv,
                                 executeOpDescScratchBytes(&mhaProjectDxOp,
                                                           &(opBind_t){
                                                               .inputs = {dQkv, cfg->wQkv->param},
                                                               .nInputs = 2,
                                                               .arithmetic = cfg->propLossMath,
                                                               .mode = OUT_WRITE,
                                                           },
                                                           mhaMatrixOf(&dxRows, dx[0], rows, d)));
    }
    return odtScratchMax(bytes, dQkvBytes + underQkv);
}
