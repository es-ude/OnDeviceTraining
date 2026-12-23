#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "AdaptiveAvgPool1d.h"
#include "AdaptivePool1dApi.h"
#include "ArithmeticType.h"
#include "AvgPool1d.h"
#include "BatchNorm1d.h"
#include "BatchNorm1dApi.h"
#include "BorrowedLayer.h"
#include "ClsPosEmbed.h"
#include "ClsPosEmbedApi.h"
#include "Conv1d.h"
#include "Conv1dApi.h"
#include "Conv1dTransposed.h"
#include "Conv1dTransposedApi.h"
#include "Conv2d.h"
#include "Conv2dApi.h"
#include "DagFixtures.h"
#include "DeathTest.h"
#include "Deserialize.h"
#include "Dropout.h"
#include "DropoutApi.h"
#include "Flatten.h"
#include "FlattenApi.h"
#include "Gelu.h"
#include "GeluApi.h"
#include "GlobalAvgPool2d.h"
#include "GlobalPool2dApi.h"
#include "GroupNorm.h"
#include "GroupNormApi.h"
#include "InferenceApi.h"
#include "Kernel.h"
#include "LastStep.h"
#include "LastStepApi.h"
#include "Layer.h"
#include "LayerNorm.h"
#include "LayerNormApi.h"
#include "LayerQuant.h"
#include "Linear.h"
#include "LinearApi.h"
#include "MaxPool1d.h"
#include "Model.h"
#include "ModelGraphApi.h"
#include "MultiHeadAttention.h"
#include "MultiHeadAttentionApi.h"
#include "OdtAssert.h"
#include "Pool1dApi.h"
#include "QuantLayerApi.h"
#include "QuantizationApi.h"
#include "QuantizationLayer.h"
#include "RNG.h"
#include "Relu.h"
#include "ReluApi.h"
#include "SelectToken.h"
#include "SelectTokenApi.h"
#include "Serialize.h"
#include "Softmax.h"
#include "SoftmaxApi.h"
#include "StorageApi.h"
#include "Tensor.h"
#include "TensorApi.h"
#include "TensorRecord.h"
#include "TestScale.h"
#include "unity.h"

/* WIRE-FORMAT PINS (#serial): the serialized layer record's uint8 tag IS the
 * layerType_t enum position (Serialize.c serializeLayer). The enum is an
 * append-only wire contract -- inserting or reordering members silently
 * corrupts every previously serialized model. If one of these asserts fires,
 * you reordered/inserted; append your new member after the last one instead.
 * When appending, add its pin line here and bump the count pin. */
_Static_assert(LINEAR == 0, "layerType_t wire tag: LINEAR must stay 0 (append-only enum)");
_Static_assert(RELU == 1, "layerType_t wire tag: RELU must stay 1 (append-only enum)");
_Static_assert(CONV1D == 2, "layerType_t wire tag: CONV1D must stay 2 (append-only enum)");
_Static_assert(CONV1D_TRANSPOSED == 3,
               "layerType_t wire tag: CONV1D_TRANSPOSED must stay 3 (append-only enum)");
_Static_assert(MAXPOOL1D == 4, "layerType_t wire tag: MAXPOOL1D must stay 4 (append-only enum)");
_Static_assert(AVGPOOL1D == 5, "layerType_t wire tag: AVGPOOL1D must stay 5 (append-only enum)");
_Static_assert(SOFTMAX == 6, "layerType_t wire tag: SOFTMAX must stay 6 (append-only enum)");
_Static_assert(FLATTEN == 7, "layerType_t wire tag: FLATTEN must stay 7 (append-only enum)");
_Static_assert(QUANTIZATION == 8,
               "layerType_t wire tag: QUANTIZATION must stay 8 (append-only enum)");
_Static_assert(ADAPTIVE_AVGPOOL1D == 9,
               "layerType_t wire tag: ADAPTIVE_AVGPOOL1D must stay 9 (append-only enum)");
_Static_assert(DROPOUT == 10, "layerType_t wire tag: DROPOUT must stay 10 (append-only enum)");
_Static_assert(LAYERNORM == 11, "layerType_t wire tag: LAYERNORM must stay 11 (append-only enum)");
_Static_assert(GROUPNORM == 12, "layerType_t wire tag: GROUPNORM must stay 12 (append-only enum)");
_Static_assert(BATCHNORM1D == 13,
               "layerType_t wire tag: BATCHNORM1D must stay 13 (append-only enum)");
_Static_assert(ADD == 14, "layerType_t wire tag: ADD must stay 14 (append-only enum)");
_Static_assert(CONV2D == 15, "layerType_t wire tag: CONV2D must stay 15 (append-only enum)");
_Static_assert(RELU6 == 16, "layerType_t wire tag: RELU6 must stay 16 (append-only enum)");
_Static_assert(GLOBAL_AVGPOOL2D == 17,
               "layerType_t wire tag: GLOBAL_AVGPOOL2D must stay 17 (append-only enum)");
_Static_assert(GELU == 18, "layerType_t wire tag: GELU must stay 18 (append-only enum)");
_Static_assert(CLS_POS_EMBED == 19,
               "layerType_t wire tag: CLS_POS_EMBED must stay 19 (append-only enum)");
_Static_assert(SELECT_TOKEN == 20,
               "layerType_t wire tag: SELECT_TOKEN must stay 20 (append-only enum)");
_Static_assert(MULTI_HEAD_ATTENTION == 21,
               "layerType_t wire tag: MULTI_HEAD_ATTENTION must stay 21 (append-only enum)");
_Static_assert(LAST_STEP == 22, "layerType_t wire tag: LAST_STEP must stay 22 (append-only enum)");
_Static_assert(LAYER_TYPE_COUNT == 23,
               "new layerType_t member: append it after the last one, move LAYER_TYPE_COUNT to "
               "it and add its wire-tag pin above");

/* The kernel record's uint8 padding tag IS the paddingType_t position
   (Serialize.c serializeKernel) -- append-only. */
_Static_assert(VALID == 0 && SAME == 1 && EXPLICIT == 2 && CAUSAL == 3,
               "paddingType_t wire tags must stay VALID 0, SAME 1, EXPLICIT 2, CAUSAL 3");

/* WIRE-FORMAT PINS (#serial): the serialized arithmetic record's uint8 tag IS the
   arithmeticType_t enum position (serializeArithmetic, Serialize.c) -- append-only. */
_Static_assert(ARITH_FLOAT32 == 0,
               "arithmeticType_t wire tag: ARITH_FLOAT32 must stay 0 (append-only enum)");
_Static_assert(ARITH_SYM_INT32 == 1,
               "arithmeticType_t wire tag: ARITH_SYM_INT32 must stay 1 (append-only enum)");
_Static_assert(ARITH_BFP == 2,
               "arithmeticType_t wire tag: ARITH_BFP must stay 2 (append-only enum)");
_Static_assert(ARITH_BFP + 1 == 3,
               "new arithmeticType_t member: append at the END and add its wire-tag pin above");

/* SERIALIZE_TEST_FILE_PATH is injected by the CMake target_compile_definitions
 * in test/unit/serial/CMakeLists.txt as an absolute path so the test does not
 * depend on the working directory (which differs between host runs and
 * Docker LSan runs). */
#define FILE_PATH SERIALIZE_TEST_FILE_PATH

void setUp(void) {}
void tearDown(void) {}

/*! LINEAR round trip. `lq` is reused verbatim to construct both the serial
 *  and the deserial mirror layer (both Owning, so each gets its own
 *  parameter tensors + outputQ/propLossQ copies). `biasGradMath` is
 *  bumped away from the uniform baseline so the four arithmetic fields are
 *  NOT all identical: a field-order bug in serializeLayer/deserializeLayer
 *  (e.g. weightGradMath and biasGradMath swapped) corrupts the file at that
 *  byte offset, which the read-back overwrite on the deserial side then
 *  exposes as a mismatch against the untouched serial-side value. */
static void testRoundTripLinear(void) {
    quantization_t *floatQ = quantizationInitFloat();

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.biasGradMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY};

    const rngKey_t serialKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t skeletonKey = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 0u);
    linearInit_t init = {.inFeatures = 4, .outFeatures = 3, .weightInit.key = &serialKey};

    layer_t *serialLayer = linearLayerInitOwning(&init, &lq);
    init.weightInit.key = &skeletonKey;
    layer_t *deserialLayer = linearLayerInitOwning(&init, &lq);

    linearConfig_t *serialCfg = serialLayer->config->linear;

    /* Grads are zero-initialized at construction; seed non-zero values on
     * the serial side only so a round trip that actually moves bytes is
     * distinguishable from one that leaves the (still-zero) deserial mirror
     * untouched. */
    size_t numberOfWeights = calcNumberOfElementsByTensor(serialCfg->weights->param);
    size_t numberOfBiases = calcNumberOfElementsByTensor(serialCfg->bias->param);

    float *weightGradSeed = reserveMemory(numberOfWeights * sizeof(float));
    for (size_t i = 0; i < numberOfWeights; i++) {
        weightGradSeed[i] = (float)i + 0.5f;
    }
    tensorFillFromFloatBuffer(serialCfg->weights->grad, weightGradSeed, numberOfWeights);

    float *biasGradSeed = reserveMemory(numberOfBiases * sizeof(float));
    for (size_t i = 0; i < numberOfBiases; i++) {
        biasGradSeed[i] = (float)i - 1.5f;
    }
    tensorFillFromFloatBuffer(serialCfg->bias->grad, biasGradSeed, numberOfBiases);

    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);

    linearConfig_t *deserialCfg = deserialLayer->config->linear;

    /* CAPTURE every assertion value before any free. */
    float *capturedSerialW = reserveMemory(numberOfWeights * sizeof(float));
    float *capturedDeserialW = reserveMemory(numberOfWeights * sizeof(float));
    float *capturedSerialWGrad = reserveMemory(numberOfWeights * sizeof(float));
    float *capturedDeserialWGrad = reserveMemory(numberOfWeights * sizeof(float));
    float *capturedSerialB = reserveMemory(numberOfBiases * sizeof(float));
    float *capturedDeserialB = reserveMemory(numberOfBiases * sizeof(float));
    float *capturedSerialBGrad = reserveMemory(numberOfBiases * sizeof(float));
    float *capturedDeserialBGrad = reserveMemory(numberOfBiases * sizeof(float));
    for (size_t i = 0; i < numberOfWeights; i++) {
        capturedSerialW[i] = ((float *)serialCfg->weights->param->data)[i];
        capturedDeserialW[i] = ((float *)deserialCfg->weights->param->data)[i];
        capturedSerialWGrad[i] = ((float *)serialCfg->weights->grad->data)[i];
        capturedDeserialWGrad[i] = ((float *)deserialCfg->weights->grad->data)[i];
    }
    for (size_t i = 0; i < numberOfBiases; i++) {
        capturedSerialB[i] = ((float *)serialCfg->bias->param->data)[i];
        capturedDeserialB[i] = ((float *)deserialCfg->bias->param->data)[i];
        capturedSerialBGrad[i] = ((float *)serialCfg->bias->grad->data)[i];
        capturedDeserialBGrad[i] = ((float *)deserialCfg->bias->grad->data)[i];
    }

    arithmetic_t capturedSerialForward = serialCfg->forwardMath;
    arithmetic_t capturedDeserialForward = deserialCfg->forwardMath;
    arithmetic_t capturedSerialWeightGrad = serialCfg->weightGradMath;
    arithmetic_t capturedDeserialWeightGrad = deserialCfg->weightGradMath;
    arithmetic_t capturedSerialBiasGrad = serialCfg->biasGradMath;
    arithmetic_t capturedDeserialBiasGrad = deserialCfg->biasGradMath;
    arithmetic_t capturedSerialPropLoss = serialCfg->propLossMath;
    arithmetic_t capturedDeserialPropLoss = deserialCfg->propLossMath;

    qtype_t capturedSerialOutputQ = serialCfg->outputQ->type;
    qtype_t capturedDeserialOutputQ = deserialCfg->outputQ->type;
    qtype_t capturedSerialPropLossQ = serialCfg->propLossQ->type;
    qtype_t capturedDeserialPropLossQ = deserialCfg->propLossQ->type;

    /* FREE in reverse-init order. */
    freeReservedMemory(biasGradSeed);
    freeReservedMemory(weightGradSeed);
    freeLinearLayer(deserialLayer);
    freeLinearLayer(serialLayer);
    freeQuantization(floatQ);

    /* ASSERT on captured. */
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialW, capturedDeserialW, numberOfWeights);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialWGrad, capturedDeserialWGrad, numberOfWeights);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialB, capturedDeserialB, numberOfBiases);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialBGrad, capturedDeserialBGrad, numberOfBiases);

    TEST_ASSERT_EQUAL(capturedSerialForward.type, capturedDeserialForward.type);
    TEST_ASSERT_EQUAL(capturedSerialForward.roundingMode, capturedDeserialForward.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialWeightGrad.type, capturedDeserialWeightGrad.type);
    TEST_ASSERT_EQUAL(capturedSerialWeightGrad.roundingMode,
                      capturedDeserialWeightGrad.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialBiasGrad.type, capturedDeserialBiasGrad.type);
    TEST_ASSERT_EQUAL(capturedSerialBiasGrad.roundingMode, capturedDeserialBiasGrad.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.type, capturedDeserialPropLoss.type);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.roundingMode, capturedDeserialPropLoss.roundingMode);

    /* Sanity: the override actually makes the four fields non-uniform. */
    TEST_ASSERT_EQUAL(ARITH_FLOAT32, capturedSerialForward.type);
    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, capturedSerialBiasGrad.type);

    TEST_ASSERT_EQUAL(capturedSerialOutputQ, capturedDeserialOutputQ);
    TEST_ASSERT_EQUAL(capturedSerialPropLossQ, capturedDeserialPropLossQ);

    freeReservedMemory(capturedSerialW);
    freeReservedMemory(capturedDeserialW);
    freeReservedMemory(capturedSerialWGrad);
    freeReservedMemory(capturedDeserialWGrad);
    freeReservedMemory(capturedSerialB);
    freeReservedMemory(capturedDeserialB);
    freeReservedMemory(capturedSerialBGrad);
    freeReservedMemory(capturedDeserialBGrad);
}

/*! LINEAR frozen round trip (#380 ODTS v3): both mirrors are built via the
 *  TRAINABLE_FALSE factory knob, so parameter_t.grad is NULL for weights AND
 *  bias on both sides. Pre-v3, serializeParameter/deserializeParameter always
 *  touched parameter->grad unconditionally -- a NULL-deref crash for a frozen
 *  model. The presence byte lets the wire skip the grad tensor entirely: param
 *  values round-trip byte-identical, no crash, and grad stays NULL. */
static void testRoundTripLinearFrozen(void) {
    quantization_t *floatQ = quantizationInitFloat();

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    const rngKey_t serialKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t skeletonKey = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 0u);
    linearInit_t init = {.inFeatures = 4,
                         .outFeatures = 3,
                         .trainable = TRAINABLE_FALSE,
                         .weightInit.key = &serialKey};

    layer_t *serialLayer = linearLayerInitOwning(&init, &lq);
    init.weightInit.key = &skeletonKey;
    layer_t *deserialLayer = linearLayerInitOwning(&init, &lq);

    linearConfig_t *serialCfg = serialLayer->config->linear;
    linearConfig_t *deserialCfg = deserialLayer->config->linear;

    size_t numberOfWeights = calcNumberOfElementsByTensor(serialCfg->weights->param);
    size_t numberOfBiases = calcNumberOfElementsByTensor(serialCfg->bias->param);

    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);

    /* CAPTURE every assertion value before any free. */
    bool capturedSerialWeightsGradNull = (serialCfg->weights->grad == NULL);
    bool capturedDeserialWeightsGradNull = (deserialCfg->weights->grad == NULL);
    bool capturedSerialBiasGradNull = (serialCfg->bias->grad == NULL);
    bool capturedDeserialBiasGradNull = (deserialCfg->bias->grad == NULL);

    float *capturedSerialW = reserveMemory(numberOfWeights * sizeof(float));
    float *capturedDeserialW = reserveMemory(numberOfWeights * sizeof(float));
    for (size_t i = 0; i < numberOfWeights; i++) {
        capturedSerialW[i] = ((float *)serialCfg->weights->param->data)[i];
        capturedDeserialW[i] = ((float *)deserialCfg->weights->param->data)[i];
    }
    float *capturedSerialB = reserveMemory(numberOfBiases * sizeof(float));
    float *capturedDeserialB = reserveMemory(numberOfBiases * sizeof(float));
    for (size_t i = 0; i < numberOfBiases; i++) {
        capturedSerialB[i] = ((float *)serialCfg->bias->param->data)[i];
        capturedDeserialB[i] = ((float *)deserialCfg->bias->param->data)[i];
    }

    /* FREE in reverse-init order. */
    freeLinearLayer(deserialLayer);
    freeLinearLayer(serialLayer);
    freeQuantization(floatQ);

    /* ASSERT on captured. */
    TEST_ASSERT_TRUE(capturedSerialWeightsGradNull);
    TEST_ASSERT_TRUE(capturedDeserialWeightsGradNull);
    TEST_ASSERT_TRUE(capturedSerialBiasGradNull);
    TEST_ASSERT_TRUE(capturedDeserialBiasGradNull);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialW, capturedDeserialW, numberOfWeights);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialB, capturedDeserialB, numberOfBiases);

    freeReservedMemory(capturedSerialW);
    freeReservedMemory(capturedDeserialW);
    freeReservedMemory(capturedSerialB);
    freeReservedMemory(capturedDeserialB);
}

/*! #391 (ODTS v7): a BIAS_FALSE Linear (cfg->bias == NULL, header-sanctioned)
 *  round-trips via the LINEAR record's hasBias presence byte. Two stacked
 *  layers with different feature counts: the no-bias record comes FIRST, so
 *  the biased layer's weights AND bias parsing correctly right after it is
 *  the stream-sync proof that hasBias=0 skips exactly the absent record. */
static void testRoundTripLinearNoBias(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    const rngKey_t serialKey0 = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t serialKey1 = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 1u);
    const rngKey_t skeletonKey0 = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 0u);
    const rngKey_t skeletonKey1 = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 1u);
    linearInit_t initNoBias = {
        .inFeatures = 4, .outFeatures = 3, .bias = BIAS_FALSE, .weightInit.key = &serialKey0};
    linearInit_t initBias = {.inFeatures = 3, .outFeatures = 2, .weightInit.key = &serialKey1};

    layer_t *serialNoBias = linearLayerInitOwning(&initNoBias, &lq);
    layer_t *serialBias = linearLayerInitOwning(&initBias, &lq);
    initNoBias.weightInit.key = &skeletonKey0;
    initBias.weightInit.key = &skeletonKey1;
    layer_t *deserialNoBias = linearLayerInitOwning(&initNoBias, &lq);
    layer_t *deserialBias = linearLayerInitOwning(&initBias, &lq);

    layer_t *serialModel[] = {serialNoBias, serialBias};
    layer_t *deserialModel[] = {deserialNoBias, deserialBias};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 2), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 2), f);
    fclose(f);

    linearConfig_t *serialNoBiasCfg = serialNoBias->config->linear;
    linearConfig_t *deserialNoBiasCfg = deserialNoBias->config->linear;
    linearConfig_t *serialBiasCfg = serialBias->config->linear;
    linearConfig_t *deserialBiasCfg = deserialBias->config->linear;

    /* CAPTURE every assertion value before any free. */
    bool capturedDeserialNoBiasIsNull = (deserialNoBiasCfg->bias == NULL);
    float capturedSerialNoBiasW[12], capturedDeserialNoBiasW[12];
    for (size_t i = 0; i < 12; i++) {
        capturedSerialNoBiasW[i] = ((float *)serialNoBiasCfg->weights->param->data)[i];
        capturedDeserialNoBiasW[i] = ((float *)deserialNoBiasCfg->weights->param->data)[i];
    }
    float capturedSerialW[6], capturedDeserialW[6];
    for (size_t i = 0; i < 6; i++) {
        capturedSerialW[i] = ((float *)serialBiasCfg->weights->param->data)[i];
        capturedDeserialW[i] = ((float *)deserialBiasCfg->weights->param->data)[i];
    }
    float capturedSerialB[2], capturedDeserialB[2];
    for (size_t i = 0; i < 2; i++) {
        capturedSerialB[i] = ((float *)serialBiasCfg->bias->param->data)[i];
        capturedDeserialB[i] = ((float *)deserialBiasCfg->bias->param->data)[i];
    }

    /* FREE in reverse-init order. */
    freeLinearLayer(deserialBias);
    freeLinearLayer(deserialNoBias);
    freeLinearLayer(serialBias);
    freeLinearLayer(serialNoBias);
    freeQuantization(floatQ);

    /* ASSERT on captured. */
    TEST_ASSERT_TRUE(capturedDeserialNoBiasIsNull);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialNoBiasW, capturedDeserialNoBiasW, 12);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialW, capturedDeserialW, 6);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialB, capturedDeserialB, 2);
}

/*! #391: the hasBias byte must MATCH the skeleton. file=1 into a no-bias
 *  skeleton would deserialize into a NULL parameter; file=0 into a biased
 *  skeleton would silently keep the skeleton's random-init bias. Both fail
 *  fast. One helper per layer type, both directions each. */
static void assertLinearBiasPresenceMismatchRejected(bias_t serialBias, bias_t skeletonBias) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    const rngKey_t serialKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t skeletonKey = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 0u);
    linearInit_t serialInit = {
        .inFeatures = 4, .outFeatures = 3, .bias = serialBias, .weightInit.key = &serialKey};
    linearInit_t skeletonInit = {
        .inFeatures = 4, .outFeatures = 3, .bias = skeletonBias, .weightInit.key = &skeletonKey};
    layer_t *serialLayer = linearLayerInitOwning(&serialInit, &lq);
    layer_t *skeletonLayer = linearLayerInitOwning(&skeletonInit, &lq);
    layer_t *serialModel[] = {serialLayer};
    layer_t *skeletonModel[] = {skeletonLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    ASSERT_EXITS_WITH_FAILURE(deserializeModel(&MODEL_CHAIN(skeletonModel, 1), f));
    fclose(f);

    freeLinearLayer(skeletonLayer);
    freeLinearLayer(serialLayer);
    freeQuantization(floatQ);
}

static void testDeserializeRejectsLinearBiasPresenceMismatch(void) {
    assertLinearBiasPresenceMismatchRejected(BIAS_FALSE, BIAS_TRUE);
    assertLinearBiasPresenceMismatchRejected(BIAS_TRUE, BIAS_FALSE);
}

static void assertConv1dBiasPresenceMismatchRejected(bias_t serialBias, bias_t skeletonBias) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    const rngKey_t serialKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t skeletonKey = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 0u);
    conv1dInit_t serialInit = {.inChannels = 2,
                               .outChannels = 3,
                               .kernelSize = 3,
                               .groups = 1,
                               .bias = serialBias,
                               .weightInit.key = &serialKey};
    conv1dInit_t skeletonInit = serialInit;
    skeletonInit.bias = skeletonBias;
    skeletonInit.weightInit.key = &skeletonKey;
    layer_t *serialLayer = conv1dLayerInitOwning(&serialInit, &lq);
    layer_t *skeletonLayer = conv1dLayerInitOwning(&skeletonInit, &lq);
    layer_t *serialModel[] = {serialLayer};
    layer_t *skeletonModel[] = {skeletonLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    ASSERT_EXITS_WITH_FAILURE(deserializeModel(&MODEL_CHAIN(skeletonModel, 1), f));
    fclose(f);

    freeConv1dLayer(skeletonLayer);
    freeConv1dLayer(serialLayer);
    freeQuantization(floatQ);
}

static void testDeserializeRejectsConv1dBiasPresenceMismatch(void) {
    assertConv1dBiasPresenceMismatchRejected(BIAS_FALSE, BIAS_TRUE);
    assertConv1dBiasPresenceMismatchRejected(BIAS_TRUE, BIAS_FALSE);
}

/*! An out-of-range paddingType byte must not reach the window geometry, which
 *  would silently give outputLength 0. */
static void testDeserializeRejectsConv1dPaddingTypeOutOfRange(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    const rngKey_t key = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    conv1dInit_t init = {.inChannels = 2,
                         .outChannels = 3,
                         .kernelSize = 3,
                         .groups = 1,
                         .bias = BIAS_TRUE,
                         .weightInit.key = &key};
    layer_t *serialLayer = conv1dLayerInitOwning(&init, &lq);
    layer_t *skeletonLayer = conv1dLayerInitOwning(&init, &lq);
    serialLayer->config->conv1d->kernel->paddingType = (paddingType_t)(CAUSAL + 1);
    layer_t *serialModel[] = {serialLayer};
    layer_t *skeletonModel[] = {skeletonLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    ASSERT_EXITS_WITH_OUTPUT(1, "deserializeKernel: paddingType 4 is out of range",
                             deserializeModel(&MODEL_CHAIN(skeletonModel, 1), f));
    fclose(f);

    freeConv1dLayer(skeletonLayer);
    freeConv1dLayer(serialLayer);
    freeQuantization(floatQ);
}

/*! The pools have no config validator, so the load-time byte check is their
 *  only guard against an out-of-range paddingType. */
static void testDeserializeRejectsMaxPool1dPaddingTypeOutOfRange(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    maxPool1dInit_t init = {.kernelSize = 3, .inputChannels = 4, .inputLength = 10, .stride = 2};
    layer_t *serialLayer = maxPool1dLayerInitOwning(&init, &lq);
    layer_t *skeletonLayer = maxPool1dLayerInitOwning(&init, &lq);
    serialLayer->config->maxPool1d->kernel->paddingType = (paddingType_t)(CAUSAL + 1);
    layer_t *serialModel[] = {serialLayer};
    layer_t *skeletonModel[] = {skeletonLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    ASSERT_EXITS_WITH_OUTPUT(1, "deserializeKernel: paddingType 4 is out of range",
                             deserializeModel(&MODEL_CHAIN(skeletonModel, 1), f));
    fclose(f);

    freeMaxPool1dLayer(skeletonLayer);
    freeMaxPool1dLayer(serialLayer);
    freeQuantization(floatQ);
}

/*! The same holds for CAUSAL, which is Conv1d only: the load-time check is
 *  the pools' only guard against it. */
static void testDeserializeRejectsCausalMaxPool1d(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    maxPool1dInit_t init = {.kernelSize = 3, .inputChannels = 4, .inputLength = 10, .stride = 2};
    layer_t *serialLayer = maxPool1dLayerInitOwning(&init, &lq);
    layer_t *skeletonLayer = maxPool1dLayerInitOwning(&init, &lq);
    serialLayer->config->maxPool1d->kernel->paddingType = CAUSAL;
    layer_t *serialModel[] = {serialLayer};
    layer_t *skeletonModel[] = {skeletonLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    ASSERT_EXITS_WITH_OUTPUT(1, "deserializeModel: MAXPOOL1D: CAUSAL padding is Conv1d only",
                             deserializeModel(&MODEL_CHAIN(skeletonModel, 1), f));
    fclose(f);

    freeMaxPool1dLayer(skeletonLayer);
    freeMaxPool1dLayer(serialLayer);
    freeQuantization(floatQ);
}

static void testDeserializeRejectsCausalAvgPool1d(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    avgPool1dInit_t init = {.kernelSize = 2, .stride = 2};
    layer_t *serialLayer = avgPool1dLayerInitOwning(&init, &lq);
    layer_t *skeletonLayer = avgPool1dLayerInitOwning(&init, &lq);
    serialLayer->config->avgPool1d->kernel->paddingType = CAUSAL;
    layer_t *serialModel[] = {serialLayer};
    layer_t *skeletonModel[] = {skeletonLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    ASSERT_EXITS_WITH_OUTPUT(1, "deserializeModel: AVGPOOL1D: CAUSAL padding is Conv1d only",
                             deserializeModel(&MODEL_CHAIN(skeletonModel, 1), f));
    fclose(f);

    freeAvgPool1dLayer(skeletonLayer);
    freeAvgPool1dLayer(serialLayer);
    freeQuantization(floatQ);
}

static void assertConv1dTransposedBiasPresenceMismatchRejected(bias_t serialBias,
                                                               bias_t skeletonBias) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    const rngKey_t serialKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t skeletonKey = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 0u);
    conv1dTransposedInit_t serialInit = {.inChannels = 2,
                                         .outChannels = 3,
                                         .kernelSize = 3,
                                         .groups = 1,
                                         .bias = serialBias,
                                         .weightInit.key = &serialKey};
    conv1dTransposedInit_t skeletonInit = serialInit;
    skeletonInit.bias = skeletonBias;
    skeletonInit.weightInit.key = &skeletonKey;
    layer_t *serialLayer = conv1dTransposedLayerInitOwning(&serialInit, &lq);
    layer_t *skeletonLayer = conv1dTransposedLayerInitOwning(&skeletonInit, &lq);
    layer_t *serialModel[] = {serialLayer};
    layer_t *skeletonModel[] = {skeletonLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    ASSERT_EXITS_WITH_FAILURE(deserializeModel(&MODEL_CHAIN(skeletonModel, 1), f));
    fclose(f);

    freeConv1dTransposedLayer(skeletonLayer);
    freeConv1dTransposedLayer(serialLayer);
    freeQuantization(floatQ);
}

static void testDeserializeRejectsConv1dTransposedBiasPresenceMismatch(void) {
    assertConv1dTransposedBiasPresenceMismatchRejected(BIAS_FALSE, BIAS_TRUE);
    assertConv1dTransposedBiasPresenceMismatchRejected(BIAS_TRUE, BIAS_FALSE);
}

/* Byte offset of the LINEAR hasBias byte in a 1-layer model of a frozen
 * FLOAT32 1x1 Linear: header 13 + tag 1 + weights record (hasGrad 1 + rank 4
 * + dims 8 + order 8 + qtype 1 + payload 4) = 40. Pinned by
 * testGoldenBytesModelLinearFrozenV7. */
#define LINEAR_1X1_FROZEN_HAS_BIAS_OFFSET 40

/*! #391: a hasBias byte other than 0/1 is corruption, not "absent". Without
 *  the range check, 2 would compare equal to a no-bias skeleton's "absent"
 *  (2 != 1) and parse on silently. */
static void testDeserializeRejectsLinearHasBiasByteOutOfRange(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    const rngKey_t serialKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t skeletonKey = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 0u);
    linearInit_t init = {.inFeatures = 1,
                         .outFeatures = 1,
                         .bias = BIAS_FALSE,
                         .trainable = TRAINABLE_FALSE,
                         .weightInit.key = &serialKey};
    layer_t *serialLayer = linearLayerInitOwning(&init, &lq);
    init.weightInit.key = &skeletonKey;
    layer_t *skeletonLayer = linearLayerInitOwning(&init, &lq);
    layer_t *serialModel[] = {serialLayer};
    layer_t *skeletonModel[] = {skeletonLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "r+b");
    fseek(f, LINEAR_1X1_FROZEN_HAS_BIAS_OFFSET, SEEK_SET);
    int originalByte = fgetc(f);
    fseek(f, LINEAR_1X1_FROZEN_HAS_BIAS_OFFSET, SEEK_SET);
    fputc(0x02, f);
    fclose(f);
    /* Offset self-check: the patched byte was the hasBias=0 byte. */
    TEST_ASSERT_EQUAL_INT(0x00, originalByte);

    f = fopen(FILE_PATH, "rb");
    ASSERT_EXITS_WITH_OUTPUT(1, "deserializeModel: LINEAR record hasBias 2 does not match",
                             deserializeModel(&MODEL_CHAIN(skeletonModel, 1), f));
    fclose(f);

    freeLinearLayer(skeletonLayer);
    freeLinearLayer(serialLayer);
    freeQuantization(floatQ);
}

/*! RELU round trip. `outputQ`/`propLossQ` are pure quantization_t configs
 *  (Relu owns no tensor keyed on them at construction time), so this is a
 *  safe place to exercise the two NEW quantization-payload fixes directly:
 *  SYM now round-trips `roundingMode` (previously dropped), and BOOL now
 *  round-trips as a type byte only (previously `exit(1)`). */
static void testRoundTripRelu(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symOutputQ = quantizationInitSym(4, SR_HALF_AWAY);
    quantization_t *boolPropLossQ = quantizationInitBool();

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.propLossMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY};
    lq.outputQ = symOutputQ;
    lq.propLossQ = boolPropLossQ;

    layer_t *serialLayer = reluLayerInitOwning(&lq);
    layer_t *deserialLayer = reluLayerInitOwning(&lq);

    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);

    reluConfig_t *serialCfg = serialLayer->config->relu;
    reluConfig_t *deserialCfg = deserialLayer->config->relu;

    arithmetic_t capturedSerialForward = serialCfg->forwardMath;
    arithmetic_t capturedDeserialForward = deserialCfg->forwardMath;
    arithmetic_t capturedSerialPropLoss = serialCfg->propLossMath;
    arithmetic_t capturedDeserialPropLoss = deserialCfg->propLossMath;

    qtype_t capturedSerialOutputQType = serialCfg->outputQ->type;
    qtype_t capturedDeserialOutputQType = deserialCfg->outputQ->type;
    symQConfig_t *serialOutputCfg = serialCfg->outputQ->qConfig;
    symQConfig_t *deserialOutputCfg = deserialCfg->outputQ->qConfig;
    float capturedSerialOutputScale = odtScaleToFloat(serialOutputCfg->scales[0]);
    float capturedDeserialOutputScale = odtScaleToFloat(deserialOutputCfg->scales[0]);
    uint8_t capturedSerialOutputQBits = serialOutputCfg->qBits;
    uint8_t capturedDeserialOutputQBits = deserialOutputCfg->qBits;
    roundingMode_t capturedSerialOutputRM = serialOutputCfg->roundingMode;
    roundingMode_t capturedDeserialOutputRM = deserialOutputCfg->roundingMode;

    qtype_t capturedSerialPropLossQType = serialCfg->propLossQ->type;
    qtype_t capturedDeserialPropLossQType = deserialCfg->propLossQ->type;

    freeReluLayer(deserialLayer);
    freeReluLayer(serialLayer);
    freeQuantization(boolPropLossQ);
    freeQuantization(symOutputQ);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL(capturedSerialForward.type, capturedDeserialForward.type);
    TEST_ASSERT_EQUAL(capturedSerialForward.roundingMode, capturedDeserialForward.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.type, capturedDeserialPropLoss.type);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.roundingMode, capturedDeserialPropLoss.roundingMode);
    /* Sanity: the override applied. */
    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, capturedSerialPropLoss.type);

    TEST_ASSERT_EQUAL(SYM, capturedSerialOutputQType);
    TEST_ASSERT_EQUAL(capturedSerialOutputQType, capturedDeserialOutputQType);
    TEST_ASSERT_EQUAL_FLOAT(capturedSerialOutputScale, capturedDeserialOutputScale);
    TEST_ASSERT_EQUAL(capturedSerialOutputQBits, capturedDeserialOutputQBits);
    TEST_ASSERT_EQUAL(capturedSerialOutputRM, capturedDeserialOutputRM);
    /* Sanity: not the SYM default (HALF_AWAY) — the roundingMode fix is live. */
    TEST_ASSERT_EQUAL(SR_HALF_AWAY, capturedSerialOutputRM);

    TEST_ASSERT_EQUAL(BOOL, capturedSerialPropLossQType);
    TEST_ASSERT_EQUAL(capturedSerialPropLossQType, capturedDeserialPropLossQType);
}

/*! RELU6 writes RELU's record under its own tag: it round-trips into a RELU6 skeleton, and a RELU
 *  skeleton refuses it, so a loaded model never silently loses its ceiling. */
static void testRelu6RoundTrips(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY};
    lq.propLossMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    layer_t *serialLayer = relu6LayerInitOwning(&lq);
    layerQuantInitUniform(&lq, floatQ);
    layer_t *deserialLayer = relu6LayerInitOwning(&lq);
    layer_t *reluLayer = reluLayerInitOwning(&lq);
    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};
    layer_t *reluModel[] = {reluLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);
    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);
    reluConfig_t got = *deserialLayer->config->relu;

    f = fopen(FILE_PATH, "rb");
    ASSERT_EXITS_WITH_OUTPUT(1,
                             "deserializeModel: record tag 16 does not match expected layer type 1",
                             deserializeModel(&MODEL_CHAIN(reluModel, 1), f));
    fclose(f);

    freeReluLayer(reluLayer);
    freeReluLayer(deserialLayer);
    freeReluLayer(serialLayer);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, got.forwardMath.type);
    TEST_ASSERT_EQUAL(SR_HALF_AWAY, got.forwardMath.roundingMode);
    TEST_ASSERT_EQUAL(ARITH_BFP, got.propLossMath.type);
}

/*! SOFTMAX round trip; outputQ carries a SYM_INT32 storage config (scale +
 *  roundingMode + qMaxBits), exercising that payload's field order once more
 *  under the new u8-tagged quantization record. */
static void testRoundTripSoftmax(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symIntOutputQ = quantizationInitSymInt32(SR_HALF_AWAY);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY};
    lq.outputQ = symIntOutputQ;

    layer_t *serialLayer = softmaxLayerInitOwning(&lq);
    layer_t *deserialLayer = softmaxLayerInitOwning(&lq);

    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);

    softmaxConfig_t *serialCfg = serialLayer->config->softmax;
    softmaxConfig_t *deserialCfg = deserialLayer->config->softmax;

    arithmetic_t capturedSerialForward = serialCfg->forwardMath;
    arithmetic_t capturedDeserialForward = deserialCfg->forwardMath;
    arithmetic_t capturedSerialPropLoss = serialCfg->propLossMath;
    arithmetic_t capturedDeserialPropLoss = deserialCfg->propLossMath;

    qtype_t capturedSerialOutputQType = serialCfg->outputQ->type;
    qtype_t capturedDeserialOutputQType = deserialCfg->outputQ->type;
    symInt32QConfig_t *serialOutputCfg = serialCfg->outputQ->qConfig;
    symInt32QConfig_t *deserialOutputCfg = deserialCfg->outputQ->qConfig;
    float capturedSerialOutputScale = odtScaleToFloat(serialOutputCfg->scale);
    float capturedDeserialOutputScale = odtScaleToFloat(deserialOutputCfg->scale);
    roundingMode_t capturedSerialOutputRM = serialOutputCfg->roundingMode;
    roundingMode_t capturedDeserialOutputRM = deserialOutputCfg->roundingMode;
    uint8_t capturedSerialOutputQMaxBits = serialOutputCfg->qMaxBits;
    uint8_t capturedDeserialOutputQMaxBits = deserialOutputCfg->qMaxBits;

    qtype_t capturedSerialPropLossQType = serialCfg->propLossQ->type;
    qtype_t capturedDeserialPropLossQType = deserialCfg->propLossQ->type;

    freeSoftmaxLayer(deserialLayer);
    freeSoftmaxLayer(serialLayer);
    freeQuantization(symIntOutputQ);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL(capturedSerialForward.type, capturedDeserialForward.type);
    TEST_ASSERT_EQUAL(capturedSerialForward.roundingMode, capturedDeserialForward.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.type, capturedDeserialPropLoss.type);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.roundingMode, capturedDeserialPropLoss.roundingMode);
    /* Sanity: the override applied. */
    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, capturedSerialForward.type);

    TEST_ASSERT_EQUAL(SYM_INT32, capturedSerialOutputQType);
    TEST_ASSERT_EQUAL(capturedSerialOutputQType, capturedDeserialOutputQType);
    TEST_ASSERT_EQUAL_FLOAT(capturedSerialOutputScale, capturedDeserialOutputScale);
    TEST_ASSERT_EQUAL(capturedSerialOutputRM, capturedDeserialOutputRM);
    TEST_ASSERT_EQUAL(capturedSerialOutputQMaxBits, capturedDeserialOutputQMaxBits);

    TEST_ASSERT_EQUAL(capturedSerialPropLossQType, capturedDeserialPropLossQType);
}

/*! FLATTEN carries no payload (tag only). Embedding it before a Relu layer
 *  proves the zero-byte record does not shift the next record's alignment. */
static void testRoundTripFlatten(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY};

    layer_t *serialFlatten = flattenLayerInit();
    layer_t *serialRelu = reluLayerInitOwning(&lq);
    layer_t *serialModel[] = {serialFlatten, serialRelu};

    layer_t *deserialFlatten = flattenLayerInit();
    layer_t *deserialRelu = reluLayerInitOwning(&lq);
    layer_t *deserialModel[] = {deserialFlatten, deserialRelu};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 2), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 2), f);
    fclose(f);

    reluConfig_t *serialCfg = serialRelu->config->relu;
    reluConfig_t *deserialCfg = deserialRelu->config->relu;

    layerType_t capturedSerialFlattenType = serialFlatten->type;
    layerType_t capturedDeserialFlattenType = deserialFlatten->type;
    arithmetic_t capturedSerialForward = serialCfg->forwardMath;
    arithmetic_t capturedDeserialForward = deserialCfg->forwardMath;
    arithmetic_t capturedSerialPropLoss = serialCfg->propLossMath;
    arithmetic_t capturedDeserialPropLoss = deserialCfg->propLossMath;
    qtype_t capturedSerialOutputQType = serialCfg->outputQ->type;
    qtype_t capturedDeserialOutputQType = deserialCfg->outputQ->type;

    freeReluLayer(deserialRelu);
    freeFlattenLayer(deserialFlatten);
    freeReluLayer(serialRelu);
    freeFlattenLayer(serialFlatten);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL(FLATTEN, capturedSerialFlattenType);
    TEST_ASSERT_EQUAL(FLATTEN, capturedDeserialFlattenType);

    TEST_ASSERT_EQUAL(capturedSerialForward.type, capturedDeserialForward.type);
    TEST_ASSERT_EQUAL(capturedSerialForward.roundingMode, capturedDeserialForward.roundingMode);
    /* Sanity: the override applied — proves Flatten's zero-byte record did
     * not desync the following Relu record. */
    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, capturedSerialForward.type);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.type, capturedDeserialPropLoss.type);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.roundingMode, capturedDeserialPropLoss.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialOutputQType, capturedDeserialOutputQType);
}

/*! CONV1D round trip. Non-trivial geometry (kernel size 3, stride 2, EXPLICIT
 *  padding=1, groups=1) exercises every kernel_t field + the groups scalar;
 *  a second, no-bias layer in the same 2-layer model exercises the
 *  bias-flag=0 path (weights round-trip correctly right after a record whose
 *  own bias sub-record was skipped) without desyncing. `biasGradMath` is
 *  bumped to SYM_INT32 so the four arithmetic fields are not all identical
 *  (field-order-swap detector, same pattern as testRoundTripLinear). */
static void testRoundTripConv1d(void) {
    quantization_t *floatQ = quantizationInitFloat();

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.biasGradMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY};

    const rngKey_t serialKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t skeletonKey = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 0u);
    conv1dInit_t initBias = {
        .inChannels = 4,
        .outChannels = 6,
        .kernelSize = 3,
        .stride = 2,
        .padding = EXPLICIT,
        .paddingAmount = 1,
        .groups = 1,
        .bias = BIAS_TRUE,
        .weightInit.key = &serialKey,
    };
    conv1dInit_t initNoBias = initBias;
    initNoBias.bias = BIAS_FALSE;

    layer_t *serialBias = conv1dLayerInitOwning(&initBias, &lq);
    initBias.weightInit.key = &skeletonKey;
    layer_t *deserialBias = conv1dLayerInitOwning(&initBias, &lq);
    layer_t *serialNoBias = conv1dLayerInitOwning(&initNoBias, &lq);
    initNoBias.weightInit.key = &skeletonKey;
    layer_t *deserialNoBias = conv1dLayerInitOwning(&initNoBias, &lq);

    conv1dConfig_t *serialBiasCfg = serialBias->config->conv1d;
    conv1dConfig_t *serialNoBiasCfg = serialNoBias->config->conv1d;

    /* Grads are zero at construction; Conv1d backward is FLOAT32-only
     * regardless of profile (Conv1dApi.c). Seed non-zero so the round trip
     * is distinguishable from a no-op. */
    size_t numberOfWeights = calcNumberOfElementsByTensor(serialBiasCfg->weights->param);
    float *weightGradSeed = reserveMemory(numberOfWeights * sizeof(float));
    for (size_t i = 0; i < numberOfWeights; i++) {
        weightGradSeed[i] = (float)i + 0.25f;
    }
    tensorFillFromFloatBuffer(serialBiasCfg->weights->grad, weightGradSeed, numberOfWeights);
    tensorFillFromFloatBuffer(serialNoBiasCfg->weights->grad, weightGradSeed, numberOfWeights);

    size_t numberOfBiases = calcNumberOfElementsByTensor(serialBiasCfg->bias->param);
    float *biasGradSeed = reserveMemory(numberOfBiases * sizeof(float));
    for (size_t i = 0; i < numberOfBiases; i++) {
        biasGradSeed[i] = (float)i - 0.75f;
    }
    tensorFillFromFloatBuffer(serialBiasCfg->bias->grad, biasGradSeed, numberOfBiases);

    layer_t *serialModel[] = {serialBias, serialNoBias};
    layer_t *deserialModel[] = {deserialBias, deserialNoBias};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 2), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 2), f);
    fclose(f);

    conv1dConfig_t *deserialBiasCfg = deserialBias->config->conv1d;
    conv1dConfig_t *deserialNoBiasCfg = deserialNoBias->config->conv1d;

    /* CAPTURE every assertion value before any free. */
    kernel_t capturedSerialKernel = *serialBiasCfg->kernel;
    kernel_t capturedDeserialKernel = *deserialBiasCfg->kernel;
    size_t capturedSerialGroups = serialBiasCfg->groups;
    size_t capturedDeserialGroups = deserialBiasCfg->groups;

    float *capturedSerialW = reserveMemory(numberOfWeights * sizeof(float));
    float *capturedDeserialW = reserveMemory(numberOfWeights * sizeof(float));
    float *capturedSerialWGrad = reserveMemory(numberOfWeights * sizeof(float));
    float *capturedDeserialWGrad = reserveMemory(numberOfWeights * sizeof(float));
    for (size_t i = 0; i < numberOfWeights; i++) {
        capturedSerialW[i] = ((float *)serialBiasCfg->weights->param->data)[i];
        capturedDeserialW[i] = ((float *)deserialBiasCfg->weights->param->data)[i];
        capturedSerialWGrad[i] = ((float *)serialBiasCfg->weights->grad->data)[i];
        capturedDeserialWGrad[i] = ((float *)deserialBiasCfg->weights->grad->data)[i];
    }

    float *capturedSerialB = reserveMemory(numberOfBiases * sizeof(float));
    float *capturedDeserialB = reserveMemory(numberOfBiases * sizeof(float));
    float *capturedSerialBGrad = reserveMemory(numberOfBiases * sizeof(float));
    float *capturedDeserialBGrad = reserveMemory(numberOfBiases * sizeof(float));
    for (size_t i = 0; i < numberOfBiases; i++) {
        capturedSerialB[i] = ((float *)serialBiasCfg->bias->param->data)[i];
        capturedDeserialB[i] = ((float *)deserialBiasCfg->bias->param->data)[i];
        capturedSerialBGrad[i] = ((float *)serialBiasCfg->bias->grad->data)[i];
        capturedDeserialBGrad[i] = ((float *)deserialBiasCfg->bias->grad->data)[i];
    }

    arithmetic_t capturedSerialForward = serialBiasCfg->forwardMath;
    arithmetic_t capturedDeserialForward = deserialBiasCfg->forwardMath;
    arithmetic_t capturedSerialWeightGrad = serialBiasCfg->weightGradMath;
    arithmetic_t capturedDeserialWeightGrad = deserialBiasCfg->weightGradMath;
    arithmetic_t capturedSerialBiasGrad = serialBiasCfg->biasGradMath;
    arithmetic_t capturedDeserialBiasGrad = deserialBiasCfg->biasGradMath;
    arithmetic_t capturedSerialPropLoss = serialBiasCfg->propLossMath;
    arithmetic_t capturedDeserialPropLoss = deserialBiasCfg->propLossMath;

    qtype_t capturedSerialOutputQ = serialBiasCfg->outputQ->type;
    qtype_t capturedDeserialOutputQ = deserialBiasCfg->outputQ->type;
    qtype_t capturedSerialPropLossQ = serialBiasCfg->propLossQ->type;
    qtype_t capturedDeserialPropLossQ = deserialBiasCfg->propLossQ->type;

    bool capturedDeserialNoBiasIsNull = (deserialNoBiasCfg->bias == NULL);
    size_t numberOfNoBiasWeights = calcNumberOfElementsByTensor(serialNoBiasCfg->weights->param);
    float *capturedSerialNoBiasW = reserveMemory(numberOfNoBiasWeights * sizeof(float));
    float *capturedDeserialNoBiasW = reserveMemory(numberOfNoBiasWeights * sizeof(float));
    for (size_t i = 0; i < numberOfNoBiasWeights; i++) {
        capturedSerialNoBiasW[i] = ((float *)serialNoBiasCfg->weights->param->data)[i];
        capturedDeserialNoBiasW[i] = ((float *)deserialNoBiasCfg->weights->param->data)[i];
    }

    /* FREE in reverse-init order. */
    freeReservedMemory(biasGradSeed);
    freeReservedMemory(weightGradSeed);
    freeConv1dLayer(deserialNoBias);
    freeConv1dLayer(serialNoBias);
    freeConv1dLayer(deserialBias);
    freeConv1dLayer(serialBias);
    freeQuantization(floatQ);

    /* ASSERT on captured. */
    TEST_ASSERT_EQUAL(3, capturedSerialKernel.size);
    TEST_ASSERT_EQUAL(capturedSerialKernel.size, capturedDeserialKernel.size);
    TEST_ASSERT_EQUAL(EXPLICIT, capturedSerialKernel.paddingType);
    TEST_ASSERT_EQUAL(capturedSerialKernel.paddingType, capturedDeserialKernel.paddingType);
    TEST_ASSERT_EQUAL(2, capturedSerialKernel.stride);
    TEST_ASSERT_EQUAL(capturedSerialKernel.stride, capturedDeserialKernel.stride);
    TEST_ASSERT_EQUAL(capturedSerialKernel.dilation, capturedDeserialKernel.dilation);
    TEST_ASSERT_EQUAL(1, capturedSerialKernel.padding);
    TEST_ASSERT_EQUAL(capturedSerialKernel.padding, capturedDeserialKernel.padding);

    TEST_ASSERT_EQUAL(1, capturedSerialGroups);
    TEST_ASSERT_EQUAL(capturedSerialGroups, capturedDeserialGroups);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialW, capturedDeserialW, numberOfWeights);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialWGrad, capturedDeserialWGrad, numberOfWeights);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialB, capturedDeserialB, numberOfBiases);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialBGrad, capturedDeserialBGrad, numberOfBiases);

    TEST_ASSERT_EQUAL(capturedSerialForward.type, capturedDeserialForward.type);
    TEST_ASSERT_EQUAL(capturedSerialForward.roundingMode, capturedDeserialForward.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialWeightGrad.type, capturedDeserialWeightGrad.type);
    TEST_ASSERT_EQUAL(capturedSerialWeightGrad.roundingMode,
                      capturedDeserialWeightGrad.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialBiasGrad.type, capturedDeserialBiasGrad.type);
    TEST_ASSERT_EQUAL(capturedSerialBiasGrad.roundingMode, capturedDeserialBiasGrad.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.type, capturedDeserialPropLoss.type);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.roundingMode, capturedDeserialPropLoss.roundingMode);
    /* Sanity: the override actually makes the four fields non-uniform. */
    TEST_ASSERT_EQUAL(ARITH_FLOAT32, capturedSerialForward.type);
    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, capturedSerialBiasGrad.type);

    TEST_ASSERT_EQUAL(capturedSerialOutputQ, capturedDeserialOutputQ);
    TEST_ASSERT_EQUAL(capturedSerialPropLossQ, capturedDeserialPropLossQ);

    /* No-bias variant: bias stays NULL on both sides (deserializeLayer never
     * reads into a NULL bias pointer when hasBias=0); its weights (the record
     * right after the with-bias layer's own record) round-trip correctly,
     * proving no desync between the two CONV1D records. */
    TEST_ASSERT_TRUE(capturedDeserialNoBiasIsNull);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialNoBiasW, capturedDeserialNoBiasW,
                                  numberOfNoBiasWeights);

    freeReservedMemory(capturedSerialNoBiasW);
    freeReservedMemory(capturedDeserialNoBiasW);
    freeReservedMemory(capturedSerialW);
    freeReservedMemory(capturedDeserialW);
    freeReservedMemory(capturedSerialWGrad);
    freeReservedMemory(capturedDeserialWGrad);
    freeReservedMemory(capturedSerialB);
    freeReservedMemory(capturedDeserialB);
    freeReservedMemory(capturedSerialBGrad);
    freeReservedMemory(capturedDeserialBGrad);
}

/*! CONV1D_TRANSPOSED round trip: CONV1D layout + outputPadding. Non-trivial
 *  geometry (kernel size 3, stride 2, outputPadding 1 < max(stride,
 *  dilation)=2, groups 1); Phase-1 only supports VALID padding for this
 *  layer. `weightGradMath` bumped to SYM_INT32 for the field-order-swap
 *  detector. */
static void testRoundTripConv1dTransposed(void) {
    quantization_t *floatQ = quantizationInitFloat();

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.weightGradMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY};

    const rngKey_t serialKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t skeletonKey = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 0u);
    conv1dTransposedInit_t init = {
        .inChannels = 4,
        .outChannels = 6,
        .kernelSize = 3,
        .stride = 2,
        .groups = 1,
        .outputPadding = 1,
        .bias = BIAS_TRUE,
        .weightInit.key = &serialKey,
    };

    layer_t *serialLayer = conv1dTransposedLayerInitOwning(&init, &lq);
    init.weightInit.key = &skeletonKey;
    layer_t *deserialLayer = conv1dTransposedLayerInitOwning(&init, &lq);

    conv1dTransposedConfig_t *serialCfg = serialLayer->config->conv1dTransposed;

    size_t numberOfWeights = calcNumberOfElementsByTensor(serialCfg->weights->param);
    float *weightGradSeed = reserveMemory(numberOfWeights * sizeof(float));
    for (size_t i = 0; i < numberOfWeights; i++) {
        weightGradSeed[i] = (float)i + 0.5f;
    }
    tensorFillFromFloatBuffer(serialCfg->weights->grad, weightGradSeed, numberOfWeights);

    size_t numberOfBiases = calcNumberOfElementsByTensor(serialCfg->bias->param);
    float *biasGradSeed = reserveMemory(numberOfBiases * sizeof(float));
    for (size_t i = 0; i < numberOfBiases; i++) {
        biasGradSeed[i] = (float)i - 1.0f;
    }
    tensorFillFromFloatBuffer(serialCfg->bias->grad, biasGradSeed, numberOfBiases);

    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);

    conv1dTransposedConfig_t *deserialCfg = deserialLayer->config->conv1dTransposed;

    kernel_t capturedSerialKernel = *serialCfg->kernel;
    kernel_t capturedDeserialKernel = *deserialCfg->kernel;
    size_t capturedSerialGroups = serialCfg->groups;
    size_t capturedDeserialGroups = deserialCfg->groups;
    size_t capturedSerialOutputPadding = serialCfg->outputPadding;
    size_t capturedDeserialOutputPadding = deserialCfg->outputPadding;

    float *capturedSerialW = reserveMemory(numberOfWeights * sizeof(float));
    float *capturedDeserialW = reserveMemory(numberOfWeights * sizeof(float));
    float *capturedSerialWGrad = reserveMemory(numberOfWeights * sizeof(float));
    float *capturedDeserialWGrad = reserveMemory(numberOfWeights * sizeof(float));
    for (size_t i = 0; i < numberOfWeights; i++) {
        capturedSerialW[i] = ((float *)serialCfg->weights->param->data)[i];
        capturedDeserialW[i] = ((float *)deserialCfg->weights->param->data)[i];
        capturedSerialWGrad[i] = ((float *)serialCfg->weights->grad->data)[i];
        capturedDeserialWGrad[i] = ((float *)deserialCfg->weights->grad->data)[i];
    }
    float *capturedSerialB = reserveMemory(numberOfBiases * sizeof(float));
    float *capturedDeserialB = reserveMemory(numberOfBiases * sizeof(float));
    float *capturedSerialBGrad = reserveMemory(numberOfBiases * sizeof(float));
    float *capturedDeserialBGrad = reserveMemory(numberOfBiases * sizeof(float));
    for (size_t i = 0; i < numberOfBiases; i++) {
        capturedSerialB[i] = ((float *)serialCfg->bias->param->data)[i];
        capturedDeserialB[i] = ((float *)deserialCfg->bias->param->data)[i];
        capturedSerialBGrad[i] = ((float *)serialCfg->bias->grad->data)[i];
        capturedDeserialBGrad[i] = ((float *)deserialCfg->bias->grad->data)[i];
    }

    arithmetic_t capturedSerialForward = serialCfg->forwardMath;
    arithmetic_t capturedDeserialForward = deserialCfg->forwardMath;
    arithmetic_t capturedSerialWeightGrad = serialCfg->weightGradMath;
    arithmetic_t capturedDeserialWeightGrad = deserialCfg->weightGradMath;
    arithmetic_t capturedSerialBiasGrad = serialCfg->biasGradMath;
    arithmetic_t capturedDeserialBiasGrad = deserialCfg->biasGradMath;
    arithmetic_t capturedSerialPropLoss = serialCfg->propLossMath;
    arithmetic_t capturedDeserialPropLoss = deserialCfg->propLossMath;

    qtype_t capturedSerialOutputQ = serialCfg->outputQ->type;
    qtype_t capturedDeserialOutputQ = deserialCfg->outputQ->type;
    qtype_t capturedSerialPropLossQ = serialCfg->propLossQ->type;
    qtype_t capturedDeserialPropLossQ = deserialCfg->propLossQ->type;

    freeConv1dTransposedLayer(deserialLayer);
    freeConv1dTransposedLayer(serialLayer);
    freeReservedMemory(biasGradSeed);
    freeReservedMemory(weightGradSeed);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL(3, capturedSerialKernel.size);
    TEST_ASSERT_EQUAL(capturedSerialKernel.size, capturedDeserialKernel.size);
    TEST_ASSERT_EQUAL(capturedSerialKernel.paddingType, capturedDeserialKernel.paddingType);
    TEST_ASSERT_EQUAL(2, capturedSerialKernel.stride);
    TEST_ASSERT_EQUAL(capturedSerialKernel.stride, capturedDeserialKernel.stride);
    TEST_ASSERT_EQUAL(capturedSerialKernel.dilation, capturedDeserialKernel.dilation);
    TEST_ASSERT_EQUAL(capturedSerialKernel.padding, capturedDeserialKernel.padding);

    TEST_ASSERT_EQUAL(1, capturedSerialGroups);
    TEST_ASSERT_EQUAL(capturedSerialGroups, capturedDeserialGroups);
    TEST_ASSERT_EQUAL(1, capturedSerialOutputPadding);
    TEST_ASSERT_EQUAL(capturedSerialOutputPadding, capturedDeserialOutputPadding);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialW, capturedDeserialW, numberOfWeights);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialWGrad, capturedDeserialWGrad, numberOfWeights);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialB, capturedDeserialB, numberOfBiases);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialBGrad, capturedDeserialBGrad, numberOfBiases);

    TEST_ASSERT_EQUAL(capturedSerialForward.type, capturedDeserialForward.type);
    TEST_ASSERT_EQUAL(capturedSerialForward.roundingMode, capturedDeserialForward.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialWeightGrad.type, capturedDeserialWeightGrad.type);
    TEST_ASSERT_EQUAL(capturedSerialWeightGrad.roundingMode,
                      capturedDeserialWeightGrad.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialBiasGrad.type, capturedDeserialBiasGrad.type);
    TEST_ASSERT_EQUAL(capturedSerialBiasGrad.roundingMode, capturedDeserialBiasGrad.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.type, capturedDeserialPropLoss.type);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.roundingMode, capturedDeserialPropLoss.roundingMode);
    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, capturedSerialWeightGrad.type);

    TEST_ASSERT_EQUAL(capturedSerialOutputQ, capturedDeserialOutputQ);
    TEST_ASSERT_EQUAL(capturedSerialPropLossQ, capturedDeserialPropLossQ);

    freeReservedMemory(capturedSerialW);
    freeReservedMemory(capturedDeserialW);
    freeReservedMemory(capturedSerialWGrad);
    freeReservedMemory(capturedDeserialWGrad);
    freeReservedMemory(capturedSerialB);
    freeReservedMemory(capturedDeserialB);
    freeReservedMemory(capturedSerialBGrad);
    freeReservedMemory(capturedDeserialBGrad);
}

/*! MAXPOOL1D round trip: non-trivial kernel (size 3, stride 2, VALID);
 *  argmaxIndices is runtime state and is deliberately NOT asserted (brief:
 *  not serialized). `propLossMath` bumped to SYM_INT32. */
static void testRoundTripMaxPool1d(void) {
    quantization_t *floatQ = quantizationInitFloat();

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.propLossMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY};

    maxPool1dInit_t init = {
        .kernelSize = 3,
        .inputChannels = 4,
        .inputLength = 10,
        .stride = 2,
    };

    layer_t *serialLayer = maxPool1dLayerInitOwning(&init, &lq);
    layer_t *deserialLayer = maxPool1dLayerInitOwning(&init, &lq);

    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);

    maxPool1dConfig_t *serialCfg = serialLayer->config->maxPool1d;
    maxPool1dConfig_t *deserialCfg = deserialLayer->config->maxPool1d;

    kernel_t capturedSerialKernel = *serialCfg->kernel;
    kernel_t capturedDeserialKernel = *deserialCfg->kernel;
    arithmetic_t capturedSerialForward = serialCfg->forwardMath;
    arithmetic_t capturedDeserialForward = deserialCfg->forwardMath;
    arithmetic_t capturedSerialPropLoss = serialCfg->propLossMath;
    arithmetic_t capturedDeserialPropLoss = deserialCfg->propLossMath;
    qtype_t capturedSerialOutputQ = serialCfg->outputQ->type;
    qtype_t capturedDeserialOutputQ = deserialCfg->outputQ->type;
    qtype_t capturedSerialPropLossQ = serialCfg->propLossQ->type;
    qtype_t capturedDeserialPropLossQ = deserialCfg->propLossQ->type;

    freeMaxPool1dLayer(deserialLayer);
    freeMaxPool1dLayer(serialLayer);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL(3, capturedSerialKernel.size);
    TEST_ASSERT_EQUAL(capturedSerialKernel.size, capturedDeserialKernel.size);
    TEST_ASSERT_EQUAL(VALID, capturedSerialKernel.paddingType);
    TEST_ASSERT_EQUAL(capturedSerialKernel.paddingType, capturedDeserialKernel.paddingType);
    TEST_ASSERT_EQUAL(2, capturedSerialKernel.stride);
    TEST_ASSERT_EQUAL(capturedSerialKernel.stride, capturedDeserialKernel.stride);
    TEST_ASSERT_EQUAL(capturedSerialKernel.dilation, capturedDeserialKernel.dilation);
    TEST_ASSERT_EQUAL(capturedSerialKernel.padding, capturedDeserialKernel.padding);

    TEST_ASSERT_EQUAL(capturedSerialForward.type, capturedDeserialForward.type);
    TEST_ASSERT_EQUAL(capturedSerialForward.roundingMode, capturedDeserialForward.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.type, capturedDeserialPropLoss.type);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.roundingMode, capturedDeserialPropLoss.roundingMode);
    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, capturedSerialPropLoss.type);

    TEST_ASSERT_EQUAL(capturedSerialOutputQ, capturedDeserialOutputQ);
    TEST_ASSERT_EQUAL(capturedSerialPropLossQ, capturedDeserialPropLossQ);
}

/*! AVGPOOL1D round trip: non-trivial kernel (size 3, stride 2, VALID).
 *  `forwardMath` bumped to SYM_INT32. */
static void testRoundTripAvgPool1d(void) {
    quantization_t *floatQ = quantizationInitFloat();

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY};

    avgPool1dInit_t init = {
        .kernelSize = 3,
        .stride = 2,
    };

    layer_t *serialLayer = avgPool1dLayerInitOwning(&init, &lq);
    layer_t *deserialLayer = avgPool1dLayerInitOwning(&init, &lq);

    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);

    avgPool1dConfig_t *serialCfg = serialLayer->config->avgPool1d;
    avgPool1dConfig_t *deserialCfg = deserialLayer->config->avgPool1d;

    kernel_t capturedSerialKernel = *serialCfg->kernel;
    kernel_t capturedDeserialKernel = *deserialCfg->kernel;
    arithmetic_t capturedSerialForward = serialCfg->forwardMath;
    arithmetic_t capturedDeserialForward = deserialCfg->forwardMath;
    arithmetic_t capturedSerialPropLoss = serialCfg->propLossMath;
    arithmetic_t capturedDeserialPropLoss = deserialCfg->propLossMath;
    qtype_t capturedSerialOutputQ = serialCfg->outputQ->type;
    qtype_t capturedDeserialOutputQ = deserialCfg->outputQ->type;
    qtype_t capturedSerialPropLossQ = serialCfg->propLossQ->type;
    qtype_t capturedDeserialPropLossQ = deserialCfg->propLossQ->type;

    freeAvgPool1dLayer(deserialLayer);
    freeAvgPool1dLayer(serialLayer);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL(3, capturedSerialKernel.size);
    TEST_ASSERT_EQUAL(capturedSerialKernel.size, capturedDeserialKernel.size);
    TEST_ASSERT_EQUAL(VALID, capturedSerialKernel.paddingType);
    TEST_ASSERT_EQUAL(capturedSerialKernel.paddingType, capturedDeserialKernel.paddingType);
    TEST_ASSERT_EQUAL(2, capturedSerialKernel.stride);
    TEST_ASSERT_EQUAL(capturedSerialKernel.stride, capturedDeserialKernel.stride);
    TEST_ASSERT_EQUAL(capturedSerialKernel.dilation, capturedDeserialKernel.dilation);
    TEST_ASSERT_EQUAL(capturedSerialKernel.padding, capturedDeserialKernel.padding);

    TEST_ASSERT_EQUAL(capturedSerialForward.type, capturedDeserialForward.type);
    TEST_ASSERT_EQUAL(capturedSerialForward.roundingMode, capturedDeserialForward.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.type, capturedDeserialPropLoss.type);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.roundingMode, capturedDeserialPropLoss.roundingMode);
    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, capturedSerialForward.type);

    TEST_ASSERT_EQUAL(capturedSerialOutputQ, capturedDeserialOutputQ);
    TEST_ASSERT_EQUAL(capturedSerialPropLossQ, capturedDeserialPropLossQ);
}

/*! GLOBAL_AVGPOOL2D writes only the layer tail (the area comes from the input at run time):
 *  both arithmetic slots, including their rounding modes, and the wire configs come back. */
static void testGlobalAvgPool2dRoundTrips(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY};
    lq.propLossMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY};
    lq.outputQ = symQ;
    layer_t *serialLayer = globalAvgPool2dLayerInitOwning(&lq);
    layerQuantInitUniform(&lq, floatQ);
    lq.outputQ = symQ;
    layer_t *deserialLayer = globalAvgPool2dLayerInitOwning(&lq);
    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);
    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);
    globalAvgPool2dConfig_t got = *deserialLayer->config->globalAvgPool2d;
    qtype_t gotOutputQ = got.outputQ->type;
    uint8_t gotOutputBits = ((symInt32QConfig_t *)got.outputQ->qConfig)->qMaxBits;
    qtype_t gotPropLossQ = got.propLossQ->type;

    freeGlobalAvgPool2dLayer(deserialLayer);
    freeGlobalAvgPool2dLayer(serialLayer);
    freeQuantization(symQ);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, got.forwardMath.type);
    TEST_ASSERT_EQUAL(SR_HALF_AWAY, got.forwardMath.roundingMode);
    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, got.propLossMath.type);
    TEST_ASSERT_EQUAL(HALF_AWAY, got.propLossMath.roundingMode);
    TEST_ASSERT_EQUAL(SYM_INT32, gotOutputQ);
    TEST_ASSERT_EQUAL_UINT8(8, gotOutputBits);
    TEST_ASSERT_EQUAL(FLOAT32, gotPropLossQ);
}

/*! CLS_POS_EMBED writes the class token, the position table and the layer tail: the values of
 *  both tensors (the skeleton draws other ones from another key) and both arithmetic slots
 *  with their rounding modes come back. */
static void testClsPosEmbedRoundTrips(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    quantization_t *skeletonSymQ = quantizationInitSymInt32WithBits(HALF_AWAY, 12);
    const rngKey_t serialKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t skeletonKey = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 0u);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY};
    lq.propLossMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    lq.outputQ = symQ;
    layer_t *serialLayer = clsPosEmbedLayerInitOwning(
        &(clsPosEmbedInit_t){.embedDim = 3, .numTokens = 4, .weightInit.key = &serialKey}, &lq);
    layerQuantInitUniform(&lq, floatQ);
    lq.outputQ = skeletonSymQ;
    layer_t *deserialLayer = clsPosEmbedLayerInitOwning(
        &(clsPosEmbedInit_t){.embedDim = 3, .numTokens = 4, .weightInit.key = &skeletonKey}, &lq);
    float sentCls[3];
    float sentPos[15];
    memcpy(sentCls, serialLayer->config->clsPosEmbed->classToken->param->data, sizeof sentCls);
    memcpy(sentPos, serialLayer->config->clsPosEmbed->posEmbed->param->data, sizeof sentPos);
    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);
    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);
    clsPosEmbedConfig_t got = *deserialLayer->config->clsPosEmbed;
    float gotCls[3];
    float gotPos[15];
    memcpy(gotCls, got.classToken->param->data, sizeof gotCls);
    memcpy(gotPos, got.posEmbed->param->data, sizeof gotPos);
    uint8_t gotOutputBits = ((symInt32QConfig_t *)got.outputQ->qConfig)->qMaxBits;

    freeClsPosEmbedLayer(deserialLayer);
    freeClsPosEmbedLayer(serialLayer);
    freeQuantization(skeletonSymQ);
    freeQuantization(symQ);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(sentCls, gotCls, 3);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(sentPos, gotPos, 15);
    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, got.forwardMath.type);
    TEST_ASSERT_EQUAL(SR_HALF_AWAY, got.forwardMath.roundingMode);
    TEST_ASSERT_EQUAL(ARITH_BFP, got.propLossMath.type);
    TEST_ASSERT_EQUAL(HALF_AWAY, got.propLossMath.roundingMode);
    TEST_ASSERT_EQUAL_UINT8(8, gotOutputBits);
}

/*! SELECT_TOKEN writes the token index and its two wire configs: the skeleton starts at
 *  another index and a 12-bit SYM_INT32 outputQ, so the 2 and the 8 must come from the file. */
static void testSelectTokenRoundTrips(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    quantization_t *skeletonSymQ = quantizationInitSymInt32WithBits(HALF_AWAY, 12);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.outputQ = symQ;
    layer_t *serialLayer = selectTokenLayerInitOwning(2, &lq);
    layerQuantInitUniform(&lq, floatQ);
    lq.outputQ = skeletonSymQ;
    layer_t *deserialLayer = selectTokenLayerInitOwning(0, &lq);
    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);
    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);
    selectTokenConfig_t got = *deserialLayer->config->selectToken;
    qtype_t gotOutputQ = got.outputQ->type;
    uint8_t gotOutputBits = ((symInt32QConfig_t *)got.outputQ->qConfig)->qMaxBits;
    qtype_t gotPropLossQ = got.propLossQ->type;

    freeSelectTokenLayer(deserialLayer);
    freeSelectTokenLayer(serialLayer);
    freeQuantization(skeletonSymQ);
    freeQuantization(symQ);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL_size_t(2, got.tokenIndex);
    TEST_ASSERT_EQUAL(SYM_INT32, gotOutputQ);
    TEST_ASSERT_EQUAL_UINT8(8, gotOutputBits);
    TEST_ASSERT_EQUAL(FLOAT32, gotPropLossQ);
}

/*! GELU writes only the layer tail: both arithmetic slots with their rounding modes and both
 *  wire configs come back into a GELU skeleton (whose SYM_INT32 outputQ starts at 12 bits, so
 *  the 8 must come from the file). */
static void testGeluRoundTrips(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    quantization_t *skeletonSymQ = quantizationInitSymInt32WithBits(HALF_AWAY, 12);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY};
    lq.propLossMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    lq.outputQ = symQ;
    layer_t *serialLayer = geluLayerInitOwning(&lq);
    layerQuantInitUniform(&lq, floatQ);
    lq.outputQ = skeletonSymQ;
    layer_t *deserialLayer = geluLayerInitOwning(&lq);
    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);
    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);
    geluConfig_t got = *deserialLayer->config->gelu;
    qtype_t gotOutputQ = got.outputQ->type;
    uint8_t gotOutputBits = ((symInt32QConfig_t *)got.outputQ->qConfig)->qMaxBits;
    qtype_t gotPropLossQ = got.propLossQ->type;

    freeGeluLayer(deserialLayer);
    freeGeluLayer(serialLayer);
    freeQuantization(skeletonSymQ);
    freeQuantization(symQ);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, got.forwardMath.type);
    TEST_ASSERT_EQUAL(SR_HALF_AWAY, got.forwardMath.roundingMode);
    TEST_ASSERT_EQUAL(ARITH_BFP, got.propLossMath.type);
    TEST_ASSERT_EQUAL(HALF_AWAY, got.propLossMath.roundingMode);
    TEST_ASSERT_EQUAL(SYM_INT32, gotOutputQ);
    TEST_ASSERT_EQUAL_UINT8(8, gotOutputBits);
    TEST_ASSERT_EQUAL(FLOAT32, gotPropLossQ);
}

/*! ADAPTIVE_AVGPOOL1D round trip: non-trivial outputSize (5, not the trivial
 *  default of 1). `propLossMath` bumped to SYM_INT32. */
static void testRoundTripAdaptiveAvgPool1d(void) {
    quantization_t *floatQ = quantizationInitFloat();

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.propLossMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY};

    adaptiveAvgPool1dInit_t init = {.outputSize = 5};

    layer_t *serialLayer = adaptiveAvgPool1dLayerInitOwning(&init, &lq);
    layer_t *deserialLayer = adaptiveAvgPool1dLayerInitOwning(&init, &lq);

    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);

    adaptiveAvgPool1dConfig_t *serialCfg = serialLayer->config->adaptiveAvgPool1d;
    adaptiveAvgPool1dConfig_t *deserialCfg = deserialLayer->config->adaptiveAvgPool1d;

    size_t capturedSerialOutputSize = serialCfg->outputSize;
    size_t capturedDeserialOutputSize = deserialCfg->outputSize;
    arithmetic_t capturedSerialForward = serialCfg->forwardMath;
    arithmetic_t capturedDeserialForward = deserialCfg->forwardMath;
    arithmetic_t capturedSerialPropLoss = serialCfg->propLossMath;
    arithmetic_t capturedDeserialPropLoss = deserialCfg->propLossMath;
    qtype_t capturedSerialOutputQ = serialCfg->outputQ->type;
    qtype_t capturedDeserialOutputQ = deserialCfg->outputQ->type;
    qtype_t capturedSerialPropLossQ = serialCfg->propLossQ->type;
    qtype_t capturedDeserialPropLossQ = deserialCfg->propLossQ->type;

    freeAdaptiveAvgPool1dLayer(deserialLayer);
    freeAdaptiveAvgPool1dLayer(serialLayer);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL(5, capturedSerialOutputSize);
    TEST_ASSERT_EQUAL(capturedSerialOutputSize, capturedDeserialOutputSize);

    TEST_ASSERT_EQUAL(capturedSerialForward.type, capturedDeserialForward.type);
    TEST_ASSERT_EQUAL(capturedSerialForward.roundingMode, capturedDeserialForward.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.type, capturedDeserialPropLoss.type);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.roundingMode, capturedDeserialPropLoss.roundingMode);
    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, capturedSerialPropLoss.type);

    TEST_ASSERT_EQUAL(capturedSerialOutputQ, capturedDeserialOutputQ);
    TEST_ASSERT_EQUAL(capturedSerialPropLossQ, capturedDeserialPropLossQ);
}

/*! DROPOUT round trip. `mask`/`training` are runtime state and are
 *  deliberately NOT asserted (brief: not serialized). `forwardQ`/`backwardQ`
 *  are DIFFERENT quantization types (FLOAT32 vs SYM_INT32) so the two
 *  derived arithmetic fields are non-uniform (field-order-swap detector) —
 *  Dropout has no Owning factory, so both layers borrow the SAME
 *  forwardQ/backwardQ pointers (freed once, manually, at the end). */
static void testRoundTripDropout(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symIntQ = quantizationInitSymInt32(SR_HALF_AWAY);

    size_t maskElements = 8;
    size_t *serialDims = reserveMemory(1 * sizeof(size_t));
    serialDims[0] = maskElements;
    size_t *serialOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, serialOrder);
    shape_t *serialMaskShape = reserveMemory(sizeof(shape_t));
    setShape(serialMaskShape, serialDims, 1, serialOrder);
    tensor_t *serialMask = initTensor(serialMaskShape, quantizationInitBool(), NULL);

    size_t *deserialDims = reserveMemory(1 * sizeof(size_t));
    deserialDims[0] = maskElements;
    size_t *deserialOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, deserialOrder);
    shape_t *deserialMaskShape = reserveMemory(sizeof(shape_t));
    setShape(deserialMaskShape, deserialDims, 1, deserialOrder);
    tensor_t *deserialMask = initTensor(deserialMaskShape, quantizationInitBool(), NULL);

    layer_t *serialLayer = dropoutLayerInit(0.3f, serialMask, floatQ, symIntQ);
    layer_t *deserialLayer = dropoutLayerInit(0.3f, deserialMask, floatQ, symIntQ);

    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);

    dropoutConfig_t *serialCfg = serialLayer->config->dropout;
    dropoutConfig_t *deserialCfg = deserialLayer->config->dropout;

    float capturedSerialP = serialCfg->p;
    float capturedDeserialP = deserialCfg->p;
    arithmetic_t capturedSerialForward = serialCfg->forwardMath;
    arithmetic_t capturedDeserialForward = deserialCfg->forwardMath;
    arithmetic_t capturedSerialPropLoss = serialCfg->propLossMath;
    arithmetic_t capturedDeserialPropLoss = deserialCfg->propLossMath;
    qtype_t capturedSerialOutputQ = serialCfg->outputQ->type;
    qtype_t capturedDeserialOutputQ = deserialCfg->outputQ->type;
    qtype_t capturedSerialPropLossQ = serialCfg->propLossQ->type;
    qtype_t capturedDeserialPropLossQ = deserialCfg->propLossQ->type;

    freeDropoutLayer(deserialLayer);
    freeDropoutLayer(serialLayer);
    freeTensor(deserialMask);
    freeTensor(serialMask);
    freeQuantization(symIntQ);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL_FLOAT(0.3f, capturedSerialP);
    TEST_ASSERT_EQUAL_FLOAT(capturedSerialP, capturedDeserialP);

    TEST_ASSERT_EQUAL(capturedSerialForward.type, capturedDeserialForward.type);
    TEST_ASSERT_EQUAL(capturedSerialForward.roundingMode, capturedDeserialForward.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.type, capturedDeserialPropLoss.type);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.roundingMode, capturedDeserialPropLoss.roundingMode);
    TEST_ASSERT_EQUAL(ARITH_FLOAT32, capturedSerialForward.type);
    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, capturedSerialPropLoss.type);

    TEST_ASSERT_EQUAL(capturedSerialOutputQ, capturedDeserialOutputQ);
    TEST_ASSERT_EQUAL(capturedSerialPropLossQ, capturedDeserialPropLossQ);
}

/*! LAYERNORM round trip. Non-trivial normalizedShape (rank 2: {4, 5}) and a
 *  non-default eps (1e-3f, catching a bug where eps is silently treated as
 *  unset-zero-init) exercise the numNormDims-driven shape-array read count.
 *  gamma/beta are constant-initialized (all-1 / all-0) by the factory, so
 *  BOTH layers would start identical without an explicit seed — gamma/beta
 *  PARAM values are seeded with distinct non-constant floats (grads are
 *  seeded too, same pattern as testRoundTripLinear) so the round trip is
 *  genuinely distinguishable from a no-op. `forwardMath`/`propLossMath` are
 *  both FLOAT32 but differ only in roundingMode (HALF_AWAY vs SR_HALF_AWAY)
 *  — sufficient to catch a field-order swap without tripping LayerNorm's
 *  SYM_INT32 forward/backward coupling validation. */
static void testRoundTripLayerNorm(void) {
    quantization_t *floatQ = quantizationInitFloat();

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY};
    lq.propLossMath = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = SR_HALF_AWAY};

    size_t normalizedShapeValues[] = {4, 5};
    layerNormInit_t init = {
        .normalizedShape = normalizedShapeValues,
        .numNormDims = 2,
        .eps = 1e-3f,
    };

    layer_t *serialLayer = layerNormLayerInitOwning(&init, &lq);
    layer_t *deserialLayer = layerNormLayerInitOwning(&init, &lq);

    layerNormConfig_t *serialCfg = serialLayer->config->layerNorm;

    size_t numberOfGammaElements = calcNumberOfElementsByTensor(serialCfg->gamma->param);
    float *gammaSeed = reserveMemory(numberOfGammaElements * sizeof(float));
    for (size_t i = 0; i < numberOfGammaElements; i++) {
        gammaSeed[i] = 2.0f + (float)i * 0.1f;
    }
    tensorFillFromFloatBuffer(serialCfg->gamma->param, gammaSeed, numberOfGammaElements);

    size_t numberOfBetaElements = calcNumberOfElementsByTensor(serialCfg->beta->param);
    float *betaSeed = reserveMemory(numberOfBetaElements * sizeof(float));
    for (size_t i = 0; i < numberOfBetaElements; i++) {
        betaSeed[i] = -1.0f - (float)i * 0.2f;
    }
    tensorFillFromFloatBuffer(serialCfg->beta->param, betaSeed, numberOfBetaElements);

    /* Grads are zero at construction; seed non-zero so the round trip is
     * distinguishable from a no-op. */
    float *gammaGradSeed = reserveMemory(numberOfGammaElements * sizeof(float));
    for (size_t i = 0; i < numberOfGammaElements; i++) {
        gammaGradSeed[i] = (float)i + 0.3f;
    }
    tensorFillFromFloatBuffer(serialCfg->gamma->grad, gammaGradSeed, numberOfGammaElements);

    float *betaGradSeed = reserveMemory(numberOfBetaElements * sizeof(float));
    for (size_t i = 0; i < numberOfBetaElements; i++) {
        betaGradSeed[i] = (float)i - 0.4f;
    }
    tensorFillFromFloatBuffer(serialCfg->beta->grad, betaGradSeed, numberOfBetaElements);

    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);

    layerNormConfig_t *deserialCfg = deserialLayer->config->layerNorm;

    size_t capturedSerialNumNormDims = serialCfg->numNormDims;
    size_t capturedDeserialNumNormDims = deserialCfg->numNormDims;
    size_t capturedSerialShape[2];
    size_t capturedDeserialShape[2];
    for (size_t d = 0; d < 2; d++) {
        capturedSerialShape[d] = serialCfg->normalizedShape[d];
        capturedDeserialShape[d] = deserialCfg->normalizedShape[d];
    }
    float capturedSerialEps = serialCfg->eps;
    float capturedDeserialEps = deserialCfg->eps;

    float *capturedSerialGamma = reserveMemory(numberOfGammaElements * sizeof(float));
    float *capturedDeserialGamma = reserveMemory(numberOfGammaElements * sizeof(float));
    float *capturedSerialGammaGrad = reserveMemory(numberOfGammaElements * sizeof(float));
    float *capturedDeserialGammaGrad = reserveMemory(numberOfGammaElements * sizeof(float));
    for (size_t i = 0; i < numberOfGammaElements; i++) {
        capturedSerialGamma[i] = ((float *)serialCfg->gamma->param->data)[i];
        capturedDeserialGamma[i] = ((float *)deserialCfg->gamma->param->data)[i];
        capturedSerialGammaGrad[i] = ((float *)serialCfg->gamma->grad->data)[i];
        capturedDeserialGammaGrad[i] = ((float *)deserialCfg->gamma->grad->data)[i];
    }
    float *capturedSerialBeta = reserveMemory(numberOfBetaElements * sizeof(float));
    float *capturedDeserialBeta = reserveMemory(numberOfBetaElements * sizeof(float));
    float *capturedSerialBetaGrad = reserveMemory(numberOfBetaElements * sizeof(float));
    float *capturedDeserialBetaGrad = reserveMemory(numberOfBetaElements * sizeof(float));
    for (size_t i = 0; i < numberOfBetaElements; i++) {
        capturedSerialBeta[i] = ((float *)serialCfg->beta->param->data)[i];
        capturedDeserialBeta[i] = ((float *)deserialCfg->beta->param->data)[i];
        capturedSerialBetaGrad[i] = ((float *)serialCfg->beta->grad->data)[i];
        capturedDeserialBetaGrad[i] = ((float *)deserialCfg->beta->grad->data)[i];
    }

    arithmetic_t capturedSerialForward = serialCfg->forwardMath;
    arithmetic_t capturedDeserialForward = deserialCfg->forwardMath;
    arithmetic_t capturedSerialPropLoss = serialCfg->propLossMath;
    arithmetic_t capturedDeserialPropLoss = deserialCfg->propLossMath;
    qtype_t capturedSerialOutputQ = serialCfg->outputQ->type;
    qtype_t capturedDeserialOutputQ = deserialCfg->outputQ->type;
    qtype_t capturedSerialPropLossQ = serialCfg->propLossQ->type;
    qtype_t capturedDeserialPropLossQ = deserialCfg->propLossQ->type;

    freeReservedMemory(betaGradSeed);
    freeReservedMemory(gammaGradSeed);
    freeReservedMemory(betaSeed);
    freeReservedMemory(gammaSeed);
    freeLayerNormLayer(deserialLayer);
    freeLayerNormLayer(serialLayer);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL(2, capturedSerialNumNormDims);
    TEST_ASSERT_EQUAL(capturedSerialNumNormDims, capturedDeserialNumNormDims);
    ODT_ASSERT_EQUAL_size_t_ARRAY(capturedSerialShape, capturedDeserialShape, 2);
    TEST_ASSERT_EQUAL(4, capturedSerialShape[0]);
    TEST_ASSERT_EQUAL(5, capturedSerialShape[1]);
    TEST_ASSERT_EQUAL_FLOAT(1e-3f, capturedSerialEps);
    TEST_ASSERT_EQUAL_FLOAT(capturedSerialEps, capturedDeserialEps);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialGamma, capturedDeserialGamma,
                                  numberOfGammaElements);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialGammaGrad, capturedDeserialGammaGrad,
                                  numberOfGammaElements);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialBeta, capturedDeserialBeta, numberOfBetaElements);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialBetaGrad, capturedDeserialBetaGrad,
                                  numberOfBetaElements);

    TEST_ASSERT_EQUAL(capturedSerialForward.type, capturedDeserialForward.type);
    TEST_ASSERT_EQUAL(capturedSerialForward.roundingMode, capturedDeserialForward.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.type, capturedDeserialPropLoss.type);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.roundingMode, capturedDeserialPropLoss.roundingMode);
    TEST_ASSERT_EQUAL(HALF_AWAY, capturedSerialForward.roundingMode);
    TEST_ASSERT_EQUAL(SR_HALF_AWAY, capturedSerialPropLoss.roundingMode);

    TEST_ASSERT_EQUAL(capturedSerialOutputQ, capturedDeserialOutputQ);
    TEST_ASSERT_EQUAL(capturedSerialPropLossQ, capturedDeserialPropLossQ);

    freeReservedMemory(capturedSerialGamma);
    freeReservedMemory(capturedDeserialGamma);
    freeReservedMemory(capturedSerialGammaGrad);
    freeReservedMemory(capturedDeserialGammaGrad);
    freeReservedMemory(capturedSerialBeta);
    freeReservedMemory(capturedDeserialBeta);
    freeReservedMemory(capturedSerialBetaGrad);
    freeReservedMemory(capturedDeserialBetaGrad);
}

/*! GROUPNORM round trip. numGroups=2 / numChannels=4 (channels-per-group 2) and
 *  a non-default eps (1e-3f) exercise the two uint32 geometry fields distinctly:
 *  a numGroups<->numChannels swap still divides evenly but mis-maps, and a
 *  dropped field misaligns every later byte. gamma/beta are constant-initialized
 *  (all-1 / all-0) by the factory, so BOTH layers would start identical without
 *  an explicit seed — gamma/beta PARAM (and grad) values are seeded with
 *  distinct non-constant floats (same pattern as testRoundTripLayerNorm) so the
 *  round trip is genuinely distinguishable from a no-op. `forwardMath`/
 *  `propLossMath` are both FLOAT32 but differ only in roundingMode (HALF_AWAY vs
 *  SR_HALF_AWAY) — sufficient to catch a field-order swap without tripping
 *  GroupNorm's SYM_INT32 forward/backward coupling validation. */
static void testRoundTripGroupNorm(void) {
    quantization_t *floatQ = quantizationInitFloat();

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = HALF_AWAY};
    lq.propLossMath = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = SR_HALF_AWAY};

    groupNormInit_t init = {
        .numGroups = 2,
        .numChannels = 4,
        .eps = 1e-3f,
    };

    layer_t *serialLayer = groupNormLayerInitOwning(&init, &lq);
    layer_t *deserialLayer = groupNormLayerInitOwning(&init, &lq);

    groupNormConfig_t *serialCfg = serialLayer->config->groupNorm;

    size_t numberOfGammaElements = calcNumberOfElementsByTensor(serialCfg->gamma->param);
    float *gammaSeed = reserveMemory(numberOfGammaElements * sizeof(float));
    for (size_t i = 0; i < numberOfGammaElements; i++) {
        gammaSeed[i] = 2.0f + (float)i * 0.1f;
    }
    tensorFillFromFloatBuffer(serialCfg->gamma->param, gammaSeed, numberOfGammaElements);

    size_t numberOfBetaElements = calcNumberOfElementsByTensor(serialCfg->beta->param);
    float *betaSeed = reserveMemory(numberOfBetaElements * sizeof(float));
    for (size_t i = 0; i < numberOfBetaElements; i++) {
        betaSeed[i] = -1.0f - (float)i * 0.2f;
    }
    tensorFillFromFloatBuffer(serialCfg->beta->param, betaSeed, numberOfBetaElements);

    /* Grads are zero at construction; seed non-zero so the round trip is
     * distinguishable from a no-op. */
    float *gammaGradSeed = reserveMemory(numberOfGammaElements * sizeof(float));
    for (size_t i = 0; i < numberOfGammaElements; i++) {
        gammaGradSeed[i] = (float)i + 0.3f;
    }
    tensorFillFromFloatBuffer(serialCfg->gamma->grad, gammaGradSeed, numberOfGammaElements);

    float *betaGradSeed = reserveMemory(numberOfBetaElements * sizeof(float));
    for (size_t i = 0; i < numberOfBetaElements; i++) {
        betaGradSeed[i] = (float)i - 0.4f;
    }
    tensorFillFromFloatBuffer(serialCfg->beta->grad, betaGradSeed, numberOfBetaElements);

    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);

    groupNormConfig_t *deserialCfg = deserialLayer->config->groupNorm;

    size_t capturedSerialNumGroups = serialCfg->numGroups;
    size_t capturedDeserialNumGroups = deserialCfg->numGroups;
    size_t capturedSerialNumChannels = serialCfg->numChannels;
    size_t capturedDeserialNumChannels = deserialCfg->numChannels;
    float capturedSerialEps = serialCfg->eps;
    float capturedDeserialEps = deserialCfg->eps;

    float *capturedSerialGamma = reserveMemory(numberOfGammaElements * sizeof(float));
    float *capturedDeserialGamma = reserveMemory(numberOfGammaElements * sizeof(float));
    float *capturedSerialGammaGrad = reserveMemory(numberOfGammaElements * sizeof(float));
    float *capturedDeserialGammaGrad = reserveMemory(numberOfGammaElements * sizeof(float));
    for (size_t i = 0; i < numberOfGammaElements; i++) {
        capturedSerialGamma[i] = ((float *)serialCfg->gamma->param->data)[i];
        capturedDeserialGamma[i] = ((float *)deserialCfg->gamma->param->data)[i];
        capturedSerialGammaGrad[i] = ((float *)serialCfg->gamma->grad->data)[i];
        capturedDeserialGammaGrad[i] = ((float *)deserialCfg->gamma->grad->data)[i];
    }
    float *capturedSerialBeta = reserveMemory(numberOfBetaElements * sizeof(float));
    float *capturedDeserialBeta = reserveMemory(numberOfBetaElements * sizeof(float));
    float *capturedSerialBetaGrad = reserveMemory(numberOfBetaElements * sizeof(float));
    float *capturedDeserialBetaGrad = reserveMemory(numberOfBetaElements * sizeof(float));
    for (size_t i = 0; i < numberOfBetaElements; i++) {
        capturedSerialBeta[i] = ((float *)serialCfg->beta->param->data)[i];
        capturedDeserialBeta[i] = ((float *)deserialCfg->beta->param->data)[i];
        capturedSerialBetaGrad[i] = ((float *)serialCfg->beta->grad->data)[i];
        capturedDeserialBetaGrad[i] = ((float *)deserialCfg->beta->grad->data)[i];
    }

    arithmetic_t capturedSerialForward = serialCfg->forwardMath;
    arithmetic_t capturedDeserialForward = deserialCfg->forwardMath;
    arithmetic_t capturedSerialPropLoss = serialCfg->propLossMath;
    arithmetic_t capturedDeserialPropLoss = deserialCfg->propLossMath;
    qtype_t capturedSerialOutputQ = serialCfg->outputQ->type;
    qtype_t capturedDeserialOutputQ = deserialCfg->outputQ->type;
    qtype_t capturedSerialPropLossQ = serialCfg->propLossQ->type;
    qtype_t capturedDeserialPropLossQ = deserialCfg->propLossQ->type;

    freeReservedMemory(betaGradSeed);
    freeReservedMemory(gammaGradSeed);
    freeReservedMemory(betaSeed);
    freeReservedMemory(gammaSeed);
    freeGroupNormLayer(deserialLayer);
    freeGroupNormLayer(serialLayer);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL(2, capturedSerialNumGroups);
    TEST_ASSERT_EQUAL(capturedSerialNumGroups, capturedDeserialNumGroups);
    TEST_ASSERT_EQUAL(4, capturedSerialNumChannels);
    TEST_ASSERT_EQUAL(capturedSerialNumChannels, capturedDeserialNumChannels);
    TEST_ASSERT_EQUAL_FLOAT(1e-3f, capturedSerialEps);
    TEST_ASSERT_EQUAL_FLOAT(capturedSerialEps, capturedDeserialEps);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialGamma, capturedDeserialGamma,
                                  numberOfGammaElements);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialGammaGrad, capturedDeserialGammaGrad,
                                  numberOfGammaElements);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialBeta, capturedDeserialBeta, numberOfBetaElements);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialBetaGrad, capturedDeserialBetaGrad,
                                  numberOfBetaElements);

    TEST_ASSERT_EQUAL(capturedSerialForward.type, capturedDeserialForward.type);
    TEST_ASSERT_EQUAL(capturedSerialForward.roundingMode, capturedDeserialForward.roundingMode);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.type, capturedDeserialPropLoss.type);
    TEST_ASSERT_EQUAL(capturedSerialPropLoss.roundingMode, capturedDeserialPropLoss.roundingMode);
    TEST_ASSERT_EQUAL(HALF_AWAY, capturedSerialForward.roundingMode);
    TEST_ASSERT_EQUAL(SR_HALF_AWAY, capturedSerialPropLoss.roundingMode);

    TEST_ASSERT_EQUAL(capturedSerialOutputQ, capturedDeserialOutputQ);
    TEST_ASSERT_EQUAL(capturedSerialPropLossQ, capturedDeserialPropLossQ);

    freeReservedMemory(capturedSerialGamma);
    freeReservedMemory(capturedDeserialGamma);
    freeReservedMemory(capturedSerialGammaGrad);
    freeReservedMemory(capturedDeserialGammaGrad);
    freeReservedMemory(capturedSerialBeta);
    freeReservedMemory(capturedDeserialBeta);
    freeReservedMemory(capturedSerialBetaGrad);
    freeReservedMemory(capturedDeserialBetaGrad);
}

/*! BATCHNORM1D round trip (#460, wire format v6) over all four
 *  affine x trackRunningStats combinations, C = 3. The affine+track variant
 *  also exercises BN_MOMENTUM_CUMULATIVE (every other variant uses VALUE) so
 *  the momentumMode byte is not uniformly 1 across the whole test. Every
 *  seeded value is non-constant per channel (same discipline as
 *  testRoundTripGroupNorm) so a field-order bug in the BATCHNORM1D arm is
 *  distinguishable from a no-op. trainable stays TRAINABLE_DEFAULT
 *  throughout so gamma/beta always carry a grad tensor when affine. */
static void testRoundTripBatchNorm1dVariants(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    for (int affineIdx = 0; affineIdx < 2; affineIdx++) {
        for (int trackIdx = 0; trackIdx < 2; trackIdx++) {
            bool affine = affineIdx == 0;
            bool track = trackIdx == 0;
            bool cumulative = affine && track;

            batchNorm1dInit_t init = {
                .numChannels = 3,
                .eps = 2e-3f,
                .momentumMode = cumulative ? BN_MOMENTUM_CUMULATIVE : BN_MOMENTUM_VALUE,
                .momentum = cumulative ? 0.0f : 0.4f,
                .noAffine = !affine,
                .noRunningStats = !track,
            };

            layer_t *serialLayer = batchNorm1dLayerInitOwning(&init, &lq);
            layer_t *deserialLayer = batchNorm1dLayerInitOwning(&init, &lq);
            batchNorm1dConfig_t *serialCfg = serialLayer->config->batchNorm1d;
            batchNorm1dConfig_t *deserialCfg = deserialLayer->config->batchNorm1d;

            if (affine) {
                float gammaSeed[3];
                float betaSeed[3];
                float gammaGradSeed[3];
                float betaGradSeed[3];
                for (size_t i = 0; i < 3; i++) {
                    gammaSeed[i] = 1.5f + (float)i * 0.25f;
                    betaSeed[i] = -0.5f - (float)i * 0.1f;
                    gammaGradSeed[i] = 0.3f + (float)i;
                    betaGradSeed[i] = -0.2f - (float)i;
                }
                tensorFillFromFloatBuffer(serialCfg->gamma->param, gammaSeed, 3);
                tensorFillFromFloatBuffer(serialCfg->beta->param, betaSeed, 3);
                tensorFillFromFloatBuffer(serialCfg->gamma->grad, gammaGradSeed, 3);
                tensorFillFromFloatBuffer(serialCfg->beta->grad, betaGradSeed, 3);
            }
            if (track) {
                float runningMeanSeed[3];
                float runningVarSeed[3];
                for (size_t i = 0; i < 3; i++) {
                    runningMeanSeed[i] = 0.1f + (float)i * 0.2f;
                    runningVarSeed[i] = 0.8f + (float)i * 0.3f;
                }
                tensorFillFromFloatBuffer(serialCfg->runningMean, runningMeanSeed, 3);
                tensorFillFromFloatBuffer(serialCfg->runningVar, runningVarSeed, 3);
                serialCfg->numBatchesTracked = 0x0000123400005678ull;
            }

            layer_t *serialModel[] = {serialLayer};
            layer_t *deserialModel[] = {deserialLayer};

            FILE *f = fopen(FILE_PATH, "wb");
            serializeModel(&MODEL_CHAIN(serialModel, 1), f);
            fclose(f);

            f = fopen(FILE_PATH, "rb");
            deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
            fclose(f);

            /* CAPTURE every assertion value before any free. */
            float capturedSerialEps = serialCfg->eps;
            float capturedDeserialEps = deserialCfg->eps;
            bnMomentumMode_t capturedSerialMode = serialCfg->momentumMode;
            bnMomentumMode_t capturedDeserialMode = deserialCfg->momentumMode;
            float capturedSerialMomentum = serialCfg->momentum;
            float capturedDeserialMomentum = deserialCfg->momentum;

            float capturedSerialGamma[3] = {0};
            float capturedDeserialGamma[3] = {0};
            float capturedSerialBeta[3] = {0};
            float capturedDeserialBeta[3] = {0};
            float capturedSerialGammaGrad[3] = {0};
            float capturedDeserialGammaGrad[3] = {0};
            float capturedSerialBetaGrad[3] = {0};
            float capturedDeserialBetaGrad[3] = {0};
            if (affine) {
                for (size_t i = 0; i < 3; i++) {
                    capturedSerialGamma[i] = ((float *)serialCfg->gamma->param->data)[i];
                    capturedDeserialGamma[i] = ((float *)deserialCfg->gamma->param->data)[i];
                    capturedSerialBeta[i] = ((float *)serialCfg->beta->param->data)[i];
                    capturedDeserialBeta[i] = ((float *)deserialCfg->beta->param->data)[i];
                    capturedSerialGammaGrad[i] = ((float *)serialCfg->gamma->grad->data)[i];
                    capturedDeserialGammaGrad[i] = ((float *)deserialCfg->gamma->grad->data)[i];
                    capturedSerialBetaGrad[i] = ((float *)serialCfg->beta->grad->data)[i];
                    capturedDeserialBetaGrad[i] = ((float *)deserialCfg->beta->grad->data)[i];
                }
            }

            float capturedSerialRunningMean[3] = {0};
            float capturedDeserialRunningMean[3] = {0};
            float capturedSerialRunningVar[3] = {0};
            float capturedDeserialRunningVar[3] = {0};
            uint64_t capturedSerialCounter = 0;
            uint64_t capturedDeserialCounter = 0;
            if (track) {
                for (size_t i = 0; i < 3; i++) {
                    capturedSerialRunningMean[i] = ((float *)serialCfg->runningMean->data)[i];
                    capturedDeserialRunningMean[i] = ((float *)deserialCfg->runningMean->data)[i];
                    capturedSerialRunningVar[i] = ((float *)serialCfg->runningVar->data)[i];
                    capturedDeserialRunningVar[i] = ((float *)deserialCfg->runningVar->data)[i];
                }
                capturedSerialCounter = serialCfg->numBatchesTracked;
                capturedDeserialCounter = deserialCfg->numBatchesTracked;
            }

            arithmetic_t capturedSerialForward = serialCfg->forwardMath;
            arithmetic_t capturedDeserialForward = deserialCfg->forwardMath;
            arithmetic_t capturedSerialPropLoss = serialCfg->propLossMath;
            arithmetic_t capturedDeserialPropLoss = deserialCfg->propLossMath;
            qtype_t capturedSerialOutputQ = serialCfg->outputQ->type;
            qtype_t capturedDeserialOutputQ = deserialCfg->outputQ->type;
            qtype_t capturedSerialPropLossQ = serialCfg->propLossQ->type;
            qtype_t capturedDeserialPropLossQ = deserialCfg->propLossQ->type;

            freeBatchNorm1dLayer(deserialLayer);
            freeBatchNorm1dLayer(serialLayer);

            /* ASSERT on captured. */
            TEST_ASSERT_EQUAL_FLOAT(capturedSerialEps, capturedDeserialEps);
            TEST_ASSERT_EQUAL(capturedSerialMode, capturedDeserialMode);
            TEST_ASSERT_EQUAL_FLOAT(capturedSerialMomentum, capturedDeserialMomentum);
            if (affine) {
                TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialGamma, capturedDeserialGamma, 3);
                TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialBeta, capturedDeserialBeta, 3);
                TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialGammaGrad, capturedDeserialGammaGrad,
                                              3);
                TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialBetaGrad, capturedDeserialBetaGrad, 3);
            }
            if (track) {
                TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialRunningMean,
                                              capturedDeserialRunningMean, 3);
                TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialRunningVar, capturedDeserialRunningVar,
                                              3);
                TEST_ASSERT_EQUAL_UINT64(capturedSerialCounter, capturedDeserialCounter);
            }
            TEST_ASSERT_EQUAL(capturedSerialForward.type, capturedDeserialForward.type);
            TEST_ASSERT_EQUAL(capturedSerialForward.roundingMode,
                              capturedDeserialForward.roundingMode);
            TEST_ASSERT_EQUAL(capturedSerialPropLoss.type, capturedDeserialPropLoss.type);
            TEST_ASSERT_EQUAL(capturedSerialPropLoss.roundingMode,
                              capturedDeserialPropLoss.roundingMode);
            TEST_ASSERT_EQUAL(capturedSerialOutputQ, capturedDeserialOutputQ);
            TEST_ASSERT_EQUAL(capturedSerialPropLossQ, capturedDeserialPropLossQ);
        }
    }

    freeQuantization(floatQ);
}

/*! QUANTIZATION round trip. `outputQ`/`propLossQ` are set to DIFFERENT
 *  storage dtypes (SYM / ASYM) so the record exercises BOTH the SYM
 *  roundingMode fix and ASYM's full qConfig (scale, qBits, roundingMode,
 *  zeroPoint) — neither type is uniform, catching an outputQ/propLossQ
 *  field-order swap. This layer has no arithmetic fields at all. */
static void testRoundTripQuantizationLayer(void) {
    quantization_t *symOutputQ = quantizationInitSym(6, HALF_AWAY);
    quantization_t *asymPropLossQ = quantizationInitAsym(8, SR_HALF_AWAY);

    layerQuant_t lq = {0};
    lq.outputQ = symOutputQ;
    lq.propLossQ = asymPropLossQ;

    layer_t *serialLayer = quantLayerInitOwning(&lq);
    layer_t *deserialLayer = quantLayerInitOwning(&lq);

    layer_t *serialModel[] = {serialLayer};
    layer_t *deserialModel[] = {deserialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);

    quantizationConfig_t *serialCfg = serialLayer->config->quantization;
    quantizationConfig_t *deserialCfg = deserialLayer->config->quantization;

    qtype_t capturedSerialOutputQType = serialCfg->outputQ->type;
    qtype_t capturedDeserialOutputQType = deserialCfg->outputQ->type;
    symQConfig_t *serialOutputCfg = serialCfg->outputQ->qConfig;
    symQConfig_t *deserialOutputCfg = deserialCfg->outputQ->qConfig;
    float capturedSerialOutputScale = odtScaleToFloat(serialOutputCfg->scales[0]);
    float capturedDeserialOutputScale = odtScaleToFloat(deserialOutputCfg->scales[0]);
    uint8_t capturedSerialOutputQBits = serialOutputCfg->qBits;
    uint8_t capturedDeserialOutputQBits = deserialOutputCfg->qBits;
    roundingMode_t capturedSerialOutputRM = serialOutputCfg->roundingMode;
    roundingMode_t capturedDeserialOutputRM = deserialOutputCfg->roundingMode;

    qtype_t capturedSerialPropLossQType = serialCfg->propLossQ->type;
    qtype_t capturedDeserialPropLossQType = deserialCfg->propLossQ->type;
    asymQConfig_t *serialPropLossCfg = serialCfg->propLossQ->qConfig;
    asymQConfig_t *deserialPropLossCfg = deserialCfg->propLossQ->qConfig;
    float capturedSerialPropLossScale = odtScaleToFloat(serialPropLossCfg->scales[0]);
    float capturedDeserialPropLossScale = odtScaleToFloat(deserialPropLossCfg->scales[0]);
    uint8_t capturedSerialPropLossQBits = serialPropLossCfg->qBits;
    uint8_t capturedDeserialPropLossQBits = deserialPropLossCfg->qBits;
    roundingMode_t capturedSerialPropLossRM = serialPropLossCfg->roundingMode;
    roundingMode_t capturedDeserialPropLossRM = deserialPropLossCfg->roundingMode;
    uint16_t capturedSerialPropLossZP = serialPropLossCfg->zeroPoints[0];
    uint16_t capturedDeserialPropLossZP = deserialPropLossCfg->zeroPoints[0];

    freeQuantLayer(deserialLayer);
    freeQuantLayer(serialLayer);
    freeQuantization(asymPropLossQ);
    freeQuantization(symOutputQ);

    TEST_ASSERT_EQUAL(SYM, capturedSerialOutputQType);
    TEST_ASSERT_EQUAL(capturedSerialOutputQType, capturedDeserialOutputQType);
    TEST_ASSERT_EQUAL_FLOAT(capturedSerialOutputScale, capturedDeserialOutputScale);
    TEST_ASSERT_EQUAL(capturedSerialOutputQBits, capturedDeserialOutputQBits);
    TEST_ASSERT_EQUAL(capturedSerialOutputRM, capturedDeserialOutputRM);

    TEST_ASSERT_EQUAL(ASYM, capturedSerialPropLossQType);
    TEST_ASSERT_EQUAL(capturedSerialPropLossQType, capturedDeserialPropLossQType);
    TEST_ASSERT_EQUAL_FLOAT(capturedSerialPropLossScale, capturedDeserialPropLossScale);
    TEST_ASSERT_EQUAL(capturedSerialPropLossQBits, capturedDeserialPropLossQBits);
    TEST_ASSERT_EQUAL(capturedSerialPropLossRM, capturedDeserialPropLossRM);
    TEST_ASSERT_EQUAL(capturedSerialPropLossZP, capturedDeserialPropLossZP);
}

/*! Model-level round trip (group-quant PR1): a Linear layer carries PACKED
 *  SYM-native weights (qBits=4, sub-byte) through a full
 *  serializeModel/deserializeModel cycle -- the public Linear factories
 *  cannot build this fixture (requireFloat32 gate on weight storage, #270),
 *  so weights/bias are hand-built and wired via BorrowedLayer.h's
 *  buildBorrowedLinearLayer (test-only, mirrors UnitTestSgd.c's packed-grad
 *  fixtures). Exercises the v4 SYM qConfig record (numGroups/groupSize/
 *  scales[]) inside a real parameter record, not just a bare tensor. */
static void testRoundTripLinearSymPackedWeights(void) {
    size_t *wDims = reserveMemory(2 * sizeof(size_t));
    wDims[0] = 2;
    wDims[1] = 3;
    size_t *wOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, wOrder);
    shape_t *wShape = reserveMemory(sizeof(shape_t));
    setShape(wShape, wDims, 2, wOrder);
    tensor_t *serialWeightsParam = initTensor(wShape, quantizationInitSym(4, HALF_AWAY), NULL);
    tensorFillFromFloatBuffer(serialWeightsParam, (float[]){-1.f, -0.5f, 0.f, 0.25f, 0.5f, 0.75f},
                              6);
    parameter_t *serialWeights = parameterInit(serialWeightsParam, NULL);

    size_t *bDims = reserveMemory(1 * sizeof(size_t));
    bDims[0] = 2;
    size_t *bOrder = reserveMemory(1 * sizeof(size_t));
    setOrderOfDimsForNewTensor(1, bOrder);
    shape_t *bShape = reserveMemory(sizeof(shape_t));
    setShape(bShape, bDims, 1, bOrder);
    tensor_t *serialBiasParam = initTensor(bShape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(serialBiasParam, (float[]){0.1f, -0.2f}, 2);
    parameter_t *serialBias = parameterInit(serialBiasParam, NULL);

    quantization_t *floatQ = quantizationInitFloat();
    layer_t *serialLayer = buildBorrowedLinearLayer(serialWeights, serialBias, floatQ);
    layer_t *serialModel[] = {serialLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    tensor_t *deserialWeightsParam = initTensor(getShapeLike(serialWeightsParam->shape),
                                                quantizationInitSym(4, HALF_AWAY), NULL);
    parameter_t *deserialWeights = parameterInit(deserialWeightsParam, NULL);
    tensor_t *deserialBiasParam =
        initTensor(getShapeLike(serialBiasParam->shape), quantizationInitFloat(), NULL);
    parameter_t *deserialBias = parameterInit(deserialBiasParam, NULL);
    layer_t *deserialLayer = buildBorrowedLinearLayer(deserialWeights, deserialBias, floatQ);
    layer_t *deserialModel[] = {deserialLayer};

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 1), f);
    fclose(f);

    /* CAPTURE before frees. */
    uint8_t serialWeightBytes[3]; /* qBits=4, N=6 -> 24 bits = exactly 3 packed bytes */
    uint8_t deserialWeightBytes[3];
    memcpy(serialWeightBytes, serialWeightsParam->data, 3);
    memcpy(deserialWeightBytes, deserialWeightsParam->data, 3);
    symQConfig_t *serialWeightsQC = serialWeightsParam->quantization->qConfig;
    symQConfig_t *deserialWeightsQC = deserialWeightsParam->quantization->qConfig;
    float capturedSerialScale = odtScaleToFloat(serialWeightsQC->scales[0]);
    float capturedDeserialScale = odtScaleToFloat(deserialWeightsQC->scales[0]);
    size_t capturedSerialNumGroups = serialWeightsQC->numGroups;
    size_t capturedDeserialNumGroups = deserialWeightsQC->numGroups;
    size_t capturedSerialGroupSize = serialWeightsQC->groupSize;
    size_t capturedDeserialGroupSize = deserialWeightsQC->groupSize;
    float capturedSerialBias[2];
    float capturedDeserialBias[2];
    for (size_t i = 0; i < 2; i++) {
        capturedSerialBias[i] = ((float *)serialBiasParam->data)[i];
        capturedDeserialBias[i] = ((float *)deserialBiasParam->data)[i];
    }

    /* FREE in reverse-init order (BorrowedLayer.h contract: shell-only free,
     * parameters freed explicitly). */
    freeParameter(deserialBias);
    freeParameter(deserialWeights);
    freeLinearLayerShellOnly(deserialLayer);
    freeParameter(serialBias);
    freeParameter(serialWeights);
    freeLinearLayerShellOnly(serialLayer);
    freeQuantization(floatQ);

    /* ASSERT on captured. */
    TEST_ASSERT_EQUAL_UINT8_ARRAY(serialWeightBytes, deserialWeightBytes, 3);
    TEST_ASSERT_EQUAL_FLOAT(capturedSerialScale, capturedDeserialScale);
    TEST_ASSERT_EQUAL_size_t(1, capturedSerialNumGroups);
    TEST_ASSERT_EQUAL_size_t(capturedSerialNumGroups, capturedDeserialNumGroups);
    TEST_ASSERT_EQUAL_size_t(0, capturedSerialGroupSize);
    TEST_ASSERT_EQUAL_size_t(capturedSerialGroupSize, capturedDeserialGroupSize);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialBias, capturedDeserialBias, 2);
}

/*! SYM sub-byte tensor DATA record: qBits=4, N=10 -> exactly ceil(40/8) = 5
 *  packed data bytes on the wire. The u32 sentinel written right after the
 *  record catches any sizing skew between writer and reader (one-sided
 *  mutation -> misaligned sentinel).
 *  Mutation guard: reverting BOTH sides to N * calcBytesPerElement makes
 *  serialize fwrite 10 bytes from the 5-byte heap buffer and deserialize
 *  fread 10 into it -> ASan RED (over-read + OOB write); reverting ONE side
 *  misaligns the sentinel -> RED in plain debug too. */
static void testSerializeTensorSymSubByteRoundTripsPackedData(void) {
    size_t *dims = reserveMemory(2 * sizeof(size_t));
    dims[0] = 2;
    dims[1] = 5;
    size_t *order = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 2, order);
    tensor_t *src = initTensor(shape, quantizationInitSym(4, HALF_AWAY), NULL);
    tensorFillFromFloatBuffer(src, (float[]){1.f, -2.f, 3.f, -4.f, 5.f, -6.f, 7.f, -6.f, 5.f, -4.f},
                              10);
    float srcScale = odtScaleToFloat(((symQConfig_t *)src->quantization->qConfig)->scales[0]);
    uint8_t srcBytes[5];
    memcpy(srcBytes, src->data, 5);

    FILE *f = fopen(FILE_PATH, "wb");
    serializeTensor(src, f);
    uint32_t sentinelOut = 0x53454E54u;
    fwrite(&sentinelOut, sizeof(sentinelOut), 1, f);
    fclose(f);

    size_t *dDims = reserveMemory(2 * sizeof(size_t));
    dDims[0] = 2;
    dDims[1] = 5;
    size_t *dOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, dOrder);
    shape_t *dShape = reserveMemory(sizeof(shape_t));
    setShape(dShape, dDims, 2, dOrder);
    tensor_t *dst = initTensor(dShape, quantizationInitSym(4, HALF_AWAY), NULL);

    f = fopen(FILE_PATH, "rb");
    deserializeTensor(dst, f);
    uint32_t sentinelIn = 0;
    size_t sentinelRead = fread(&sentinelIn, sizeof(sentinelIn), 1, f);
    fclose(f);

    /* CAPTURE -> free -> assert (file convention). */
    float dstScale = odtScaleToFloat(((symQConfig_t *)dst->quantization->qConfig)->scales[0]);
    uint8_t dstBytes[5];
    memcpy(dstBytes, dst->data, 5);
    freeTensor(src);
    freeTensor(dst);

    TEST_ASSERT_EQUAL_size_t(1u, sentinelRead);
    TEST_ASSERT_EQUAL_HEX32(0x53454E54u, sentinelIn);
    TEST_ASSERT_EQUAL_FLOAT(srcScale, dstScale);
    TEST_ASSERT_EQUAL_UINT8_ARRAY(srcBytes, dstBytes, 5);
}

/*! BOOL tensor DATA record: N=12 bools -> 2 packed bytes on the wire
 *  (pre-fix: 12). Same sentinel discipline as the SYM round trip. */
static void testSerializeTensorBoolRoundTripsPackedData(void) {
    size_t *dims = reserveMemory(2 * sizeof(size_t));
    dims[0] = 3;
    dims[1] = 4;
    size_t *order = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 2, order);
    tensor_t *src = initTensor(shape, quantizationInitBool(), NULL);
    bool pattern[12] = {true, false, true,  true, false, false,
                        true, false, false, true, true,  false};
    tensorFillFromBoolBuffer(src, pattern, 12);

    FILE *f = fopen(FILE_PATH, "wb");
    serializeTensor(src, f);
    uint32_t sentinelOut = 0x53454E54u;
    fwrite(&sentinelOut, sizeof(sentinelOut), 1, f);
    fclose(f);

    size_t *dDims = reserveMemory(2 * sizeof(size_t));
    dDims[0] = 3;
    dDims[1] = 4;
    size_t *dOrder = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, dOrder);
    shape_t *dShape = reserveMemory(sizeof(shape_t));
    setShape(dShape, dDims, 2, dOrder);
    tensor_t *dst = initTensor(dShape, quantizationInitBool(), NULL);

    f = fopen(FILE_PATH, "rb");
    deserializeTensor(dst, f);
    uint32_t sentinelIn = 0;
    size_t sentinelRead = fread(&sentinelIn, sizeof(sentinelIn), 1, f);
    fclose(f);

    bool got[12];
    for (size_t i = 0; i < 12; i++) {
        got[i] = tensorBoolGet(dst, i);
    }
    freeTensor(src);
    freeTensor(dst);

    TEST_ASSERT_EQUAL_size_t(1u, sentinelRead);
    TEST_ASSERT_EQUAL_HEX32(0x53454E54u, sentinelIn);
    for (size_t i = 0; i < 12; i++) {
        TEST_ASSERT_EQUAL_INT(pattern[i], got[i]);
    }
}

/* Ties the golden fixtures below to ODTS format version 11 and tensor-record
 * version 9, in both directions:
 * - bumping either constant without updating its pin here is a compile error;
 *   regenerate the goldens and move the pin in the same change.
 * - changing the bytes the writer produces without a bump turns the goldens
 *   RED; the fix is a bump (which then trips the pins), never a silent golden
 *   regeneration under the old version. The literal version bytes inside the
 *   model goldens stay literals on purpose: spelling them via the macro would
 *   let the goldens follow a bump unseen. */
_Static_assert(SERIALIZE_FORMAT_VERSION == 11u,
               "these golden fixtures are tied to ODTS format version 11: regenerate them and "
               "update this pin when bumping SERIALIZE_FORMAT_VERSION");
_Static_assert(ODTS_TENSOR_RECORD_VERSION == 9u,
               "these golden fixtures are tied to tensor-record version 9: regenerate them and "
               "update this pin when bumping ODTS_TENSOR_RECORD_VERSION");

/*! GOLDEN BYTES (#370, wire format v2): serializeTensor's exact encoding,
 *  pinned byte-for-byte against a hand-computed fixture. Shape fields are u32
 *  little-endian regardless of the host's size_t width and byte order — any
 *  drift back to host-native widths changes these bytes and fails here. */
static void testGoldenBytesTensorFloat32V2(void) {
    size_t *dims = reserveMemory(2 * sizeof(size_t));
    dims[0] = 2;
    dims[1] = 3;
    size_t *order = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 2, order);
    tensor_t *src = initTensor(shape, quantizationInitFloat(), NULL);
    tensorFillFromFloatBuffer(src, (float[]){1.0f, -2.0f, 0.5f, -0.25f, 3.0f, -1.5f}, 6);

    FILE *f = fopen(FILE_PATH, "wb");
    serializeTensor(src, f);
    fclose(f);
    freeTensor(src);

    static const uint8_t expected[] = {/* numberOfDimensions u32 LE */ 0x02,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* dimensions[2] u32 LE */ 0x02,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x03,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* orderOfDimensions[2] u32 LE */ 0x00,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* qtype FLOAT32 */ 0x01,
                                       /* data payload: 6x f32 LE */ 0x00,
                                       0x00,
                                       0x80,
                                       0x3F,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0xC0,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x3F,
                                       0x00,
                                       0x00,
                                       0x80,
                                       0xBE,
                                       0x00,
                                       0x00,
                                       0x40,
                                       0x40,
                                       0x00,
                                       0x00,
                                       0xC0,
                                       0xBF};

    uint8_t got[sizeof(expected) + 8] = {0};
    f = fopen(FILE_PATH, "rb");
    size_t fileBytes = fread(got, 1, sizeof(got), f);
    fclose(f);

    TEST_ASSERT_EQUAL_size_t(sizeof(expected), fileBytes);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));
}

/*! GOLDEN BYTES (#370/#380, wire format v5): full-model header (magic +
 *  version 5 + layerCount, all u32 LE) plus a RELU record whose
 *  outputQ/propLossQ pin the SYM_INT32 and ASYM qConfig payload encodings.
 *  SYM_INT32 is untouched by group-quant. ASYM (group-quant PR4, Task 4) now
 *  carries the full v5 record: `u32 numGroups`, `u32 groupSize`,
 *  `f32 scales[numGroups]`, `u16 zeroPoints[numGroups]` (LE), THEN the
 *  pre-existing `u8 qBits`/`u8 rounding` tail — replacing Task 1's v4 bridge
 *  (f32 scale, u8 qBits, u8 rounding, i32 zeroPoint). This is the minimal
 *  numGroups=1 case; see testGoldenBytesModelReluAsymGroupedPropLossV5 below
 *  for the numGroups>1 golden. RELU carries no parameters, so the
 *  v3-introduced grad-presence byte does not appear in this record (see
 *  testGoldenBytesModelLinearFrozenV7 for that). */
static void testGoldenBytesModelReluV5(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symIntOutputQ = quantizationInitSymInt32WithBits(SR_HALF_AWAY, 12);
    quantization_t *asymPropLossQ = quantizationInitAsym(8, HALF_AWAY);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.outputQ = symIntOutputQ;
    lq.propLossQ = asymPropLossQ;

    layer_t *layer = reluLayerInitOwning(&lq);
    reluConfig_t *cfg = layer->config->relu;
    symInt32QConfig_t *outputCfg = cfg->outputQ->qConfig;
    outputCfg->scale = odtTestScale(0.5f);
    asymQConfig_t *propLossCfg = cfg->propLossQ->qConfig;
    /* code-domain re-pin (group-quant PR4, D6): the in-memory zp is a
     * uint16 CODE-domain value; +3 replaces the old value-domain -3. */
    propLossCfg->scales[0] = odtTestScale(0.25f);
    propLossCfg->zeroPoints[0] = 3;

    layer_t *model[] = {layer};
    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(model, 1), f);
    fclose(f);
    freeReluLayer(layer);
    freeQuantization(asymPropLossQ);
    freeQuantization(symIntOutputQ);
    freeQuantization(floatQ);

    static const uint8_t expected[] = {
        /* magic */ 'O', 'D', 'T', 'S',
        /* version u32 LE */ 0x0B, 0x00, 0x00, 0x00,
        /* layerCount u32 LE */ 0x01, 0x00, 0x00, 0x00,
        /* wiring: chain */ 0x00,
        /* tag RELU */ 0x01,
        /* forwardMath: ARITH_FLOAT32, HALF_AWAY */ 0x00, 0x00,
        /* propLossMath: ARITH_SYM_INT32 (packed propLossQ), HALF_AWAY */ 0x01, 0x00,
        /* outputQ: SYM_INT32, scale 0.5 = m 16384, e -15, SR_HALF_AWAY, qMaxBits 12 */
        0x02, 0x00, 0x40, 0xF1, 0xFF, 0x01, 0x0C,
        /* propLossQ: ASYM, numGroups 1 u32 LE, groupSize 0 u32 LE, scales[0]
         * 0.25 = m 16384, e -16, zeroPoints[0] 3 u16 LE, qBits 8, HALF_AWAY */
        0x04, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0xF0, 0xFF, 0x03, 0x00,
        0x08, 0x00};

    uint8_t got[sizeof(expected) + 8] = {0};
    f = fopen(FILE_PATH, "rb");
    size_t fileBytes = fread(got, 1, sizeof(got), f);
    fclose(f);

    TEST_ASSERT_EQUAL_size_t(sizeof(expected), fileBytes);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));
}

/*! GOLDEN BYTES (wire format v9): a stored scale is written as its
 *  dyadic fields, `u16 m` then `i16 e` (both LE), never as a float. The
 *  scales are not powers of two, so a float encoding or swapped fields
 *  cannot produce these bytes: 0.375 = 24576 * 2^-16, 3.0 = 24576 * 2^-13. */
static void testSerializeScaleRecordIsDyadicV9(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symIntOutputQ = quantizationInitSymInt32WithBits(SR_HALF_AWAY, 12);
    quantization_t *asymPropLossQ = quantizationInitAsym(8, HALF_AWAY);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.outputQ = symIntOutputQ;
    lq.propLossQ = asymPropLossQ;

    layer_t *layer = reluLayerInitOwning(&lq);
    reluConfig_t *cfg = layer->config->relu;
    symInt32QConfig_t *outputCfg = cfg->outputQ->qConfig;
    outputCfg->scale = odtTestScale(0.375f);
    asymQConfig_t *propLossCfg = cfg->propLossQ->qConfig;
    propLossCfg->scales[0] = odtTestScale(3.0f);
    propLossCfg->zeroPoints[0] = 3;

    layer_t *model[] = {layer};
    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(model, 1), f);
    fclose(f);
    freeReluLayer(layer);
    freeQuantization(asymPropLossQ);
    freeQuantization(symIntOutputQ);
    freeQuantization(floatQ);

    static const uint8_t expected[] = {
        /* magic */ 'O', 'D', 'T', 'S',
        /* version u32 LE */ 0x0B, 0x00, 0x00, 0x00,
        /* layerCount u32 LE */ 0x01, 0x00, 0x00, 0x00,
        /* wiring: chain */ 0x00,
        /* tag RELU */ 0x01,
        /* forwardMath ARITH_FLOAT32, propLossMath ARITH_SYM_INT32 (packed propLossQ) */ 0x00, 0x00,
        0x01, 0x00,
        /* outputQ: SYM_INT32, scale m 24576 u16 LE, e -16 i16 LE, SR_HALF_AWAY,
         * qMaxBits 12 */
        0x02, 0x00, 0x60, 0xF0, 0xFF, 0x01, 0x0C,
        /* propLossQ: ASYM, numGroups 1, groupSize 0, scales[0] m 24576 e -13,
         * zeroPoints[0] 3, qBits 8, HALF_AWAY */
        0x04, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x60, 0xF3, 0xFF, 0x03, 0x00,
        0x08, 0x00};

    uint8_t got[sizeof(expected) + 8] = {0};
    f = fopen(FILE_PATH, "rb");
    size_t fileBytes = fread(got, 1, sizeof(got), f);
    fclose(f);

    TEST_ASSERT_EQUAL_size_t(sizeof(expected), fileBytes);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));
}

static void serializeReluWithOutputScale(odtScale_t scale) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symIntOutputQ = quantizationInitSymInt32WithBits(HALF_AWAY, 12);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.outputQ = symIntOutputQ;
    layer_t *layer = reluLayerInitOwning(&lq);
    symInt32QConfig_t *outputCfg = layer->config->relu->outputQ->qConfig;
    outputCfg->scale = scale;

    layer_t *model[] = {layer};
    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(model, 1), f);
    fclose(f);
    freeReluLayer(layer);
    freeQuantization(symIntOutputQ);
    freeQuantization(floatQ);
}

/*! The writer never puts a non-canonical scale on the wire: the reader would
 *  reject the file, so the error belongs at the save. */
static void testSerializeRejectsNonCanonicalScale(void) {
    ASSERT_EXITS_WITH_OUTPUT(1, "scale {m=0, e=0} is not canonical",
                             serializeReluWithOutputScale((odtScale_t){.m = 0, .e = 0}));
    ASSERT_EXITS_WITH_OUTPUT(1, "scale {m=16384, e=114} is not canonical",
                             serializeReluWithOutputScale((odtScale_t){.m = 16384, .e = 114}));
}

/*! GOLDEN BYTES (group-quant PR4, Task 4, wire format v5): the numGroups>1
 *  sibling of testGoldenBytesModelReluV5 above -- pins that a GROUPED ASYM
 *  record (numGroups=2, groupSize=3) serializes with every group's scale
 *  AND zeroPoint in order (scales[] array fully, THEN zeroPoints[] array
 *  fully -- not interleaved), not just element 0. Mirrors
 *  testGoldenBytesModelReluSymGroupedOutputV5's role for SYM. zeroPoints are
 *  chosen non-trivial and byte-order-sensitive (3 and 0x1234) so an
 *  endianness or field-order bug in the u16 write is caught byte-exact. */
static void testGoldenBytesModelReluAsymGroupedPropLossV5(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *asymGroupedPropLossQ = quantizationInitAsymGrouped(8, HALF_AWAY, 2, 3);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.propLossQ = asymGroupedPropLossQ;

    layer_t *layer = reluLayerInitOwning(&lq);
    reluConfig_t *cfg = layer->config->relu;
    asymQConfig_t *propLossCfg = cfg->propLossQ->qConfig;
    propLossCfg->scales[0] = odtTestScale(0.5f);
    propLossCfg->scales[1] = odtTestScale(0.25f);
    propLossCfg->zeroPoints[0] = 3;
    propLossCfg->zeroPoints[1] = 0x1234;

    layer_t *model[] = {layer};
    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(model, 1), f);
    fclose(f);
    freeReluLayer(layer);
    freeQuantization(asymGroupedPropLossQ);
    freeQuantization(floatQ);

    static const uint8_t expected[] = {
        /* magic */ 'O', 'D', 'T', 'S',
        /* version u32 LE */ 0x0B, 0x00, 0x00, 0x00,
        /* layerCount u32 LE */ 0x01, 0x00, 0x00, 0x00,
        /* wiring: chain */ 0x00,
        /* tag RELU */ 0x01,
        /* forwardMath: ARITH_FLOAT32, HALF_AWAY */ 0x00, 0x00,
        /* propLossMath: ARITH_SYM_INT32 (packed propLossQ), HALF_AWAY */ 0x01, 0x00,
        /* outputQ FLOAT32 */ 0x01,
        /* propLossQ: ASYM, numGroups 2 u32 LE, groupSize 3 u32 LE,
         * scales[0] 0.5 = {16384, -15} / scales[1] 0.25 = {16384, -16},
         * zeroPoints[0] 3 / zeroPoints[1] 0x1234 u16 LE,
         * qBits 8, HALF_AWAY */
        0x04, 0x02, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x40, 0xF1, 0xFF, 0x00, 0x40,
        0xF0, 0xFF, 0x03, 0x00, 0x34, 0x12, 0x08, 0x00};

    uint8_t got[sizeof(expected) + 8] = {0};
    f = fopen(FILE_PATH, "rb");
    size_t fileBytes = fread(got, 1, sizeof(got), f);
    fclose(f);

    TEST_ASSERT_EQUAL_size_t(sizeof(expected), fileBytes);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));
}

/*! GOLDEN BYTES (group-quant PR1, wire format v5 -- record layout unchanged
 *  since v4, only the header version byte bumped by Task 4's ASYM re-layout):
 *  the SYM qConfig record itself — `u32 numGroups`, `u32 groupSize`, then
 *  `f32 scales[numGroups]`, THEN the pre-existing `u8 qBits`/`u8 rounding`
 *  tail (unchanged order/width from v3). PR1 is always numGroups=1,
 *  groupSize=0 (the "whole tensor" sentinel — Quantization.h), so this pins
 *  the minimal one-scale case; see testGoldenBytesModelReluSymGroupedOutputV5
 *  below for the numGroups>1 golden (group-quant PR2, Task 5). propLossQ
 *  (FLOAT32, a single 0x01 tag byte) sits immediately after the SYM record,
 *  so its offset is the drift alarm for the record's new +8-byte width
 *  (numGroups u32 + groupSize u32) versus the old v3 layout.
 *  Mutation guard: swapping the numGroups/groupSize write order in
 *  Serialize.c's SYM arm flips bytes 18-25 below and fails this pin. */
static void testGoldenBytesModelReluSymOutputV5(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symOutputQ = quantizationInitSym(6, HALF_AWAY);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.outputQ = symOutputQ;

    layer_t *layer = reluLayerInitOwning(&lq);
    reluConfig_t *cfg = layer->config->relu;
    symQConfig_t *outputCfg = cfg->outputQ->qConfig;
    outputCfg->scales[0] = odtTestScale(0.5f);

    layer_t *model[] = {layer};
    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(model, 1), f);
    fclose(f);
    freeReluLayer(layer);
    freeQuantization(symOutputQ);
    freeQuantization(floatQ);

    static const uint8_t expected[] = {
        /* magic */ 'O', 'D', 'T', 'S',
        /* version u32 LE */ 0x0B, 0x00, 0x00, 0x00,
        /* layerCount u32 LE */ 0x01, 0x00, 0x00, 0x00,
        /* wiring: chain */ 0x00,
        /* tag RELU */ 0x01,
        /* forwardMath: ARITH_SYM_INT32 (packed outputQ), HALF_AWAY */ 0x01, 0x00,
        /* propLossMath: ARITH_FLOAT32, HALF_AWAY */ 0x00, 0x00,
        /* outputQ: SYM, numGroups 1 u32 LE, groupSize 0 u32 LE,
         * scales[0] 0.5 = {16384, -15}, qBits 6, HALF_AWAY */
        0x03, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0xF1, 0xFF, 0x06, 0x00,
        /* propLossQ FLOAT32 */ 0x01};

    uint8_t got[sizeof(expected) + 8] = {0};
    f = fopen(FILE_PATH, "rb");
    size_t fileBytes = fread(got, 1, sizeof(got), f);
    fclose(f);

    TEST_ASSERT_EQUAL_size_t(sizeof(expected), fileBytes);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));
}

/*! GOLDEN BYTES (group-quant PR2, Task 5, wire format v5 -- record layout
 *  unchanged since v4): the numGroups>1 sibling of
 *  testGoldenBytesModelReluSymOutputV5 above -- pins that a GROUPED SYM
 *  record (numGroups=2, groupSize=3) serializes with every group's scale in
 *  order, not just scales[0]. Serialize.c's SYM arm needed no changes for
 *  this (group-general since PR1 — it already loops `symQC->numGroups`
 *  writes); this golden is the writer-side regression net Task 5 owes per
 *  the comment above. */
static void testGoldenBytesModelReluSymGroupedOutputV5(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symGroupedOutputQ = quantizationInitSymGrouped(6, HALF_AWAY, 2, 3);

    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.outputQ = symGroupedOutputQ;

    layer_t *layer = reluLayerInitOwning(&lq);
    reluConfig_t *cfg = layer->config->relu;
    symQConfig_t *outputCfg = cfg->outputQ->qConfig;
    outputCfg->scales[0] = odtTestScale(0.5f);
    outputCfg->scales[1] = odtTestScale(0.25f);

    layer_t *model[] = {layer};
    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(model, 1), f);
    fclose(f);
    freeReluLayer(layer);
    freeQuantization(symGroupedOutputQ);
    freeQuantization(floatQ);

    static const uint8_t expected[] = {
        /* magic */ 'O', 'D', 'T', 'S',
        /* version u32 LE */ 0x0B, 0x00, 0x00, 0x00,
        /* layerCount u32 LE */ 0x01, 0x00, 0x00, 0x00,
        /* wiring: chain */ 0x00,
        /* tag RELU */ 0x01,
        /* forwardMath: ARITH_SYM_INT32 (packed outputQ), HALF_AWAY */ 0x01, 0x00,
        /* propLossMath: ARITH_FLOAT32, HALF_AWAY */ 0x00, 0x00,
        /* outputQ: SYM, numGroups 2 u32 LE, groupSize 3 u32 LE,
         * scales[0] 0.5 = {16384, -15} / scales[1] 0.25 = {16384,
         * -16}, qBits 6, HALF_AWAY */
        0x03, 0x02, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x40, 0xF1, 0xFF, 0x00, 0x40,
        0xF0, 0xFF, 0x06, 0x00,
        /* propLossQ FLOAT32 */ 0x01};

    uint8_t got[sizeof(expected) + 8] = {0};
    f = fopen(FILE_PATH, "rb");
    size_t fileBytes = fread(got, 1, sizeof(got), f);
    fclose(f);

    TEST_ASSERT_EQUAL_size_t(sizeof(expected), fileBytes);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));
}

/*! GOLDEN BYTES (#370/#380, wire format v5): MAXPOOL1D record pinning the
 *  kernel geometry encoding (size/stride/dilation/padding as u32 LE +
 *  paddingType u8) — the fields that were raw host size_t in v1. MAXPOOL1D
 *  carries no parameters, so (like RELU above) no grad-presence byte appears
 *  in this record. FLOAT32-only (no SYM/ASYM qConfig), so only the header
 *  version byte changes for Task 4's v5 bump. */
static void testGoldenBytesModelMaxPool1dV5(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    maxPool1dInit_t init = {.kernelSize = 3, .inputChannels = 4, .inputLength = 10, .stride = 2};
    layer_t *layer = maxPool1dLayerInitOwning(&init, &lq);

    layer_t *model[] = {layer};
    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(model, 1), f);
    fclose(f);
    freeMaxPool1dLayer(layer);
    freeQuantization(floatQ);

    static const uint8_t expected[] = {/* magic */ 'O',
                                       'D',
                                       'T',
                                       'S',
                                       /* version u32 LE */ 0x0B,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* layerCount u32 LE */ 0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* wiring: chain */ 0x00,
                                       /* tag MAXPOOL1D */ 0x04,
                                       /* kernel size 3 u32 LE */ 0x03,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* paddingType VALID */ 0x00,
                                       /* stride 2 u32 LE */ 0x02,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* dilation 1 u32 LE */ 0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* padding 0 u32 LE */ 0x00,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* forwardMath + propLossMath */ 0x00,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* outputQ FLOAT32, propLossQ FLOAT32 */ 0x01,
                                       0x01};

    uint8_t got[sizeof(expected) + 8] = {0};
    f = fopen(FILE_PATH, "rb");
    size_t fileBytes = fread(got, 1, sizeof(got), f);
    fclose(f);

    TEST_ASSERT_EQUAL_size_t(sizeof(expected), fileBytes);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));
}

/*! GOLDEN BYTES (#380, wire format v7): a FROZEN Linear layer's weight AND
 *  bias parameter records each lead with a hasGrad=0x00 presence byte
 *  followed directly by the param tensor — no grad tensor on the wire at
 *  all. Pins the exact byte layout the v3-introduced grad-presence byte
 *  introduces (the counterpart to the trainable case, which round-trips a
 *  hasGrad=0x01 byte followed by param THEN grad in testRoundTripLinear).
 *  Both weight and bias here are FLOAT32, so neither the group-quant v4 SYM
 *  bump nor Task 4's v5 ASYM bump touches this record's bytes beyond the
 *  header version. v7 (#391) inserts the u8 hasBias presence byte between
 *  the weights and bias records. Values are overwritten post-construction
 *  (random Kaiming init is not pin-stable). */
static void testGoldenBytesModelLinearFrozenV7(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    linearInit_t init = {.inFeatures = 1,
                         .outFeatures = 1,
                         .trainable = TRAINABLE_FALSE,
                         .weightInit.key = &initKey};
    layer_t *layer = linearLayerInitOwning(&init, &lq);
    linearConfig_t *cfg = layer->config->linear;

    tensorFillFromFloatBuffer(cfg->weights->param, (float[]){2.0f}, 1);
    tensorFillFromFloatBuffer(cfg->bias->param, (float[]){-1.0f}, 1);

    layer_t *model[] = {layer};
    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(model, 1), f);
    fclose(f);
    freeLinearLayer(layer);
    freeQuantization(floatQ);

    static const uint8_t expected[] = {/* magic */ 'O',
                                       'D',
                                       'T',
                                       'S',
                                       /* version u32 LE */ 0x0B,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* layerCount u32 LE */ 0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* wiring: chain */ 0x00,
                                       /* tag LINEAR */ 0x00,
                                       /* weights: hasGrad=0 (v3 grad-presence byte) */ 0x00,
                                       /* weights param shape: rank 2 u32 LE */ 0x02,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* dims [1,1] u32 LE */ 0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* orderOfDimensions [0,1] u32 LE */ 0x00,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* qtype FLOAT32 */ 0x01,
                                       /* data payload: 1x f32 LE = 2.0f */ 0x00,
                                       0x00,
                                       0x00,
                                       0x40,
                                       /* hasBias=1 (v7 bias-presence byte, #391) */ 0x01,
                                       /* bias: hasGrad=0 (v3 grad-presence byte) */ 0x00,
                                       /* bias param shape: rank 1 u32 LE */ 0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* dims [1] u32 LE */ 0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* orderOfDimensions [0] u32 LE */ 0x00,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* qtype FLOAT32 */ 0x01,
                                       /* data payload: 1x f32 LE = -1.0f */ 0x00,
                                       0x00,
                                       0x80,
                                       0xBF,
                                       /* forwardMath: ARITH_FLOAT32, HALF_AWAY */ 0x00,
                                       0x00,
                                       /* weightGradMath: ARITH_FLOAT32, HALF_AWAY */ 0x00,
                                       0x00,
                                       /* biasGradMath: ARITH_FLOAT32, HALF_AWAY */ 0x00,
                                       0x00,
                                       /* propLossMath: ARITH_FLOAT32, HALF_AWAY */ 0x00,
                                       0x00,
                                       /* outputQ FLOAT32, propLossQ FLOAT32 */ 0x01,
                                       0x01};

    uint8_t got[sizeof(expected) + 8] = {0};
    f = fopen(FILE_PATH, "rb");
    size_t fileBytes = fread(got, 1, sizeof(got), f);
    fclose(f);

    TEST_ASSERT_EQUAL_size_t(sizeof(expected), fileBytes);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));
}

/*! GOLDEN BYTES (#460, wire format v6): a frozen (no grads), affine,
 *  tracking BATCHNORM1D record. C = 2, eps 0.5, VALUE momentum 0.25,
 *  gamma {1, 2}, beta {0.5, -1}, running_mean {0.25, -0.5},
 *  running_var {1, 4}, num_batches_tracked 0x0102030405060708. */
static void testGoldenBytesModelBatchNorm1dV6(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *layer =
        batchNorm1dLayerInitOwning(&(batchNorm1dInit_t){.numChannels = 2,
                                                        .eps = 0.5f,
                                                        .momentumMode = BN_MOMENTUM_VALUE,
                                                        .momentum = 0.25f,
                                                        .trainable = TRAINABLE_FALSE},
                                   &lq);
    batchNorm1dConfig_t *c = layer->config->batchNorm1d;
    ((float *)c->gamma->param->data)[1] = 2.0f;
    ((float *)c->beta->param->data)[0] = 0.5f;
    ((float *)c->beta->param->data)[1] = -1.0f;
    ((float *)c->runningMean->data)[0] = 0.25f;
    ((float *)c->runningMean->data)[1] = -0.5f;
    ((float *)c->runningVar->data)[1] = 4.0f;
    c->numBatchesTracked = 0x0102030405060708u;

    layer_t *model[] = {layer};
    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(model, 1), f);
    fclose(f);
    freeBatchNorm1dLayer(layer);
    freeQuantization(floatQ);

    static const uint8_t expected[] = {
        'O', 'D', 'T', 'S', /* version */ 0x0B, 0x00, 0x00, 0x00,
        /* layerCount */ 0x01, 0x00, 0x00, 0x00,
        /* wiring: chain */ 0x00,
        /* tag BATCHNORM1D */ 0x0D,
        /* numChannels */ 0x02, 0x00, 0x00, 0x00,
        /* eps 0.5f */ 0x00, 0x00, 0x00, 0x3F,
        /* momentumMode VALUE */ 0x01,
        /* momentum 0.25f */ 0x00, 0x00, 0x80, 0x3E,
        /* affine */ 0x01, /* track */ 0x01,
        /* gamma: hasGrad 0, rank 1, dims {2}, order {0}, FLOAT32, {1, 2} */
        0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
        0x00, 0x80, 0x3F, 0x00, 0x00, 0x00, 0x40,
        /* beta: {0.5, -1} */
        0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
        0x00, 0x00, 0x3F, 0x00, 0x00, 0x80, 0xBF,
        /* running_mean {0.25, -0.5} */ 0x00, 0x00, 0x80, 0x3E, 0x00, 0x00, 0x00, 0xBF,
        /* running_var {1, 4} */ 0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x80, 0x40,
        /* num_batches_tracked u64 LE */ 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
        /* forwardMath, propLossMath: ARITH_FLOAT32, HALF_AWAY */ 0x00, 0x00, 0x00, 0x00,
        /* outputQ, propLossQ: FLOAT32 */ 0x01, 0x01};

    uint8_t got[sizeof(expected) + 8] = {0};
    f = fopen(FILE_PATH, "rb");
    size_t fileBytes = fread(got, 1, sizeof(got), f);
    fclose(f);
    TEST_ASSERT_EQUAL_size_t(sizeof(expected), fileBytes);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));
}

/*! GOLDEN BYTES (BFP epic PR1, Task 7, wire format v5): the
 *  BFP qConfig record -- `u32 numGroups`, `u32 groupSize`, `u8
 *  exponents[numGroups]`, then `u8 mantissaBits`, `u8 exponentBits`, `u8
 *  roundingMode` -- followed by the packed mantissa payload
 *  (calcNumberOfBytesForData, mirroring every other dtype). Shape {2,4}
 *  grouped per-row (numGroups=2, groupSize=4): the packed nibbles are
 *  hand-computed from mantissa codes {1,-1,2,-2,3,-3,4,-4} (4-bit two's
 *  complement, low nibble = even-indexed element, high nibble = odd-indexed
 *  element, byte-for-byte per packChunkGuarded/byteConversion's bit order)
 *  and written directly into the tensor's data buffer -- no conversion
 *  routine involved, isolating this test from the separate quantize/pack-path
 *  coverage (epic PR1 Tasks 2-4). Exponents are set to arbitrary non-bias
 *  values (init's zero-state is the bias, 127 for exponentBits=8) to pin
 *  that the writer emits the CURRENT config, not a derived one.
 *  Mutation guard: swapping the mantissaBits/exponentBits write order in
 *  Serialize.c's BFP arm flips bytes 31-32 below and fails this pin. */
static void testGoldenBytesBfpQConfigRecordV5(void) {
    size_t *dims = reserveMemory(2 * sizeof(size_t));
    dims[0] = 2;
    dims[1] = 4;
    size_t *order = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 2, order);
    tensor_t *src = initTensor(shape, quantizationInitBfpGrouped(4, 8, HALF_AWAY, 2, 4), NULL);

    bfpQConfig_t *qc = src->quantization->qConfig;
    qc->exponents[0] = 5;
    qc->exponents[1] = 250;
    uint8_t payload[] = {0xF1, 0xE2, 0xD3, 0xC4}; /* codes {1,-1,2,-2,3,-3,4,-4}, 4-bit packed */
    memcpy(src->data, payload, sizeof(payload));

    FILE *f = fopen(FILE_PATH, "wb");
    serializeTensor(src, f);
    fclose(f);
    freeTensor(src);

    static const uint8_t expected[] = {
        /* numberOfDimensions u32 LE */ 0x02, 0x00, 0x00, 0x00,
        /* dimensions[2] u32 LE */ 0x02, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
        /* orderOfDimensions[2] u32 LE */ 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        /* qtype BFP */ 0x06,
        /* numGroups 2 u32 LE */ 0x02, 0x00, 0x00, 0x00,
        /* groupSize 4 u32 LE */ 0x04, 0x00, 0x00, 0x00,
        /* exponents[2] */ 0x05, 0xFA,
        /* mantissaBits 4, exponentBits 8, roundingMode HALF_AWAY */ 0x04, 0x08, 0x00,
        /* payload: packed 4-bit mantissas, codes {1,-1,2,-2,3,-3,4,-4} */
        0xF1, 0xE2, 0xD3, 0xC4};

    uint8_t got[sizeof(expected) + 8] = {0};
    f = fopen(FILE_PATH, "rb");
    size_t fileBytes = fread(got, 1, sizeof(got), f);
    fclose(f);

    TEST_ASSERT_EQUAL_size_t(sizeof(expected), fileBytes);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));
}

/*! #370: every fwrite is length-checked — a stream that accepts no bytes (here:
 *  a read-only FILE*) must fail fast instead of silently producing a partial
 *  file. */
static void testSerializeFailsFastOnUnwritableStream(void) {
    size_t *dims = reserveMemory(2 * sizeof(size_t));
    dims[0] = 2;
    dims[1] = 3;
    size_t *order = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 2, order);
    tensor_t *src = initTensor(shape, quantizationInitFloat(), NULL);

    FILE *f = fopen(FILE_PATH, "wb");
    fclose(f);
    f = fopen(FILE_PATH, "rb");
    ASSERT_EXITS_WITH_FAILURE(serializeTensor(src, f));
    fclose(f);

    freeTensor(src);
}

#if SIZE_MAX > UINT32_MAX
/*! #370: the wire pins counts/dims to u32 — a size_t dimension that cannot fit
 *  must fail fast on serialize instead of silently truncating on the wire. */
static void testSerializeFailsFastOnDimensionBeyondU32(void) {
    size_t *dims = reserveMemory(2 * sizeof(size_t));
    dims[0] = 2;
    dims[1] = 3;
    size_t *order = reserveMemory(2 * sizeof(size_t));
    setOrderOfDimsForNewTensor(2, order);
    shape_t *shape = reserveMemory(sizeof(shape_t));
    setShape(shape, dims, 2, order);
    tensor_t *src = initTensor(shape, quantizationInitFloat(), NULL);

    /* Lie about the first dimension AFTER allocation; the guard fires in
     * serializeShape, before any data-payload write could read past the real
     * 2x3 allocation. */
    src->shape->dimensions[0] = ((size_t)UINT32_MAX) + 2u;

    FILE *f = fopen(FILE_PATH, "wb");
    ASSERT_EXITS_WITH_FAILURE(serializeTensor(src, f));
    fclose(f);

    src->shape->dimensions[0] = 2;
    freeTensor(src);
}
#endif

/*! #370: LayerNorm's numNormDims drives the normalizedShape read count; a
 *  mismatched record would write file entries past the skeleton's array (and
 *  pre-v2 did so silently — both fixtures carry 20 gamma/beta elements, so the
 *  tensor payload checks alone cannot see it). */
static void testDeserializeLayerNormRejectsNumNormDimsMismatch(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    size_t serialShapeValues[] = {4, 5};
    layerNormInit_t serialInit = {
        .normalizedShape = serialShapeValues, .numNormDims = 2, .eps = 1e-3f};
    layer_t *serialLayer = layerNormLayerInitOwning(&serialInit, &lq);

    size_t skeletonShapeValues[] = {20};
    layerNormInit_t skeletonInit = {
        .normalizedShape = skeletonShapeValues, .numNormDims = 1, .eps = 1e-3f};
    layer_t *skeletonLayer = layerNormLayerInitOwning(&skeletonInit, &lq);

    layer_t *serialModel[] = {serialLayer};
    layer_t *skeletonModel[] = {skeletonLayer};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    f = fopen(FILE_PATH, "rb");
    ASSERT_EXITS_WITH_FAILURE(deserializeModel(&MODEL_CHAIN(skeletonModel, 1), f));
    fclose(f);

    freeLayerNormLayer(skeletonLayer);
    freeLayerNormLayer(serialLayer);
    freeQuantization(floatQ);
}

/*! #380 PR3: relaxes the old PR1 STRICT mismatch contract pinned above
 *  (Leo approved 2026-07-22) — a TRAINABLE-serialized model's grad-presence
 *  byte (1) deserialized into a FROZEN-built skeleton (parameter->grad ==
 *  NULL) must now be TOLERATED: the grad record is parsed and discarded
 *  (skipSerializedTensor), not treated as file corruption. Two stacked
 *  Linear layers with DIFFERENT in/out feature counts (so a stream desync
 *  produces garbage rather than a coincidental pass): layer 1 deserializes
 *  into a frozen skeleton (its weights+bias grad records get skipped, twice
 *  in a row), layer 2 into a trainable one — layer 2's param AND grad
 *  values parsing correctly right after those two skips is the stream-sync
 *  proof. */
static void testDeserializeSkipsGradIntoFrozenSkeleton(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);

    const rngKey_t serialKey0 = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t serialKey1 = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 1u);
    const rngKey_t skeletonKey0 = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 0u);
    const rngKey_t skeletonKey1 = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 1u);
    linearInit_t init1 = {.inFeatures = 4, .outFeatures = 3, .weightInit.key = &serialKey0};
    linearInit_t init2 = {.inFeatures = 3, .outFeatures = 5, .weightInit.key = &serialKey1};

    layer_t *serialLayer1 = linearLayerInitOwning(&init1, &lq);
    layer_t *serialLayer2 = linearLayerInitOwning(&init2, &lq);

    linearConfig_t *serialCfg1 = serialLayer1->config->linear;
    linearConfig_t *serialCfg2 = serialLayer2->config->linear;

    size_t numWeights1 = calcNumberOfElementsByTensor(serialCfg1->weights->param);
    size_t numBiases1 = calcNumberOfElementsByTensor(serialCfg1->bias->param);
    size_t numWeights2 = calcNumberOfElementsByTensor(serialCfg2->weights->param);
    size_t numBiases2 = calcNumberOfElementsByTensor(serialCfg2->bias->param);

    /* Seed layer2's grads non-zero so its round trip is distinguishable from
     * a no-op. Layer1's grads are irrelevant on the serial side: its
     * skeleton is frozen, so they never get read regardless of their value. */
    float *weightGradSeed2 = reserveMemory(numWeights2 * sizeof(float));
    for (size_t i = 0; i < numWeights2; i++) {
        weightGradSeed2[i] = (float)i + 0.5f;
    }
    tensorFillFromFloatBuffer(serialCfg2->weights->grad, weightGradSeed2, numWeights2);

    float *biasGradSeed2 = reserveMemory(numBiases2 * sizeof(float));
    for (size_t i = 0; i < numBiases2; i++) {
        biasGradSeed2[i] = (float)i - 1.5f;
    }
    tensorFillFromFloatBuffer(serialCfg2->bias->grad, biasGradSeed2, numBiases2);

    layer_t *serialModel[] = {serialLayer1, serialLayer2};

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 2), f);
    fclose(f);

    linearInit_t frozenInit1 = init1;
    frozenInit1.trainable = TRAINABLE_FALSE;
    frozenInit1.weightInit.key = &skeletonKey0;
    init2.weightInit.key = &skeletonKey1;
    layer_t *skeletonLayer1 = linearLayerInitOwning(&frozenInit1, &lq);
    layer_t *skeletonLayer2 = linearLayerInitOwning(&init2, &lq);
    layer_t *skeletonModel[] = {skeletonLayer1, skeletonLayer2};

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(skeletonModel, 2), f);
    fclose(f);

    linearConfig_t *skeletonCfg1 = skeletonLayer1->config->linear;
    linearConfig_t *skeletonCfg2 = skeletonLayer2->config->linear;

    /* CAPTURE every assertion value before any free. */
    bool capturedSkeletonWeights1GradNull = (skeletonCfg1->weights->grad == NULL);
    bool capturedSkeletonBias1GradNull = (skeletonCfg1->bias->grad == NULL);

    float *capturedSerialW1 = reserveMemory(numWeights1 * sizeof(float));
    float *capturedSkeletonW1 = reserveMemory(numWeights1 * sizeof(float));
    for (size_t i = 0; i < numWeights1; i++) {
        capturedSerialW1[i] = ((float *)serialCfg1->weights->param->data)[i];
        capturedSkeletonW1[i] = ((float *)skeletonCfg1->weights->param->data)[i];
    }
    float *capturedSerialB1 = reserveMemory(numBiases1 * sizeof(float));
    float *capturedSkeletonB1 = reserveMemory(numBiases1 * sizeof(float));
    for (size_t i = 0; i < numBiases1; i++) {
        capturedSerialB1[i] = ((float *)serialCfg1->bias->param->data)[i];
        capturedSkeletonB1[i] = ((float *)skeletonCfg1->bias->param->data)[i];
    }

    float *capturedSerialW2 = reserveMemory(numWeights2 * sizeof(float));
    float *capturedSkeletonW2 = reserveMemory(numWeights2 * sizeof(float));
    float *capturedSerialWGrad2 = reserveMemory(numWeights2 * sizeof(float));
    float *capturedSkeletonWGrad2 = reserveMemory(numWeights2 * sizeof(float));
    for (size_t i = 0; i < numWeights2; i++) {
        capturedSerialW2[i] = ((float *)serialCfg2->weights->param->data)[i];
        capturedSkeletonW2[i] = ((float *)skeletonCfg2->weights->param->data)[i];
        capturedSerialWGrad2[i] = ((float *)serialCfg2->weights->grad->data)[i];
        capturedSkeletonWGrad2[i] = ((float *)skeletonCfg2->weights->grad->data)[i];
    }
    float *capturedSerialB2 = reserveMemory(numBiases2 * sizeof(float));
    float *capturedSkeletonB2 = reserveMemory(numBiases2 * sizeof(float));
    float *capturedSerialBGrad2 = reserveMemory(numBiases2 * sizeof(float));
    float *capturedSkeletonBGrad2 = reserveMemory(numBiases2 * sizeof(float));
    for (size_t i = 0; i < numBiases2; i++) {
        capturedSerialB2[i] = ((float *)serialCfg2->bias->param->data)[i];
        capturedSkeletonB2[i] = ((float *)skeletonCfg2->bias->param->data)[i];
        capturedSerialBGrad2[i] = ((float *)serialCfg2->bias->grad->data)[i];
        capturedSkeletonBGrad2[i] = ((float *)skeletonCfg2->bias->grad->data)[i];
    }

    /* FREE in reverse-init order. */
    freeReservedMemory(biasGradSeed2);
    freeReservedMemory(weightGradSeed2);
    freeLinearLayer(skeletonLayer2);
    freeLinearLayer(skeletonLayer1);
    freeLinearLayer(serialLayer2);
    freeLinearLayer(serialLayer1);
    freeQuantization(floatQ);

    /* ASSERT on captured. */
    TEST_ASSERT_TRUE(capturedSkeletonWeights1GradNull);
    TEST_ASSERT_TRUE(capturedSkeletonBias1GradNull);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialW1, capturedSkeletonW1, numWeights1);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialB1, capturedSkeletonB1, numBiases1);

    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialW2, capturedSkeletonW2, numWeights2);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialWGrad2, capturedSkeletonWGrad2, numWeights2);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialB2, capturedSkeletonB2, numBiases2);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialBGrad2, capturedSkeletonBGrad2, numBiases2);

    freeReservedMemory(capturedSerialW1);
    freeReservedMemory(capturedSkeletonW1);
    freeReservedMemory(capturedSerialB1);
    freeReservedMemory(capturedSkeletonB1);
    freeReservedMemory(capturedSerialW2);
    freeReservedMemory(capturedSkeletonW2);
    freeReservedMemory(capturedSerialWGrad2);
    freeReservedMemory(capturedSkeletonWGrad2);
    freeReservedMemory(capturedSerialB2);
    freeReservedMemory(capturedSkeletonB2);
    freeReservedMemory(capturedSerialBGrad2);
    freeReservedMemory(capturedSkeletonBGrad2);
}

/*! group-quant PR1 mutation guard: skipSerializedTensor's SYM branch must
 *  parse the v4 record (numGroups/groupSize before the scales array) or the
 *  stream desyncs after the skip. Mirrors
 *  testDeserializeSkipsGradIntoFrozenSkeleton (#380 PR3) but gives the
 *  trainable serial-side layer a packed SYM weight-grad (instead of the
 *  FLOAT32 default) so the skipped record actually exercises the SYM
 *  qConfig arm. serializeLayer's LINEAR arm writes weights (param THEN
 *  grad) immediately followed by bias -- a byte-count drift in the SYM grad
 *  skip corrupts the bias read that follows, so asserting bias round-trips
 *  correctly proves (or, pre-fix, disproves) the skip stayed in sync. */
static void testDeserializeSkipsSymGradIntoFrozenSkeleton(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symGradQ = quantizationInitSym(8, HALF_AWAY);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.weightGradStorage = symGradQ;

    const rngKey_t serialKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t skeletonKey = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 0u);
    linearInit_t init = {.inFeatures = 4, .outFeatures = 3, .weightInit.key = &serialKey};
    layer_t *serialLayer = linearLayerInitOwning(&init, &lq);
    linearConfig_t *serialCfg = serialLayer->config->linear;

    size_t numWeights = calcNumberOfElementsByTensor(serialCfg->weights->param);
    float *weightGradSeed = reserveMemory(numWeights * sizeof(float));
    for (size_t i = 0; i < numWeights; i++) {
        weightGradSeed[i] = (float)i - 3.5f;
    }
    tensorFillFromFloatBuffer(serialCfg->weights->grad, weightGradSeed, numWeights);

    size_t numBiases = calcNumberOfElementsByTensor(serialCfg->bias->param);
    float *biasSeed = reserveMemory(numBiases * sizeof(float));
    for (size_t i = 0; i < numBiases; i++) {
        biasSeed[i] = (float)i + 0.25f;
    }
    tensorFillFromFloatBuffer(serialCfg->bias->param, biasSeed, numBiases);

    layer_t *serialModel[] = {serialLayer};
    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    fclose(f);

    linearInit_t frozenInit = init;
    frozenInit.trainable = TRAINABLE_FALSE;
    frozenInit.weightInit.key = &skeletonKey;
    layer_t *skeletonLayer = linearLayerInitOwning(&frozenInit, &lq);
    layer_t *skeletonModel[] = {skeletonLayer};

    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(skeletonModel, 1), f);
    fclose(f);

    linearConfig_t *skeletonCfg = skeletonLayer->config->linear;

    /* CAPTURE before frees. */
    bool capturedSkeletonGradNull = (skeletonCfg->weights->grad == NULL);
    float capturedSerialBias[3];
    float capturedSkeletonBias[3];
    for (size_t i = 0; i < numBiases; i++) {
        capturedSerialBias[i] = ((float *)serialCfg->bias->param->data)[i];
        capturedSkeletonBias[i] = ((float *)skeletonCfg->bias->param->data)[i];
    }

    /* FREE in reverse-init order. */
    freeReservedMemory(biasSeed);
    freeReservedMemory(weightGradSeed);
    freeLinearLayer(skeletonLayer);
    freeLinearLayer(serialLayer);
    freeQuantization(symGradQ);
    freeQuantization(floatQ);

    /* ASSERT on captured. */
    TEST_ASSERT_TRUE(capturedSkeletonGradNull);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(capturedSerialBias, capturedSkeletonBias, numBiases);
}

/* Two FLOAT32 ReLUs wired so buffer 1 has no consumer: a wiring the chain loop would misread. */
static const uint16_t g_skipStart[3] = {0, 1, 2}, g_skipIds[2] = {0, 0};

void testSerializeModelValidatesTheWiring(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *layers[2] = {reluLayerInit(&lq), reluLayerInit(&lq)};
    FILE *f = tmpfile();
    TEST_ASSERT_NOT_NULL(f);

    ASSERT_EXITS_WITH_OUTPUT(1, "serializeModel: wiring: buffer 1 has no consumer",
                             serializeModel(&(model_t){layers, 2, g_skipStart, g_skipIds}, f));

    fclose(f);
    freeReluLayer(layers[1]);
    freeReluLayer(layers[0]);
    freeQuantization(floatQ);
}

/* ODTS holds the conv's w, which the next forward overwrites from v and g: the writer refuses
 * the model before its first byte, so no half-written file is left behind. */
void testSerializeRefusesAWeightNormConv(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    const rngKey_t key = rngKeyFromSeed(5u);
    layer_t *layers[1] = {conv1dLayerInit(&(conv1dInit_t){.inChannels = 2,
                                                          .outChannels = 3,
                                                          .kernelSize = 3,
                                                          .weightInit.key = &key,
                                                          .weightNorm = true},
                                          &lq)};
    FILE *f = tmpfile();
    TEST_ASSERT_NOT_NULL(f);

    ASSERT_EXITS_WITH_OUTPUT(
        1, "serializeModel: layer 0 is a weight-normed Conv1d; ODTS has no record for v and g",
        serializeModel(&MODEL_CHAIN(layers, 1), f));

    TEST_ASSERT_EQUAL_INT(0, fseek(f, 0, SEEK_END));
    TEST_ASSERT_EQUAL_INT(0, (int)ftell(f));
    fclose(f);
    freeConv1dLayer(layers[0]);
    freeQuantization(floatQ);
}

static size_t serializeModelToBuffer(const model_t *m, uint8_t *buffer, size_t capacity) {
    FILE *f = tmpfile();
    TEST_ASSERT_NOT_NULL(f);
    serializeModel(m, f);
    rewind(f);
    size_t length = fread(buffer, 1, capacity, f);
    fclose(f);
    TEST_ASSERT_TRUE(length < capacity);
    return length;
}

/* A chain spelled as an explicit CSR by the graph builder is a chain on disk too. */
void testSerializeWritesKindZeroForABuilderMadeChain(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    layer_t *layers[2] = {reluLayerInit(&lq), reluLayerInit(&lq)};
    layer_t *nodes[2];
    uint16_t inputStart[3], inputIds[2];
    graphBuilder_t g;
    graphBegin(&g, nodes, inputStart, inputIds, 2, 2);
    graphNode(&g, layers[1], graphNode(&g, layers[0], GRAPH_INPUT));
    model_t built = graphFinish(&g);

    uint8_t fromBuilder[64], fromChain[64];
    size_t builderLength = serializeModelToBuffer(&built, fromBuilder, sizeof(fromBuilder));
    size_t chainLength =
        serializeModelToBuffer(&MODEL_CHAIN(layers, 2), fromChain, sizeof(fromChain));
    /* ...and a MODEL_CHAIN file loads into the builder-made skeleton. */
    FILE *f = tmpfile();
    TEST_ASSERT_NOT_NULL(f);
    fwrite(fromChain, 1, chainLength, f);
    rewind(f);
    deserializeModel(&built, f);
    fclose(f);

    freeReluLayer(layers[1]);
    freeReluLayer(layers[0]);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL_size_t(chainLength, builderLength);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(fromChain, fromBuilder, chainLength);
    TEST_ASSERT_EQUAL_HEX8(0x00, fromBuilder[12]); /* the byte after magic, version, layerCount */
}

void testGoldenBytesModelReluAddCsrV8(void) {
    dagFixture_t g;
    dagBuildR(&g);
    uint8_t got[64];
    size_t length = serializeModelToBuffer(&g.m, got, sizeof(got));
    dagFree(&g);

    static const uint8_t expected[] = {/* magic */ 'O',
                                       'D',
                                       'T',
                                       'S',
                                       /* version u32 LE */ 0x0B,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* layerCount u32 LE */ 0x02,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* wiring: CSR */ 0x01,
                                       /* inputStart u16 LE */ 0x00,
                                       0x00,
                                       0x01,
                                       0x00,
                                       0x03,
                                       0x00,
                                       /* inputIds u16 LE */ 0x00,
                                       0x00,
                                       0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* tag RELU, forwardMath, propLossMath */ 0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* outputQ FLOAT32, propLossQ FLOAT32 */ 0x01,
                                       0x01,
                                       /* tag ADD, forwardMath, propLossMath */ 0x0E,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* outputQ FLOAT32, propLossQ FLOAT32 */ 0x01,
                                       0x01};
    TEST_ASSERT_EQUAL_size_t(sizeof(expected), length);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));
}

void testRoundTripF3(void) {
    dagFixture_t source, skeleton;
    dagBuildF3(&source, false);
    dagBuildF3(&skeleton, false);
    for (size_t j = 0; j < 2; j++) {
        memset(skeleton.layers[j]->config->linear->weights->param->data, 0, 4 * sizeof(float));
    }
    FILE *f = tmpfile();
    TEST_ASSERT_NOT_NULL(f);
    serializeModel(&source.m, f);
    rewind(f);
    deserializeModel(&skeleton.m, f);
    fclose(f);

    float weights[2][4];
    for (size_t j = 0; j < 2; j++) {
        memcpy(weights[j], skeleton.layers[j]->config->linear->weights->param->data,
               sizeof weights[j]);
    }
    dagTensor_t xs;
    tensor_t *y = inference(&skeleton.m, dagInput(&xs, 1.0f, 2.0f));
    float got[2];
    memcpy(got, y->data, sizeof got);
    freeTensor(y);
    dagFree(&skeleton);
    dagFree(&source);

    TEST_ASSERT_EQUAL_MEMORY(((float[]){1.f, 0.f, 0.f, 1.f}), weights[0], sizeof weights[0]);
    TEST_ASSERT_EQUAL_MEMORY(((float[]){2.f, 0.f, 0.f, 3.f}), weights[1], sizeof weights[1]);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(((float[]){4.f, 10.f}), got, 2);
}

/* Both kernel axes, groups and a missing bias survive a round trip. The axes
 * differ in padding rule, pad and stride, so serializing one axis twice or
 * swapping them shows; the skeleton starts at the factory defaults. */
void testConv2dRoundTripPreservesBothKernelAxesGroupsAndBiaslessness(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    const rngKey_t serialKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t skeletonKey = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 0u);
    layer_t *serial = conv2dLayerInitOwning(&(conv2dInit_t){.inChannels = 4,
                                                            .outChannels = 4,
                                                            .kernelSize = 3,
                                                            .groups = 2,
                                                            .bias = BIAS_FALSE,
                                                            .weightInit.key = &serialKey},
                                            &lq);
    serial->config->conv2d->kernel->h =
        (kernel_t){.size = 3, .paddingType = SAME, .stride = 1, .dilation = 1, .padding = 0};
    serial->config->conv2d->kernel->w =
        (kernel_t){.size = 3, .paddingType = EXPLICIT, .stride = 2, .dilation = 1, .padding = 1};
    layer_t *skeleton = conv2dLayerInitOwning(&(conv2dInit_t){.inChannels = 2,
                                                              .outChannels = 4,
                                                              .kernelSize = 3,
                                                              .bias = BIAS_FALSE,
                                                              .weightInit.key = &skeletonKey},
                                              &lq);
    layer_t *serialModel[] = {serial};
    layer_t *skeletonModel[] = {skeleton};

    FILE *f = tmpfile();
    TEST_ASSERT_NOT_NULL(f);
    serializeModel(&MODEL_CHAIN(serialModel, 1), f);
    rewind(f);
    deserializeModel(&MODEL_CHAIN(skeletonModel, 1), f);
    fclose(f);

    const conv2dConfig_t *src = serial->config->conv2d;
    const conv2dConfig_t *dst = skeleton->config->conv2d;
    TEST_ASSERT_EQUAL_MEMORY(&src->kernel->h, &dst->kernel->h, sizeof(kernel_t));
    TEST_ASSERT_EQUAL_MEMORY(&src->kernel->w, &dst->kernel->w, sizeof(kernel_t));
    TEST_ASSERT_EQUAL_size_t(2, dst->groups);
    TEST_ASSERT_NULL(dst->bias);
    TEST_ASSERT_EQUAL_MEMORY(src->weights->param->data, dst->weights->param->data,
                             sizeof(float) * 4 * 2 * 3 * 3);

    freeConv2dLayer(skeleton);
    freeConv2dLayer(serial);
    freeQuantization(floatQ);
}

/* The CONV2D record opens with the h-kernel record, then the w-kernel record
 * (u32 size, u8 paddingType, u32 stride, u32 dilation, u32 padding each), then
 * u32 groups. A non-square kernel with per-axis stride and padding tells the
 * two records apart. */
void testConv2dRecordGoldenBytes(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    tensor_t *wParam =
        initTensor(buildOwnedShape((size_t[]){1, 1, 3, 5}, 4), getQLike(floatQ), NULL);
    parameter_t *weights = parameterInit(wParam, NULL);
    kernel2d_t kernel = {
        .h = {.size = 3, .paddingType = SAME, .stride = 1, .dilation = 1, .padding = 0},
        .w = {.size = 5, .paddingType = EXPLICIT, .stride = 2, .dilation = 1, .padding = 2}};
    layer_t *layer = buildBorrowedConv2dLayer(weights, NULL, &kernel, 1u, &lq);
    uint8_t got[256];
    size_t length =
        serializeModelToBuffer(&MODEL_CHAIN(((layer_t *[]){layer}), 1), got, sizeof(got));

    static const uint8_t expected[] = {/* magic */ 'O', 'D', 'T', 'S',
                                       /* version u32 LE */ 0x0B, 0x00, 0x00, 0x00,
                                       /* layerCount u32 LE */ 0x01, 0x00, 0x00, 0x00,
                                       /* wiring: chain */ 0x00,
                                       /* tag CONV2D */ 0x0F,
                                       /* h: size 3, SAME, stride 1, dilation 1, padding 0 */
                                       0x03, 0x00, 0x00, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x01,
                                       0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                                       /* w: size 5, EXPLICIT, stride 2, dilation 1, padding 2 */
                                       0x05, 0x00, 0x00, 0x00, 0x02, 0x02, 0x00, 0x00, 0x00, 0x01,
                                       0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
                                       /* groups u32 LE */ 0x01, 0x00, 0x00, 0x00};
    TEST_ASSERT_TRUE(length > sizeof(expected));
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));

    freeParameter(weights);
    freeReservedMemory(layer->config->conv2d);
    freeReservedMemory(layer->config);
    freeReservedMemory(layer);
    freeQuantization(floatQ);
}

/* The GELU record (tag 18) is the layer tail and nothing else: forwardMath, propLossMath,
 * outputQ, propLossQ. The two rounding modes differ, so swapped math slots show. */
void testGeluRecordGoldenBytes(void) {
    quantization_t *floatQ = quantizationInitFloat();
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = SR_HALF_AWAY};
    layer_t *layer = geluLayerInit(&lq);
    uint8_t got[64];
    size_t length =
        serializeModelToBuffer(&MODEL_CHAIN(((layer_t *[]){layer}), 1), got, sizeof(got));

    static const uint8_t expected[] = {/* magic */ 'O',
                                       'D',
                                       'T',
                                       'S',
                                       /* version u32 LE */ 0x0B,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* layerCount u32 LE */ 0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* wiring: chain */ 0x00,
                                       /* tag GELU */ 0x12,
                                       /* forwardMath: ARITH_FLOAT32, SR_HALF_AWAY */ 0x00,
                                       0x01,
                                       /* propLossMath: ARITH_FLOAT32, HALF_AWAY */ 0x00,
                                       0x00,
                                       /* outputQ: FLOAT32 */ 0x01,
                                       /* propLossQ: FLOAT32 */ 0x01};
    TEST_ASSERT_EQUAL_size_t(sizeof(expected), length);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));

    freeGeluLayer(layer);
    freeQuantization(floatQ);
}

/* The CLS_POS_EMBED record (tag 19): the class-token parameter, the position-table parameter,
 * then the layer tail. Frozen, so each parameter is hasGrad 0 + the param tensor only; distinct
 * values per tensor and per row show a swap of the two parameters or of the table's rows. */
void testClsPosEmbedRecordGoldenBytes(void) {
    quantization_t *floatQ = quantizationInitFloat();
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = SR_HALF_AWAY};
    layer_t *layer = clsPosEmbedLayerInit(&(clsPosEmbedInit_t){.embedDim = 1,
                                                               .numTokens = 1,
                                                               .weightInit.key = &initKey,
                                                               .trainable = TRAINABLE_FALSE},
                                          &lq);
    tensorFillFromFloatBuffer(layer->config->clsPosEmbed->classToken->param, (float[]){2.0f}, 1);
    tensorFillFromFloatBuffer(layer->config->clsPosEmbed->posEmbed->param, (float[]){-1.0f, 0.5f},
                              2);
    uint8_t got[128];
    size_t length =
        serializeModelToBuffer(&MODEL_CHAIN(((layer_t *[]){layer}), 1), got, sizeof(got));

    static const uint8_t expected[] = {/* magic */ 'O',
                                       'D',
                                       'T',
                                       'S',
                                       /* version u32 LE */ 0x0B,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* layerCount u32 LE */ 0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* wiring: chain */ 0x00,
                                       /* tag CLS_POS_EMBED */ 0x13,
                                       /* classToken: hasGrad 0 */ 0x00,
                                       /* rank 1, dims [1], order [0] */ 0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* FLOAT32, 2.0f */ 0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x40,
                                       /* posEmbed: hasGrad 0 */ 0x00,
                                       /* rank 2, dims [2, 1], order [0, 1] */ 0x02,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x02,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* FLOAT32, -1.0f, 0.5f */ 0x01,
                                       0x00,
                                       0x00,
                                       0x80,
                                       0xBF,
                                       0x00,
                                       0x00,
                                       0x00,
                                       0x3F,
                                       /* forwardMath: ARITH_FLOAT32, SR_HALF_AWAY */ 0x00,
                                       0x01,
                                       /* propLossMath: ARITH_FLOAT32, HALF_AWAY */ 0x00,
                                       0x00,
                                       /* outputQ: FLOAT32 */ 0x01,
                                       /* propLossQ: FLOAT32 */ 0x01};
    TEST_ASSERT_EQUAL_size_t(sizeof(expected), length);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));

    freeClsPosEmbedLayer(layer);
    freeQuantization(floatQ);
}

/* The SELECT_TOKEN record (tag 20): u32 tokenIndex, then outputQ and propLossQ (the layer has
 * no arithmetic slots). A SYM_INT32 propLossQ tells the two configs apart. */
void testSelectTokenRecordGoldenBytes(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.propLossQ = symQ;
    layer_t *layer = selectTokenLayerInit(0x0102u, &lq);
    uint8_t got[64];
    size_t length =
        serializeModelToBuffer(&MODEL_CHAIN(((layer_t *[]){layer}), 1), got, sizeof(got));

    static const uint8_t expected[] = {/* magic */ 'O',
                                       'D',
                                       'T',
                                       'S',
                                       /* version u32 LE */ 0x0B,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* layerCount u32 LE */ 0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* wiring: chain */ 0x00,
                                       /* tag SELECT_TOKEN */ 0x14,
                                       /* tokenIndex u32 LE */ 0x02,
                                       0x01,
                                       0x00,
                                       0x00,
                                       /* outputQ: FLOAT32 */ 0x01,
                                       /* propLossQ: SYM_INT32 */ 0x02};
    TEST_ASSERT_TRUE(length > sizeof(expected));
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));

    freeSelectTokenLayer(layer);
    freeQuantization(symQ);
    freeQuantization(floatQ);
}

static layer_t *makeSerialMha(layerQuant_t *lq, size_t heads, bool qkvBias, bool recompute,
                              const rngKey_t *key) {
    return mhaLayerInitOwning(&(mhaInit_t){.embedDim = 4,
                                           .numHeads = heads,
                                           .seqLen = 3,
                                           .maxRows = 2,
                                           .qkvBias = qkvBias,
                                           .recomputeProbs = recompute,
                                           .weightInit.key = key},
                              lq);
}

static void copyParam(float *dst, const parameter_t *p) {
    memcpy(dst, p->param->data, calcNumberOfElementsByTensor(p->param) * sizeof(float));
}

/*! MULTI_HEAD_ATTENTION writes its geometry, the four tensors (each bias behind a presence
 *  flag) and the GEMM family's tail. Two layers: 2 heads with both biases in recompute mode, and
 *  KWT's form (1 head, no Q/K/V bias, store mode). The skeletons draw other weights and declare
 *  FLOAT32 math and a 12-bit outputQ, so the values, the four distinct arithmetic slots and the
 *  8 bits must come from the file. */
static void testMhaRoundTripsHeadsBiasesAndRecomputeFlag(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    quantization_t *skeletonSymQ = quantizationInitSymInt32WithBits(HALF_AWAY, 12);
    const rngKey_t serialKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    const rngKey_t skeletonKey = rngFold(rngKeyFromSeed(2u), RNG_TAG_INIT, 0u);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.forwardMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = SR_HALF_AWAY};
    lq.weightGradMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = HALF_AWAY};
    lq.biasGradMath = (arithmetic_t){.type = ARITH_SYM_INT32, .roundingMode = HALF_AWAY};
    lq.propLossMath = (arithmetic_t){.type = ARITH_BFP, .roundingMode = SR_HALF_AWAY};
    lq.outputQ = symQ;
    layer_t *serialModel[] = {makeSerialMha(&lq, 2, true, true, &serialKey),
                              makeSerialMha(&lq, 1, false, false, &serialKey)};
    layerQuantInitUniform(&lq, floatQ);
    lq.outputQ = skeletonSymQ;
    layer_t *deserialModel[] = {makeSerialMha(&lq, 2, true, true, &skeletonKey),
                                makeSerialMha(&lq, 1, false, false, &skeletonKey)};
    float sent[2][4][48];
    float gotValues[2][4][48];
    for (size_t l = 0; l < 2; l++) {
        const mhaConfig_t *c = serialModel[l]->config->mha;
        copyParam(sent[l][0], c->wQkv);
        copyParam(sent[l][1], c->wOut);
        copyParam(sent[l][2], c->bOut);
        if (c->bQkv != NULL) {
            copyParam(sent[l][3], c->bQkv);
        }
    }

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(serialModel, 2), f);
    fclose(f);
    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(deserialModel, 2), f);
    fclose(f);
    mhaConfig_t got[2] = {*deserialModel[0]->config->mha, *deserialModel[1]->config->mha};
    uint8_t gotOutputBits = ((symInt32QConfig_t *)got[0].outputQ->qConfig)->qMaxBits;
    for (size_t l = 0; l < 2; l++) {
        copyParam(gotValues[l][0], got[l].wQkv);
        copyParam(gotValues[l][1], got[l].wOut);
        copyParam(gotValues[l][2], got[l].bOut);
        if (got[l].bQkv != NULL) {
            copyParam(gotValues[l][3], got[l].bQkv);
        }
    }
    bool kwtHasQkvBias = got[1].bQkv != NULL;

    for (size_t l = 0; l < 2; l++) {
        freeMhaLayer(deserialModel[l]);
        freeMhaLayer(serialModel[l]);
    }
    freeQuantization(skeletonSymQ);
    freeQuantization(symQ);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL_size_t(2, got[0].numHeads);
    TEST_ASSERT_TRUE(got[0].recomputeProbs);
    TEST_ASSERT_EQUAL_size_t(1, got[1].numHeads);
    TEST_ASSERT_FALSE(got[1].recomputeProbs);
    TEST_ASSERT_FALSE(kwtHasQkvBias);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(sent[0][0], gotValues[0][0], 48);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(sent[0][1], gotValues[0][1], 16);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(sent[0][2], gotValues[0][2], 4);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(sent[0][3], gotValues[0][3], 12);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(sent[1][0], gotValues[1][0], 48);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(sent[1][1], gotValues[1][1], 16);
    TEST_ASSERT_EQUAL_FLOAT_ARRAY(sent[1][2], gotValues[1][2], 4);
    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, got[0].forwardMath.type);
    TEST_ASSERT_EQUAL(SR_HALF_AWAY, got[0].forwardMath.roundingMode);
    TEST_ASSERT_EQUAL(ARITH_BFP, got[0].weightGradMath.type);
    TEST_ASSERT_EQUAL(ARITH_SYM_INT32, got[0].biasGradMath.type);
    TEST_ASSERT_EQUAL(ARITH_BFP, got[0].propLossMath.type);
    TEST_ASSERT_EQUAL(SR_HALF_AWAY, got[0].propLossMath.roundingMode);
    TEST_ASSERT_EQUAL_UINT8(8, gotOutputBits);
}

/* The MULTI_HEAD_ATTENTION record (tag 21): u32 numHeads, u32 maxRows, u8 recomputeProbs, the
 * wQkv tensor, the optional bQkv (flag 0 here), wOut, the optional bOut (flag 1), the four
 * arithmetic slots, outputQ and propLossQ. D = T = 1, frozen (no grads). */
void testMhaRecordGoldenBytes(void) {
    quantization_t *floatQ = quantizationInitFloat();
    const rngKey_t initKey = rngFold(rngKeyFromSeed(1u), RNG_TAG_INIT, 0u);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.weightGradMath = (arithmetic_t){.type = ARITH_FLOAT32, .roundingMode = SR_HALF_AWAY};
    layer_t *layer = mhaLayerInit(&(mhaInit_t){.embedDim = 1,
                                               .numHeads = 1,
                                               .seqLen = 1,
                                               .maxRows = 0x0102u,
                                               .recomputeProbs = true,
                                               .weightInit.key = &initKey,
                                               .trainable = TRAINABLE_FALSE},
                                  &lq);
    tensorFillFromFloatBuffer(layer->config->mha->wQkv->param, (float[]){1.0f, 2.0f, -2.0f}, 3);
    tensorFillFromFloatBuffer(layer->config->mha->wOut->param, (float[]){0.5f}, 1);
    tensorFillFromFloatBuffer(layer->config->mha->bOut->param, (float[]){-1.0f}, 1);
    uint8_t got[160];
    size_t length =
        serializeModelToBuffer(&MODEL_CHAIN(((layer_t *[]){layer}), 1), got, sizeof(got));

    static const uint8_t expected[] = {
        /* magic */ 'O',
        'D',
        'T',
        'S',
        /* version u32 LE */ 0x0B,
        0x00,
        0x00,
        0x00,
        /* layerCount u32 LE */ 0x01,
        0x00,
        0x00,
        0x00,
        /* wiring: chain */ 0x00,
        /* tag MULTI_HEAD_ATTENTION */ 0x15,
        /* numHeads u32 LE */ 0x01,
        0x00,
        0x00,
        0x00,
        /* maxRows u32 LE */ 0x02,
        0x01,
        0x00,
        0x00,
        /* recomputeProbs */ 0x01,
        /* wQkv: hasGrad 0, rank 2, dims [1, 3], order [0, 1] */ 0x00,
        0x02,
        0x00,
        0x00,
        0x00,
        0x01,
        0x00,
        0x00,
        0x00,
        0x03,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x01,
        0x00,
        0x00,
        0x00,
        /* FLOAT32, 1.0f, 2.0f, -2.0f */ 0x01,
        0x00,
        0x00,
        0x80,
        0x3F,
        0x00,
        0x00,
        0x00,
        0x40,
        0x00,
        0x00,
        0x00,
        0xC0,
        /* hasBias (bQkv) 0 */ 0x00,
        /* wOut: hasGrad 0, rank 2, dims [1, 1], order [0, 1] */ 0x00,
        0x02,
        0x00,
        0x00,
        0x00,
        0x01,
        0x00,
        0x00,
        0x00,
        0x01,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x01,
        0x00,
        0x00,
        0x00,
        /* FLOAT32, 0.5f */ 0x01,
        0x00,
        0x00,
        0x00,
        0x3F,
        /* hasBias (bOut) 1, hasGrad 0, rank 1, dims [1], order [0] */ 0x01,
        0x00,
        0x01,
        0x00,
        0x00,
        0x00,
        0x01,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        /* FLOAT32, -1.0f */ 0x01,
        0x00,
        0x00,
        0x80,
        0xBF,
        /* forwardMath: ARITH_FLOAT32, HALF_AWAY */ 0x00,
        0x00,
        /* weightGradMath: ARITH_FLOAT32, SR_HALF_AWAY */ 0x00,
        0x01,
        /* biasGradMath, propLossMath: ARITH_FLOAT32, HALF_AWAY */ 0x00,
        0x00,
        0x00,
        0x00,
        /* outputQ: FLOAT32 */ 0x01,
        /* propLossQ: FLOAT32 */ 0x01};
    TEST_ASSERT_EQUAL_size_t(sizeof(expected), length);
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));

    freeMhaLayer(layer);
    freeQuantization(floatQ);
}

/* A FLOAT32 outputQ and an 8-bit SYM_INT32 propLossQ: the two configs differ, so a swapped
 * order shows. */
static layer_t *makeLastStepGoldenLayer(quantization_t *floatQ, quantization_t *symQ) {
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.propLossQ = symQ;
    return lastStepLayerInit(&lq);
}

/* The LAST_STEP record (tag 22): outputQ, then propLossQ (the layer has no arithmetic slots and
 * no geometry). */
void testLastStepRecordGoldenBytes(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    layer_t *layer = makeLastStepGoldenLayer(floatQ, symQ);
    uint8_t got[64];
    size_t length =
        serializeModelToBuffer(&MODEL_CHAIN(((layer_t *[]){layer}), 1), got, sizeof(got));

    static const uint8_t expected[] = {/* magic */ 'O',
                                       'D',
                                       'T',
                                       'S',
                                       /* version u32 LE */ 0x0B,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* layerCount u32 LE */ 0x01,
                                       0x00,
                                       0x00,
                                       0x00,
                                       /* wiring: chain */ 0x00,
                                       /* tag LAST_STEP */ 0x16,
                                       /* outputQ: FLOAT32 */ 0x01,
                                       /* propLossQ: SYM_INT32 */ 0x02};
    TEST_ASSERT_TRUE(length > sizeof(expected));
    TEST_ASSERT_EQUAL_HEX8_ARRAY(expected, got, sizeof(expected));

    freeLastStepLayer(layer);
    freeQuantization(symQ);
    freeQuantization(floatQ);
}

/* The golden record read back: the skeleton's propLossQ starts at 12 bits, so the 8 must come
 * from the file. */
void testLastStepRecordRoundTrips(void) {
    quantization_t *floatQ = quantizationInitFloat();
    quantization_t *symQ = quantizationInitSymInt32WithBits(HALF_AWAY, 8);
    quantization_t *skeletonSymQ = quantizationInitSymInt32WithBits(HALF_AWAY, 12);
    layer_t *serialLayer = makeLastStepGoldenLayer(floatQ, symQ);
    layerQuant_t lq;
    layerQuantInitUniform(&lq, floatQ);
    lq.propLossQ = skeletonSymQ;
    layer_t *deserialLayer = lastStepLayerInitOwning(&lq);

    FILE *f = fopen(FILE_PATH, "wb");
    serializeModel(&MODEL_CHAIN(((layer_t *[]){serialLayer}), 1), f);
    fclose(f);
    f = fopen(FILE_PATH, "rb");
    deserializeModel(&MODEL_CHAIN(((layer_t *[]){deserialLayer}), 1), f);
    fclose(f);
    layerType_t gotType = deserialLayer->type;
    qtype_t gotOutputQ = deserialLayer->config->lastStep->outputQ->type;
    const quantization_t *gotPropLossQ = deserialLayer->config->lastStep->propLossQ;
    qtype_t gotPropLossType = gotPropLossQ->type;
    uint8_t gotPropLossBits = ((const symInt32QConfig_t *)gotPropLossQ->qConfig)->qMaxBits;

    freeLastStepLayer(deserialLayer);
    freeLastStepLayer(serialLayer);
    freeQuantization(skeletonSymQ);
    freeQuantization(symQ);
    freeQuantization(floatQ);

    TEST_ASSERT_EQUAL(LAST_STEP, gotType);
    TEST_ASSERT_EQUAL(FLOAT32, gotOutputQ);
    TEST_ASSERT_EQUAL(SYM_INT32, gotPropLossType);
    TEST_ASSERT_EQUAL_UINT8(8, gotPropLossBits);
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(testRoundTripLinear);
    RUN_TEST(testRoundTripRelu);
    RUN_TEST(testRelu6RoundTrips);
    RUN_TEST(testRoundTripSoftmax);
    RUN_TEST(testRoundTripFlatten);
    RUN_TEST(testRoundTripConv1d);
    RUN_TEST(testRoundTripConv1dTransposed);
    RUN_TEST(testRoundTripMaxPool1d);
    RUN_TEST(testRoundTripAvgPool1d);
    RUN_TEST(testRoundTripAdaptiveAvgPool1d);
    RUN_TEST(testGlobalAvgPool2dRoundTrips);
    RUN_TEST(testRoundTripDropout);
    RUN_TEST(testRoundTripLayerNorm);
    RUN_TEST(testRoundTripGroupNorm);
    RUN_TEST(testRoundTripBatchNorm1dVariants);
    RUN_TEST(testRoundTripQuantizationLayer);
    RUN_TEST(testRoundTripLinearSymPackedWeights);
    RUN_TEST(testSerializeTensorSymSubByteRoundTripsPackedData);
    RUN_TEST(testSerializeTensorBoolRoundTripsPackedData);
    RUN_TEST(testGoldenBytesTensorFloat32V2);
    RUN_TEST(testGoldenBytesModelReluV5);
    RUN_TEST(testSerializeScaleRecordIsDyadicV9);
    RUN_TEST(testSerializeRejectsNonCanonicalScale);
    RUN_TEST(testGoldenBytesModelReluAsymGroupedPropLossV5);
    RUN_TEST(testGoldenBytesModelReluSymOutputV5);
    RUN_TEST(testGoldenBytesModelReluSymGroupedOutputV5);
    RUN_TEST(testGoldenBytesModelMaxPool1dV5);
    RUN_TEST(testGoldenBytesModelLinearFrozenV7);
    RUN_TEST(testGoldenBytesModelBatchNorm1dV6);
    RUN_TEST(testGoldenBytesBfpQConfigRecordV5);
    RUN_TEST(testSerializeFailsFastOnUnwritableStream);
#if SIZE_MAX > UINT32_MAX
    RUN_TEST(testSerializeFailsFastOnDimensionBeyondU32);
#endif
    RUN_TEST(testDeserializeLayerNormRejectsNumNormDimsMismatch);
    RUN_TEST(testDeserializeSkipsGradIntoFrozenSkeleton);
    RUN_TEST(testDeserializeSkipsSymGradIntoFrozenSkeleton);
    RUN_TEST(testRoundTripLinearFrozen);
    RUN_TEST(testRoundTripLinearNoBias);
    RUN_TEST(testDeserializeRejectsLinearBiasPresenceMismatch);
    RUN_TEST(testDeserializeRejectsConv1dBiasPresenceMismatch);
    RUN_TEST(testDeserializeRejectsConv1dPaddingTypeOutOfRange);
    RUN_TEST(testDeserializeRejectsMaxPool1dPaddingTypeOutOfRange);
    RUN_TEST(testDeserializeRejectsCausalMaxPool1d);
    RUN_TEST(testDeserializeRejectsCausalAvgPool1d);
    RUN_TEST(testDeserializeRejectsConv1dTransposedBiasPresenceMismatch);
    RUN_TEST(testDeserializeRejectsLinearHasBiasByteOutOfRange);
    RUN_TEST(testSerializeModelValidatesTheWiring);
    RUN_TEST(testSerializeRefusesAWeightNormConv);
    RUN_TEST(testSerializeWritesKindZeroForABuilderMadeChain);
    RUN_TEST(testGoldenBytesModelReluAddCsrV8);
    RUN_TEST(testRoundTripF3);
    RUN_TEST(testConv2dRoundTripPreservesBothKernelAxesGroupsAndBiaslessness);
    RUN_TEST(testConv2dRecordGoldenBytes);
    RUN_TEST(testGeluRoundTrips);
    RUN_TEST(testGeluRecordGoldenBytes);
    RUN_TEST(testClsPosEmbedRoundTrips);
    RUN_TEST(testClsPosEmbedRecordGoldenBytes);
    RUN_TEST(testSelectTokenRoundTrips);
    RUN_TEST(testSelectTokenRecordGoldenBytes);
    RUN_TEST(testMhaRoundTripsHeadsBiasesAndRecomputeFlag);
    RUN_TEST(testMhaRecordGoldenBytes);
    RUN_TEST(testLastStepRecordGoldenBytes);
    RUN_TEST(testLastStepRecordRoundTrips);
    return UNITY_END();
}
