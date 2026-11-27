#define SOURCE_FILE "ATTENTION_KERNEL"

#include <math.h>
#include <stdbool.h>

#include "AttentionKernel.h"
#include "GemmFloat32.h"

/* The Softmax layer's float row rule (Softmax.c softmaxValuesFloat), statement for statement, so
 * attention's probabilities follow the framework's softmax: max by strict `>`, expf of the
 * max-subtracted value, float sum in index order, divide. Safe in place. */
static void softmaxRowFloat32(float *s, size_t n) {
    float max = s[0];
    for (size_t i = 1; i < n; i++) {
        if (s[i] > max) {
            max = s[i];
        }
    }
    float sum = 0.f;
    for (size_t i = 0; i < n; i++) {
        float e = expf(s[i] - max);
        s[i] = e;
        sum += e;
    }
    for (size_t i = 0; i < n; i++) {
        s[i] /= sum;
    }
}

static gemmOperand_t operand(const float *data, size_t ld, bool transposed) {
    gemmOperand_t op = {data, ld, transposed};
    return op;
}

void attentionProbsFloat32(const float *qkv, size_t T, size_t D, size_t numHeads, float scale,
                           float *probs) {
    const size_t dh = D / numHeads;
    const size_t ldQkv = 3 * D;
    for (size_t h = 0; h < numHeads; h++) {
        const float *q = qkv + h * dh;
        const float *k = qkv + D + h * dh;
        float *p = probs + h * T * T;
        gemmFloat32(operand(q, ldQkv, false), operand(k, ldQkv, true), p, T, T, T, dh, NULL);
        for (size_t r = 0; r < T; r++) {
            float *row = p + r * T;
            for (size_t c = 0; c < T; c++) {
                row[c] *= scale;
            }
            softmaxRowFloat32(row, T);
        }
    }
}

void attentionForwardFloat32(const float *qkv, size_t T, size_t D, size_t numHeads, float scale,
                             float *probs, float *context) {
    attentionProbsFloat32(qkv, T, D, numHeads, scale, probs);
    const size_t dh = D / numHeads;
    const size_t ldQkv = 3 * D;
    for (size_t h = 0; h < numHeads; h++) {
        const float *v = qkv + 2 * D + h * dh;
        gemmFloat32(operand(probs + h * T * T, T, false), operand(v, ldQkv, false),
                    context + h * dh, D, T, dh, T, NULL);
    }
}

/* Per head, with S = Q K^T * scale and P = softmax(S):
 *   dV = P^T dC,  dP = dC V^T,  dS = P . (dP - rowsum(dP . P)),
 *   dQ = (scale dS) K,  dK = (scale dS)^T Q.
 * dScores holds dP, then scale dS in place. */
void attentionBackwardFloat32(const float *qkv, const float *probs, const float *dContext, size_t T,
                              size_t D, size_t numHeads, float scale, float *dScores, float *dQkv) {
    const size_t dh = D / numHeads;
    const size_t ldQkv = 3 * D;
    for (size_t h = 0; h < numHeads; h++) {
        const float *q = qkv + h * dh;
        const float *k = qkv + D + h * dh;
        const float *v = qkv + 2 * D + h * dh;
        const float *p = probs + h * T * T;
        const float *dC = dContext + h * dh;

        gemmFloat32(operand(p, T, true), operand(dC, D, false), dQkv + 2 * D + h * dh, ldQkv, T, dh,
                    T, NULL);
        gemmFloat32(operand(dC, D, false), operand(v, ldQkv, true), dScores, T, T, T, dh, NULL);

        for (size_t r = 0; r < T; r++) {
            const float *pRow = p + r * T;
            float *dRow = dScores + r * T;
            float dot = 0.f;
            for (size_t c = 0; c < T; c++) {
                dot += dRow[c] * pRow[c];
            }
            for (size_t c = 0; c < T; c++) {
                dRow[c] = scale * (pRow[c] * (dRow[c] - dot));
            }
        }

        gemmFloat32(operand(dScores, T, false), operand(k, ldQkv, false), dQkv + h * dh, ldQkv, T,
                    dh, T, NULL);
        gemmFloat32(operand(dScores, T, true), operand(q, ldQkv, false), dQkv + D + h * dh, ldQkv,
                    T, dh, T, NULL);
    }
}
