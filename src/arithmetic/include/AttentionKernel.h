#ifndef ODT_ATTENTION_KERNEL_H
#define ODT_ATTENTION_KERNEL_H

#include <stddef.h>

/* Scaled dot-product attention on one sample in FLOAT32, for the fused multi-head attention
 * layer. Layout: qkv [T, 3D] row-major, the Q, K and V blocks side by side, head h in columns
 * h*dh .. h*dh+dh-1 of each block (dh = D / numHeads). Every product runs on gemmFloat32 with
 * head-strided operands (no head is copied out). The caller guarantees numHeads | D and owns
 * every buffer; no output may alias an input. */

/* probs [numHeads, T, T] = softmax(Q_h K_h^T * scale) per row, context [T, D] = P_h V_h with head
 * h in columns h*dh... */
void attentionForwardFloat32(const float *qkv, size_t T, size_t D, size_t numHeads, float scale,
                             float *probs, float *context);

/* The probs half of attentionForwardFloat32, with the same bits: the layer's recompute mode
 * rebuilds probs into a [numHeads, T, T] scratch before the backward instead of storing them. */
void attentionProbsFloat32(const float *qkv, size_t T, size_t D, size_t numHeads, float scale,
                           float *probs);

/* dContext [T, D] -> dQkv [T, 3D] (every element overwritten). probs as written by the forward
 * or by attentionProbsFloat32 from the same qkv. dScores is a caller-owned [T, T] scratch, reused
 * per head; its contents on return are unspecified. */
void attentionBackwardFloat32(const float *qkv, const float *probs, const float *dContext, size_t T,
                              size_t D, size_t numHeads, float scale, float *dScores, float *dQkv);

#endif // ODT_ATTENTION_KERNEL_H
