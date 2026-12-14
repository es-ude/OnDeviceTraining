#ifndef ODT_TEST_STACK_GROWTH_H
#define ODT_TEST_STACK_GROWTH_H

/*
 * Call in every test that asserts a measurePeakStackBytes delta between two runs, after all its
 * measured calls and their other assertions and right before the delta assertions: the ignore
 * ends the test, so everything before it still runs under ASan and only the deltas are skipped.
 *
 * Under ASan the measured thread starts through the sanitizer runtime, whose start-up frames
 * touch more of the painted stack than a small kernel does: the peak reads the runtime's floor,
 * not the code under test, and the first thread of the process touches a few hundred bytes more
 * than every later one. A short-vs-long delta then measures thread creation order. The
 * uninstrumented c-stack-watermark job is the judge of these assertions; ASan still checks the
 * memory safety of the same code through every other test.
 */

#include "AsanDeath.h"
#include "unity.h"

#ifdef ODT_TEST_ASAN
#define ODT_SKIP_STACK_GROWTH_UNDER_ASAN()                                                         \
    TEST_IGNORE_MESSAGE("ASan thread start-up touches the measured stack; "                        \
                        "the uninstrumented c-stack-watermark job judges stack growth")
#else
#define ODT_SKIP_STACK_GROWTH_UNDER_ASAN() ((void)0)
#endif

#endif /* ODT_TEST_STACK_GROWTH_H */
