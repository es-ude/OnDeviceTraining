#define SOURCE_FILE "har_classifier_har_env"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "har_env.h"

#define HAR_DEFAULT_DATA_DIR "examples/har_classifier/data"

bool harNoVal(void) {
    const char *v = getenv("NO_VAL");
    if (v == NULL || v[0] == '\0' || strcmp(v, "0") == 0) {
        return false;
    }
    if (strcmp(v, "1") == 0) {
        return true;
    }
    fprintf(stderr, "ERROR: NO_VAL=%s not supported (only: 0, 1)\n", v);
    exit(1);
}

const char *harDataDir(void) {
    const char *v = getenv("HAR_DATA_DIR");
    return (v != NULL && v[0] != '\0') ? v : HAR_DEFAULT_DATA_DIR;
}

void harSplitPath(char *dst, size_t cap, const char *split, const char *xy) {
    int n = snprintf(dst, cap, "%s/%s_%s.npy", harDataDir(), split, xy);
    if (n < 0 || (size_t)n >= cap) {
        fprintf(stderr,
                "ERROR: HAR_DATA_DIR=%s: the path of %s_%s.npy is too long (%zu bytes max)\n",
                harDataDir(), split, xy, cap - 1);
        exit(1);
    }
}

momentumFold_t harMomentumFold(bool *isSet) {
    const char *v = getenv("MFOLD");
    *isSet = v != NULL && v[0] != '\0';
    if (!*isSet || strcmp(v, "off") == 0) {
        return MFOLD_OFF;
    }
    if (strcmp(v, "b") == 0) {
        return MFOLD_B;
    }
    fprintf(stderr, "ERROR: MFOLD=%s not supported (only: off, b)\n", v);
    exit(1);
}

const char *harMomentumFoldName(momentumFold_t mode) {
    return mode == MFOLD_B ? "b" : "off";
}
